"""DINOv2 ViT-S/14 in plain PyTorch (no timm / hub code), fixed to 224x224 input."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CKPT = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4).unbind(0)
        x = (q @ k.transpose(-2, -1) * (d // self.h) ** -0.5).softmax(-1) @ v  # plain matmul: fused attention is slow on CPU
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, eps=1e-6)
        self.attn = Attn(d, h)
        self.g1 = nn.Parameter(torch.ones(d))
        self.norm2 = nn.LayerNorm(d, eps=1e-6)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.g2 = nn.Parameter(torch.ones(d))

    def forward(self, x):
        x = x + self.g1 * self.attn(self.norm1(x))
        return x + self.g2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class DinoViT(nn.Module):
    """Returns the normalized CLS token and normalized mean patch token, concatenated (768-d)."""

    def __init__(self, d=384, h=6, depth=12):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos_embed = nn.Parameter(torch.zeros(1, 257, d))
        self.patch = nn.Conv2d(3, d, 14, 14)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(depth))
        self.norm = nn.LayerNorm(d, eps=1e-6)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        return torch.cat([F.normalize(x[:, 0], dim=1), F.normalize(x[:, 1:].mean(1), dim=1)], 1)


class DualDino(nn.Module):
    """Fine-tuned and original DINOv2 side by side; cosine similarity is the average of the two."""

    def __init__(self):
        super().__init__()
        self.tuned = DinoViT()
        self.frozen = DinoViT()

    def forward(self, x):
        t = self.tuned(x) + self.tuned(torch.flip(x, dims=[3]))
        return torch.cat([F.normalize(t, dim=1), F.normalize(self.frozen(x), dim=1)], 1)


def load_pretrained():
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    sd.pop("mask_token", None)
    pos = sd["pos_embed"]
    grid = pos[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    s = (16 + 0.1) / 37  # same interpolation as the official code
    grid = F.interpolate(grid, scale_factor=(s, s), mode="bicubic")
    sd["pos_embed"] = torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, 256, -1)], 1)
    ren = (("patch_embed.proj.", "patch."), (".ls1.gamma", ".g1"), (".ls2.gamma", ".g2"), (".mlp.fc", ".fc"))
    out = {}
    for k, v in sd.items():
        for a, b in ren:
            k = k.replace(a, b)
        out[k] = v
    m = DinoViT()
    m.load_state_dict(out, strict=True)
    return m
