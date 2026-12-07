"""
Image2GPS submission: kNN retrieval.

A fine-tuned ImageNet backbone (ARCH below) turns each photo into a feature vector. model.pth
stores the backbone weights plus the features and GPS of every training photo.
A test photo is matched against them by cosine similarity; the prediction is
the softmax(similarity / temp)-weighted average GPS of the k most similar.
Built by build_submission.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pth")
# Size of the kNN database (photos in model.pth). Buffers are created at this exact
# shape because the course evaluator only loads checkpoint tensors whose shape
# already matches the freshly constructed model.
DB_SIZE = 1140
ARCH = "efficientnet_b0"
FEAT_DIM = 1280
_BUFFERS = ("db_feats", "db_coords", "knn_k", "knn_temp", "knn_tta")


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, *args, **kwargs) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.transform = get_inference_transform()
        self.backbone = getattr(models, ARCH)(weights=None)  # weights come from model.pth
        self.backbone.classifier = nn.Flatten()  # pooled features are the embedding
        self.register_buffer("db_feats", torch.zeros(DB_SIZE, FEAT_DIM, dtype=torch.float16))
        self.register_buffer("db_coords", torch.zeros(DB_SIZE, 2, dtype=torch.float64))
        self.register_buffer("knn_k", torch.tensor(5))
        self.register_buffer("knn_temp", torch.tensor(0.02))
        self.register_buffer("knn_tta", torch.tensor(1))
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if path.exists():
            ckpt = torch.load(path, map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]
            self.load_state_dict(ckpt)
        self.eval()

    def load_state_dict(self, state_dict, strict: bool = True, *args, **kwargs):
        # The database size is only known from the file: resize buffers to fit first.
        state_dict = {k[len("model."):] if k.startswith("model.") else k: v for k, v in state_dict.items()}
        for name in _BUFFERS:
            if name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[name]))
        return super().load_state_dict(state_dict, strict=strict)

    def _prepare_tensor(self, sample: Any) -> torch.Tensor:
        if isinstance(sample, torch.Tensor):
            return sample
        if isinstance(sample, (str, Path)):
            sample = Image.open(sample)
        if isinstance(sample, Image.Image):
            return self.transform(ImageOps.exif_transpose(sample).convert("RGB"))
        if isinstance(sample, dict):
            for key in ("image", "input"):
                if key in sample:
                    return self._prepare_tensor(sample[key])
        if isinstance(sample, Sequence) and sample:
            return self._prepare_tensor(sample[0])
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.db_feats.device).float()
        f = self.backbone(x)
        if int(self.knn_tta):
            f = f + self.backbone(torch.flip(x, dims=[3]))
        f = nn.functional.normalize(f, dim=1)
        sims = f @ self.db_feats.float().T
        k = min(int(self.knn_k), sims.shape[1])
        top_s, top_i = sims.topk(k, dim=1)
        w = torch.softmax(top_s / float(self.knn_temp), dim=1).double()
        return (w.unsqueeze(-1) * self.db_coords[top_i]).sum(1)  # [N, 2] lat, lon degrees

    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        x = torch.stack([self._prepare_tensor(s) for s in batch])
        out = []
        for i in range(0, len(x), 64):
            out.append(self(x[i : i + 64]))
        return torch.cat(out).tolist()


def get_model() -> Model:
    return Model()
