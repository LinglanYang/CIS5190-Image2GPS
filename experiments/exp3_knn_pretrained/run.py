"""Exp3: kNN retrieval on frozen ImageNet EfficientNet-B0 features (+ horizontal-flip TTA).
No training at all: k=5 most similar database photos, softmax(sim/0.02)-weighted GPS."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torchvision import models
from common import run_cv, batched, knn, DEVICE

net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
net.classifier = nn.Identity()
net = net.to(DEVICE).eval()
embed = lambda x: net(x) + net(torch.flip(x, dims=[3]))


def fit_predict(x_tr, y_tr, x_va):
    return knn(batched(embed, x_va), batched(embed, x_tr), y_tr, k=5, temp=0.02)


if __name__ == "__main__":
    run_cv("exp3 pretrained kNN", fit_predict, Path(__file__).parent, k=5, temp=0.02)
