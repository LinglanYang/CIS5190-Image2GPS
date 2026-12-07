"""Exp1: ResNet-18 (ImageNet) fine-tuned to regress normalized lat/lon with MSE (course baseline idea, plus augmentation)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torchvision import models
from common import run_cv, train_loop, batched

EPOCHS, LR = 15, 3e-4


def fit_predict(x_tr, y_tr, x_va):
    mu, sd = y_tr.mean(0), y_tr.std(0)
    t = ((y_tr - mu) / sd).float()
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(512, 2)
    net = train_loop(net, nn.MSELoss(), x_tr, t, EPOCHS, LR)
    return batched(net, x_va).double() * sd + mu


if __name__ == "__main__":
    run_cv("exp1 ResNet-18 regression", fit_predict, Path(__file__).parent, epochs=EPOCHS, lr=LR)
