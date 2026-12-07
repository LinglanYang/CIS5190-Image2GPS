"""Exp2: a CNN designed from scratch (no pretrained weights): 5 conv blocks
(conv-BN-ReLU x2 + maxpool), channels 32->512, global average pooling, MLP head
regressing normalized lat/lon. Shows what pretraining buys us."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch import nn
from common import run_cv, train_loop, batched

EPOCHS, LR = 40, 2e-3


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class ScratchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 512))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x))


def fit_predict(x_tr, y_tr, x_va):
    mu, sd = y_tr.mean(0), y_tr.std(0)
    t = ((y_tr - mu) / sd).float()
    net = train_loop(ScratchCNN(), nn.MSELoss(), x_tr, t, EPOCHS, LR)
    return batched(net, x_va).double() * sd + mu


if __name__ == "__main__":
    run_cv("exp2 CNN from scratch", fit_predict, Path(__file__).parent, epochs=EPOCHS, lr=LR)
