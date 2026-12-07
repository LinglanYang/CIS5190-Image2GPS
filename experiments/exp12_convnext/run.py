"""Exp12: the best recipe so far with a ConvNeXt-Tiny backbone instead of EfficientNet-B0."""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe import run, base_cfg
HERE = Path(__file__).parent

p = argparse.ArgumentParser()
p.add_argument("--aug", default="strong")
p.add_argument("--gem", action="store_true")
p.add_argument("--ms-w", type=float, default=0.0)
p.add_argument("--lr", type=float, default=2e-4)
a = p.parse_args()
run(base_cfg(tag="exp12 convnext_tiny", arch="convnext_tiny", aug=a.aug, gem=a.gem, ms_w=a.ms_w, lr=a.lr), HERE)
