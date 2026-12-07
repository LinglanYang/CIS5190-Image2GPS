"""Exp13: add a regression head (multi-task) and fuse: trust kNN when its best match is
confident (cosine sim > tau), otherwise fall back to the regression output."""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe import run, base_cfg
HERE = Path(__file__).parent

p = argparse.ArgumentParser()
p.add_argument("--arch", default="efficientnet_b0")
p.add_argument("--aug", default="strong")
p.add_argument("--gem", action="store_true")
p.add_argument("--ms-w", type=float, default=0.0)
p.add_argument("--lr", type=float, default=5e-4)
a = p.parse_args()
run(base_cfg(tag="exp13 fusion", arch=a.arch, aug=a.aug, gem=a.gem, ms_w=a.ms_w, reg_w=1.0, lr=a.lr), HERE)
