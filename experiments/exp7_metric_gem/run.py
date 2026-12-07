"""Exp7: metric learning for place recognition. GeM pooling + Multi-Similarity loss on
PK batches (8 cells x 4 photos) added to the cell-classification loss, EfficientNet-B0."""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe import run, base_cfg
HERE = Path(__file__).parent

p = argparse.ArgumentParser()
p.add_argument("--aug", default="strong")
p.add_argument("--ms-w", type=float, default=1.0)
a = p.parse_args()
run(base_cfg(tag=f"exp7 gem+ms aug={a.aug}", aug=a.aug, gem=True, ms_w=a.ms_w), HERE / f"gem_ms_{a.aug}")
run(base_cfg(tag=f"exp7 gem only aug={a.aug}", aug=a.aug, gem=True), HERE / f"gem_only_{a.aug}")
