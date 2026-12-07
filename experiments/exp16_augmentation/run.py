"""Exp16: data-augmentation ablation on the exp5 recipe (EfficientNet-B0, 20 m cell
classification -> fine-tuned kNN). Only the augmentation changes:
none / weak (exp5's) / medium (per-image crop+rotate+flip, color) / strong (+gray, blur, noise, erasing)."""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe import run, base_cfg
HERE = Path(__file__).parent

p = argparse.ArgumentParser()
p.add_argument("--levels", default="none,weak,medium,strong")
for level in p.parse_args().levels.split(","):
    run(base_cfg(tag=f"exp16 aug={level}", aug=level), HERE / level)
