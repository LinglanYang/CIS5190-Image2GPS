"""5-fold location-grouped CV on my_data_v2 (1,687 photos) for candidate configs.
Every config is trained once per fold; kNN k / temperature are swept on the same embeddings."""
import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "teammate_kit"))
import common
common.DATA_DIR = str(ROOT / "my_data_v2")
from recipe import base_cfg, run

KS, TEMPS = (3, 5, 10, 15, 20, 30), (0.01, 0.02, 0.05)
BASE = dict(aug="strong", reg_w=1.0, ks=KS, temps=TEMPS)
CONFIGS = {
    "A_final_recipe":   dict(),                                  # current best recipe, as submitted
    "B_cell15":         dict(cell_m=15.0),                       # finer cells: more data per area now
    "C_cell10":         dict(cell_m=10.0),
    "D_epochs25":       dict(epochs=25),                         # more data -> longer training may pay off
    "E_convnext_reg":   dict(arch="convnext_tiny", lr=2e-4),     # bigger backbone + regression head (never tried)
}
ap = argparse.ArgumentParser()
ap.add_argument("--only", default=",".join(CONFIGS))
for name in ap.parse_args().only.split(","):
    cfg = base_cfg(tag=f"v2 {name}", **{**BASE, **CONFIGS[name]})
    run(cfg, Path(__file__).parent / name)
