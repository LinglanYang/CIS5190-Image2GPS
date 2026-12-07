"""
Train the best model (EfficientNet-B0, strong augmentation, 20 m cell classification +
regression auxiliary head, kNN k=10 retrieval) on a dataset folder and write a ready-to-submit
folder:  <out>/model.py, <out>/preprocess.py, <out>/model.pth

Usage:
    python build_submission.py --data my_data --out submission          # train on all photos (~3-5 min on a T4 GPU)
    python build_submission.py --data my_data --out submission --cv     # also report 5-fold CV error first (~5x longer)
"""
from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common
from recipe import base_cfg, fit_fold, run, _run

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="my_data")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "convnext_tiny"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--temp", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cv", action="store_true", help="Run 5-fold location-grouped CV first and print the error")
    a = ap.parse_args()
    common.DATA_DIR = a.data
    cfg = base_cfg(tag="final", aug="strong", reg_w=1.0, epochs=a.epochs, arch=a.arch,
                   lr=2e-4 if a.arch == "convnext_tiny" else 5e-4)
    print("device:", common.DEVICE)

    t0 = time.time()
    x, y = common.load_data()
    print(f"loaded {len(y)} photos ({time.time() - t0:.0f}s)")

    if a.cv:
        res = run(dict(cfg, tag="cv"), Path(a.out) / "cv")
        r = res["knn_k10"]
        print(f"\n5-fold CV (kNN k=10): {r['mean_m']:.1f} ± {r['std_m']:.1f} m, median {r['median_m']:.1f} m\n")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    net, *_ = fit_fold(x, y, cfg)
    print(f"trained on all photos ({time.time() - t0:.0f}s)")
    emb, _, _ = _run(net, x)  # flip-TTA embeddings, exactly what model.py computes
    feats = F.normalize(emb, dim=1)

    state = {f"backbone.features.{k}": v.cpu() for k, v in net.body.state_dict().items()}
    state.update(db_feats=feats.half(), db_coords=y.double(), knn_k=torch.tensor(a.k),
                 knn_temp=torch.tensor(a.temp), knn_tta=torch.tensor(1))
    if a.arch == "convnext_tiny":  # store weights as fp16 to halve the upload; they load back as fp32
        state = {k: v.half() if k.startswith("backbone.") and v.is_floating_point() else v for k, v in state.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / "model.pth")
    # model.py must allocate the database at its exact size (the course evaluator only loads
    # tensors whose shapes already match), so write the current photo count into it.
    src = (HERE / "model_template.py").read_text()
    src = re.sub(r"^DB_SIZE = \d+", f"DB_SIZE = {len(y)}", src, flags=re.M)
    src = re.sub(r"^ARCH = .*", f'ARCH = "{a.arch}"', src, flags=re.M)
    src = re.sub(r"^FEAT_DIM = \d+", f"FEAT_DIM = {feats.shape[1]}", src, flags=re.M)
    (out / "model.py").write_text(src)
    shutil.copy(HERE / "preprocess.py", out / "preprocess.py")
    print(f"wrote {out}/model.py (DB_SIZE = {len(y)}), preprocess.py, model.pth "
          f"({(out / 'model.pth').stat().st_size / 1e6:.1f} MB)")

    self_test(out, x[:64], y[:64])


def self_test(out: Path, x, y):
    """Load the submission the way the course evaluator does and predict a few training photos."""
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("student_model_check", out / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["student_model_check"] = mod
    spec.loader.exec_module(mod)
    m = mod.Model(weights_path="__no_weights__.pth")      # evaluator: build without weights...
    sd = torch.load(out / "model.pth", map_location="cpu")
    tsd = m.state_dict()
    ok = {k: v for k, v in sd.items() if k in tsd and tsd[k].shape == v.shape}  # ...then shape-matched load
    m.load_state_dict(ok, strict=False)
    missing = [k for k in sd if k not in ok]
    t = time.time()
    pred = np.array(m.predict(list(x)))
    err = common.haversine_m(y.numpy(), pred).mean()
    print(f"self-test: loaded {len(ok)}/{len(sd)} tensors, {len(x)} photos in {time.time() - t:.1f}s, "
          f"error on training photos {err:.2f} m (should be ~0-2 m)")
    if missing or err > 5:
        print("WARNING: self-test failed, do not submit this folder")


if __name__ == "__main__":
    main()
