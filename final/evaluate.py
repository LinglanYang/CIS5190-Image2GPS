"""
Leave-one-stop-out error of the final model on our own photos.

    python evaluate.py --data ../my_data_clean

Each photo is located using only photos from other stops that are more than
3 m away, because photos from the same stop would make the test too easy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_final import K, TEMP, W_BOQ, W_MEGALOC, embed, load_boq, load_megaloc
import torch
from preprocess import prepare_data


def haversine_m(a, b):
    """Distance in metres between lat/lon arrays (broadcasts)."""
    a, b = np.radians(a), np.radians(b)
    dlat, dlon = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(dlon / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../my_data_clean")
    args = ap.parse_args()

    x, y = prepare_data(args.data)
    y = y.double()
    stop = pd.read_csv(Path(args.data) / "metadata.csv").location_id.values
    gps = y.numpy()
    dist = haversine_m(gps[:, None], gps[None])
    exclude = torch.tensor((stop[:, None] == stop[None]) | (dist < 3))

    f_mega, f_boq = embed(load_megaloc(), x), embed(load_boq(), x)
    sim_mega, sim_boq = f_mega @ f_mega.T, f_boq @ f_boq.T

    for name, sim in [("MegaLoc", sim_mega), ("BoQ", sim_boq),
                      ("MegaLoc + BoQ", W_MEGALOC * sim_mega + W_BOQ * sim_boq)]:
        top, idx = sim.masked_fill(exclude, -9).topk(K, dim=1)
        w = torch.softmax(top / TEMP, dim=1).double()
        pred = (w[..., None] * y[idx]).sum(1).numpy()
        err = haversine_m(pred, gps)
        print(f"{name:14s} mean {err.mean():.2f} m, median {np.median(err):.2f} m")


if __name__ == "__main__":
    main()
