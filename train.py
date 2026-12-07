from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from model import NormalizedRegressor
from preprocess import prepare_data, compute_norm_stats


def location_split(
    targets: torch.Tensor, val_frac: float, test_frac: float, cell_m: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split into train / val / test by whole map cells (cell_m x cell_m meters), so
    photos taken at the same spot (e.g. the 8 angles of one stop) never land in
    two splits. A plain random split would leak near-identical shots.
    """
    lat = targets[:, 0].double()
    lon = targets[:, 1].double()
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(float(lat.mean())))
    cy = torch.floor(lat * m_per_deg_lat / cell_m).long()
    cx = torch.floor(lon * m_per_deg_lon / cell_m).long()
    cells: dict = {}
    for i, key in enumerate(zip(cy.tolist(), cx.tolist())):
        cells.setdefault(key, []).append(i)

    keys = list(cells)
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(keys), generator=gen).tolist()
    n = len(targets)
    test_n = int(round(test_frac * n))
    val_n = int(round(val_frac * n))
    test_idx: list = []
    val_idx: list = []
    train_idx: list = []
    for k in order:
        if len(test_idx) < test_n:
            test_idx.extend(cells[keys[k]])
        elif len(val_idx) < val_n:
            val_idx.extend(cells[keys[k]])
        else:
            train_idx.extend(cells[keys[k]])
    return (
        torch.tensor(sorted(train_idx), dtype=torch.long),
        torch.tensor(sorted(val_idx), dtype=torch.long),
        torch.tensor(sorted(test_idx), dtype=torch.long),
    )


def haversine_distance_meters(a: Iterable[float], b: Iterable[float]) -> float:
    lat1, lon1 = a
    lat2, lon2 = b
    radius = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    h = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(h))


def batch_iterator(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    shuffle: bool,
) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    count = inputs.size(0)
    indices = torch.randperm(count) if shuffle else torch.arange(count)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        batch_idx = indices[start:stop]
        yield inputs[batch_idx], targets[batch_idx]


def train_one_epoch(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    batches = 0

    for batch_inputs, batch_targets in batch_iterator(
        inputs, targets, batch_size, shuffle
    ):
        images = batch_inputs.to(device)
        labels_deg = batch_targets.to(device)  # raw degrees

        optimizer.zero_grad()
        outputs_norm = model.backbone(images)  # training compares in normalized space
        labels_norm = model.normalize_targets(labels_deg)
        loss = criterion(outputs_norm, labels_norm)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        batches += 1

    return running_loss / max(1, batches)


def evaluate(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    preds, actuals, distances = [], [], []

    with torch.no_grad():
        for batch_inputs, batch_targets in batch_iterator(
            inputs, targets, batch_size, shuffle=False
        ):
            images = batch_inputs.to(device)
            labels_deg = batch_targets.to(device)  # raw degrees

            outputs_deg = model(images)  # model returns degrees in eval mode
            outputs_np = outputs_deg.cpu().numpy()
            labels_np = labels_deg.cpu().numpy()

            preds.append(outputs_np)
            actuals.append(labels_np)
            for pred, actual in zip(outputs_np, labels_np):
                distances.append(haversine_distance_meters(actual, pred))

    preds_np = np.concatenate(preds, axis=0) if preds else np.empty((0, 2))
    actuals_np = np.concatenate(actuals, axis=0) if actuals else np.empty((0, 2))

    mae = mean_absolute_error(actuals_np, preds_np) if len(preds_np) else float("nan")
    rmse = (
        mean_squared_error(actuals_np, preds_np) ** 0.5
        if len(preds_np)
        else float("nan")
    )
    avg_distance = float(np.mean(distances)) if distances else float("nan")

    return {"mae": mae, "rmse": rmse, "avg_distance_m": avg_distance}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Image-to-GPS model.")
    parser.add_argument("--train-dir", default="my_data")
    parser.add_argument(
        "--val-dir",
        default=None,
        help="Separate val folder. If omitted, --train-dir is split train/val/test by location.",
    )
    parser.add_argument("--val-frac", type=float, default=0.2, help="Share of images for val.")
    parser.add_argument("--test-frac", type=float, default=0.2, help="Share of images for test.")
    parser.add_argument("--cell-m", type=float, default=15.0, help="Grid cell size (m) for the location split.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--shuffle", action="store_true")
    parser.set_defaults(shuffle=True)
    parser.add_argument(
        "--output",
        default="model.pth",
        help="Checkpoint path.",
    )
    return parser.parse_args()


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    device = resolve_device()

    test_inputs = test_targets = None
    if args.val_dir:
        train_inputs, train_targets = prepare_data(args.train_dir)
        val_inputs, val_targets = prepare_data(args.val_dir)
    else:
        all_inputs, all_targets = prepare_data(args.train_dir)
        tr_idx, va_idx, te_idx = location_split(
            all_targets, args.val_frac, args.test_frac, args.cell_m, args.seed
        )
        train_inputs, train_targets = all_inputs[tr_idx], all_targets[tr_idx]
        val_inputs, val_targets = all_inputs[va_idx], all_targets[va_idx]
        if len(te_idx):
            test_inputs, test_targets = all_inputs[te_idx], all_targets[te_idx]
        del all_inputs
    n_test = 0 if test_targets is None else len(test_targets)
    print(f"train: {len(train_targets)}  val: {len(val_targets)}  test: {n_test} images")

    stats = compute_norm_stats(train_targets)  # from the training images only
    model = NormalizedRegressor(pretrained=True)
    model.set_normalization(stats)
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    best_dist, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_inputs,
            train_targets,
            args.batch_size,
            args.shuffle,
            optimizer,
            criterion,
            device,
        )
        scheduler.step()
        metrics = evaluate(
            model,
            val_inputs,
            val_targets,
            args.batch_size,
            device,
        )

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"- train_loss: {train_loss:.4f} "
            f"- val_mae: {metrics['mae']:.4f} "
            f"- val_rmse: {metrics['rmse']:.4f} "
            f"- val_avg_distance_m: {metrics['avg_distance_m']:.2f}"
        )
        if metrics["avg_distance_m"] < best_dist:
            best_dist, best_epoch = metrics["avg_distance_m"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}

    if best_state is None:
        # No val images (e.g. --val-frac 0): keep the last epoch.
        best_state = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
        print("\nNo val set: saving the last epoch.")
    else:
        # Keep the epoch with the best val distance, not just the last one.
        model.backbone.load_state_dict(best_state)
        print(f"\nBest epoch: {best_epoch} (val_avg_distance_m {best_dist:.2f})")
    if test_inputs is not None:
        test_metrics = evaluate(model, test_inputs, test_targets, args.batch_size, device)
        print(f"TEST avg_distance_m: {test_metrics['avg_distance_m']:.2f}  <- report this number")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Save with the same key names as model.Model ("model.backbone.*") so the
    # leaderboard backend can load it straight into Model().
    state = {f"model.{k}": v for k, v in best_state.items()}
    torch.save(state, output_path)
    print(f"Model weights saved to {output_path.resolve()}")

    print("\nPaste these into model.py (must match this model.pth):")
    print(f"LAT_MEAN = {stats.lat_mean!r}")
    print(f"LAT_STD = {stats.lat_std!r}")
    print(f"LON_MEAN = {stats.lon_mean!r}")
    print(f"LON_STD = {stats.lon_std!r}")


if __name__ == "__main__":
    main()
