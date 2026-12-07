"""
Build model.pth for the final model (MegaLoc + BoQ retrieval).

    python build_final.py --data ../my_data_clean --out model.pth

Neither network is trained here. We run both over our photos, compress each
descriptor to 1024-d with an SVD, and save the descriptors with their GPS.
"""
import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # bicubic resize is missing on Apple GPUs

import torch
import torch.nn.functional as F

import model as M
from preprocess import prepare_data

MEGALOC_URL = "https://github.com/gmberton/MegaLoc/releases/download/v1.0/megaloc.torch"
BOQ_URL = "https://github.com/amaralibey/Bag-of-Queries/releases/download/v1.0/dinov2_12288.pth"
DIM = 1024
W_MEGALOC, W_BOQ = 2 / 3, 1 / 3
K, TEMP = 3, 0.1


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_net(net, url, prefix):
    sd = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    sd = {k.replace(prefix, "backbone."): v for k, v in sd.items() if "mask_token" not in k}
    if isinstance(net, M.BoQ):  # its final norm is an Identity
        sd = {k: v for k, v in sd.items() if not k.startswith("backbone.norm.")}
    net.load_state_dict(sd)
    return net.eval()


def load_megaloc():
    return load_net(M.MegaLoc(), MEGALOC_URL, "backbone.model.")


def load_boq():
    return load_net(M.BoQ(), BOQ_URL, "backbone.dino.")


@torch.no_grad()
def embed(net, x, batch_size=32):
    device = get_device()
    net.to(device)
    feats = [net(x[i:i + batch_size].to(device)).float().cpu() for i in range(0, len(x), batch_size)]
    net.cpu()
    return F.normalize(torch.cat(feats), dim=1)


def svd_basis(feats):
    return torch.linalg.svd(feats, full_matrices=False)[2][:DIM].T


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../my_data_clean")
    ap.add_argument("--out", default="model.pth")
    args = ap.parse_args()

    x, y = prepare_data(args.data)
    if len(x) != M.DB_SIZE:
        raise SystemExit(f"{len(x)} photos found: set DB_SIZE = {len(x)} in model.py first")

    megaloc, boq = load_megaloc(), load_boq()
    f_mega, f_boq = embed(megaloc, x), embed(boq, x)
    v_mega, v_boq = svd_basis(f_mega), svd_basis(f_boq)

    # MegaLoc ends in a linear layer, so its projection can be folded into that layer
    old = megaloc.aggregator.linear
    new = torch.nn.Linear(old.in_features, DIM)
    new.weight.data = v_mega.T @ old.weight
    new.bias.data = v_mega.T @ old.bias
    megaloc.aggregator.linear = new

    # sqrt weights: the dot product of two joined vectors is then the weighted similarity
    db = torch.cat([F.normalize(f_mega @ v_mega, dim=1) * W_MEGALOC ** 0.5,
                    F.normalize(f_boq @ v_boq, dim=1) * W_BOQ ** 0.5], 1)

    state = {f"net.mega.{k}": v.half() for k, v in megaloc.state_dict().items()}
    state.update({f"net.boq.{k}": v.half() for k, v in boq.state_dict().items()})
    state["net.proj"] = v_boq.half()
    state["db_feats"] = db.half()
    state["db_coords"] = y.double()
    state["knn_k"] = torch.tensor(K)
    state["knn_temp"] = torch.tensor(TEMP)
    state["knn_tta"] = torch.tensor(0)
    torch.save(state, args.out)
    print(f"saved {args.out} with {len(x)} photos")


if __name__ == "__main__":
    main()
