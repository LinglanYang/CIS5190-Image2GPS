"""Package MegaLoc + kNN. The 8448-d output layer is compressed to DIM with an SVD of our photos' descriptors."""
import re, shutil, sys
from frozen import *
DIM = 1024

def basis(db, dim=DIM):
    return torch.linalg.svd(db, full_matrices=False)[2][:dim].T  # [8448, dim]

def package(net, db, y, out, k, temp):
    from build_submission import self_test
    net = net.cpu()
    V = basis(db)
    old = net.aggregator.linear
    new = torch.nn.Linear(old.in_features, DIM)
    new.weight.data, new.bias.data = V.T @ old.weight.data, V.T @ old.bias.data
    net.aggregator.linear = new
    out = R / out
    out.mkdir(exist_ok=True)
    state = {f"net.{n}": v.half() for n, v in net.state_dict().items()}
    state.update(db_feats=F.normalize(db @ V, dim=1).half(), db_coords=y.double(), knn_k=torch.tensor(k), knn_temp=torch.tensor(temp), knn_tta=torch.tensor(0))
    torch.save(state, out / "model.pth")
    src = (R / "teammate_kit/model_template.py").read_text()
    mega = (HERE / "megaloc_model.py").read_text()
    body = "# MegaLoc network, adapted from https://github.com/gmberton/MegaLoc (MIT license)\n" + mega[mega.index("# Code adapted from OpenGlue"):]
    src = re.sub(r"        self\.backbone = getattr.*\n        self\.backbone\.classifier.*\n", "        self.net = MegaLoc(feat_dim=FEAT_DIM)  # not named backbone: the evaluator collapses backbone.backbone.*\n", src)
    src = src.replace("self.backbone(", "self.net(")
    assert "self.backbone" not in src and "self.net = " in src
    for a, b in (("A fine-tuned ImageNet backbone (ARCH below) turns", "MegaLoc (DINOv2-B with SALAD aggregation) turns"),
                 ("Built by build_submission.py.", "Built by experiments/models2/package_mega.py."),
                 ("from pathlib import Path\nfrom typing import Any, Iterable, List, Sequence", "import math\nfrom pathlib import Path\nfrom typing import Any, Iterable, List, Sequence, Tuple"),
                 ("from torch import nn\n", "from torch import nn\nimport torch.nn.functional as F\n"),
                 ("from torchvision import models, transforms", "from torchvision import transforms\nimport torchvision.transforms.functional as tfm"),
                 ('ARCH = "efficientnet_b0"\n', ""), ("class Model(nn.Module):", body + "\n\nclass Model(nn.Module):")):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    src = re.sub(r"^DB_SIZE = \d+", f"DB_SIZE = {len(y)}", src, flags=re.M)
    src = re.sub(r"^FEAT_DIM = \d+", f"FEAT_DIM = {DIM}", src, flags=re.M)
    (out / "model.py").write_text(src)
    shutil.copy(R / "teammate_kit/preprocess.py", out / "preprocess.py")
    x, _ = common.load_data()
    self_test(out, x[:64], y[:64])

if __name__ == "__main__":
    x, y = common.load_data()
    fold = np.asarray(common.folds(y))
    E = torch.load(HERE / "megaloc.pt", weights_only=True)
    for d in (512, 1024):  # does compression cost accuracy? (basis from training folds only)
        e = {"clean": [], "shift": []}
        for f in range(5):
            tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
            V = basis(E["clean"][tr], d)
            D = F.normalize(E["clean"][tr] @ V, dim=1)
            for q in e:
                e[q].append(common.haversine_m(y[va].numpy(), knn(F.normalize(E[q][va] @ V, dim=1) @ D.T, y[tr], 5, .05)))
        print(d, {q: round(float(np.concatenate(v).mean()), 2) for q, v in e.items()}, flush=True)
    package(mega().eval(), E["clean"], y, "submission_megaloc", 5, 0.05)
