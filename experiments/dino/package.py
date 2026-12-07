"""Write a submission folder for a DinoViT backbone: package(net, feats, y, out, k, temp, tta)."""
import re, shutil, sys
from pathlib import Path
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
sys.path.insert(0, str(R / "teammate_kit"))
sys.path.insert(0, str(HERE))


def package(net, feats, y, out, k, temp, tta):
    from build_submission import self_test
    import common
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = {f"backbone.{n}": v.cpu().half() for n, v in net.state_dict().items()}
    state.update(db_feats=F.normalize(feats, dim=1).half(), db_coords=y.double(), knn_k=torch.tensor(k),
                 knn_temp=torch.tensor(temp), knn_tta=torch.tensor(int(tta)))
    torch.save(state, out / "model.pth")
    src = (R / "teammate_kit/model_template.py").read_text()
    vit = (HERE / "dino_vit.py").read_text()
    classes = vit[vit.index("class Attn"):vit.index("def load_pretrained")]
    def rep(a, b):
        nonlocal src
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    rep("A fine-tuned ImageNet backbone (ARCH below) turns", "A DINOv2 ViT-S/14 backbone turns")
    rep("Built by build_submission.py.", "Built by experiments/dino/package.py.")
    rep("from torch import nn\n", "from torch import nn\nimport torch.nn.functional as F\n")
    rep('ARCH = "efficientnet_b0"\n', "")
    rep("class Model(nn.Module):", classes + "class Model(nn.Module):")
    src, n = re.subn(r"        self\.backbone = getattr.*\n        self\.backbone\.classifier.*\n", f"        self.backbone = {type(net).__name__}()  # weights come from model.pth\n", src)
    assert n == 1
    rep("from torchvision import models, transforms", "from torchvision import transforms")
    src = re.sub(r"^DB_SIZE = \d+", f"DB_SIZE = {len(y)}", src, flags=re.M)
    src = re.sub(r"^FEAT_DIM = \d+", f"FEAT_DIM = {feats.shape[1]}", src, flags=re.M)
    (out / "model.py").write_text(src)
    shutil.copy(R / "teammate_kit/preprocess.py", out / "preprocess.py")
    x, _ = common.load_data()
    self_test(out, x[:64], y[:64])


if __name__ == "__main__":
    import common
    common.DATA_DIR = str(R / "my_data_v2")
    from dino_vit import load_pretrained
    _, y = common.load_data()
    f = torch.load(HERE / "frozen_feats.pt", weights_only=True)["plain"]
    package(load_pretrained(), f, y, R / "submission_dino_frozen", 5, 0.02, False)
