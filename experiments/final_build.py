"""Build the final submission from ALL 1140 photos with the best CV recipe (exp13):
EfficientNet-B0, avg pooling, strong augmentation, 20 m cell classification + regression
auxiliary head, then kNN (k=10, temp 0.02, flip TTA) on the fine-tuned embeddings.
Output: final_submission/{model.py, preprocess.py, model.pth}"""
from pathlib import Path
import shutil, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT, load_data
from recipe import base_cfg, fit_fold, _run

torch.manual_seed(0)
np.random.seed(0)
x, y = load_data()
cfg = base_cfg(tag="final", aug="strong", reg_w=1.0)
net, *_ = fit_fold(x, y, cfg)
emb, _, _ = _run(net, x)                       # flip-TTA embeddings, same as model.py
feats = F.normalize(emb, dim=1)
state = {f"backbone.features.{k}": v.cpu() for k, v in net.body.state_dict().items()}
state.update(db_feats=feats.half(), db_coords=y.double(), knn_k=torch.tensor(10),
             knn_temp=torch.tensor(0.02), knn_tta=torch.tensor(1))
out = Path(__file__).parent / "final_submission"
torch.save(state, out / "model.pth")
shutil.copy(ROOT / "knn_submission" / "model.py", out / "model.py")
shutil.copy(ROOT / "preprocess.py", out / "preprocess.py")
print("saved", out, len(feats))
