"""Build the exp5 submission from ALL photos: fine-tune EfficientNet-B0 on 20 m cell
classification (same recipe as exp4), then store its features + GPS of every photo as the kNN
database. Output: submission/{model.py, preprocess.py, model.pth}."""
from pathlib import Path
import shutil, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp4_cell_classification"))
import numpy as np
import torch
from torch import nn
from common import load_data, train_loop, batched, cell_ids, ROOT
from run import build, EPOCHS, LR, CELL_M

torch.manual_seed(0)
np.random.seed(0)
x, y = load_data()
_, label = np.unique(cell_ids(y, CELL_M), return_inverse=True)
net = train_loop(build(int(label.max()) + 1), nn.CrossEntropyLoss(label_smoothing=0.1),
                 x, torch.from_numpy(label), EPOCHS, LR)
net.classifier = nn.Identity()  # = features -> avgpool -> flatten, what model.py builds
feats = nn.functional.normalize(batched(lambda b: net(b) + net(torch.flip(b, dims=[3])), x), dim=1)
net = net.cpu().eval()
state = {f"backbone.{k}": v.cpu() for k, v in net.state_dict().items()}
state.update(db_feats=feats.half(), db_coords=y.double(), knn_k=torch.tensor(5),
             knn_temp=torch.tensor(0.02), knn_tta=torch.tensor(1))
out = Path(__file__).parent / "submission"
out.mkdir(exist_ok=True)
torch.save(state, out / "model.pth")
shutil.copy(ROOT / "knn_submission" / "model.py", out / "model.py")
shutil.copy(ROOT / "preprocess.py", out / "preprocess.py")
print("saved", out)
