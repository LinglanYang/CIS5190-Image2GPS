"""Package fine-tuned (last 4 blocks) + frozen DINOv2 from the already trained weights."""
import torch
from package import package, R
import common
common.DATA_DIR = str(R / "my_data_v2")
from dino_vit import DualDino, load_pretrained
x, y = common.load_data()
net = DualDino()
sd = torch.load(R / "submission_dino_last4/model.pth", map_location="cpu", weights_only=True)
net.tuned.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")})
net.frozen = load_pretrained()
net.to(common.DEVICE).eval()
with torch.no_grad():
    f = torch.cat([net(x[i:i+32].to(common.DEVICE)).cpu() for i in range(0, len(x), 32)])
package(net, f, y, R / "submission_dino_dual", 10, 0.02, False)
