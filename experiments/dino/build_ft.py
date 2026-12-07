"""Train fine-tuned DINOv2 on all photos and package it: python build_ft.py <arch> <out> <k> <temp>"""
import sys
import numpy as np, torch
from finetune_cv import CFG, R, common, recipe
from package import package
arch, out, k, t = sys.argv[1], R / sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
x, y = common.load_data()
torch.manual_seed(0)
np.random.seed(0)
net, *_ = recipe.fit_fold(x, y, recipe.base_cfg(aug="strong", reg_w=1.0, arch=arch, lr=CFG[arch]))
package(net.body, recipe._run(net, x)[0], y, out, k, t, True)
