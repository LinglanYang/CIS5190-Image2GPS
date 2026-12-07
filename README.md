# Image2GPS

CIS 4190/5190 Project A, group 305516 (Applied Machine Forgetting).

The final model finds the 3 most similar photos in our dataset, using two frozen place-recognition
networks (MegaLoc and BoQ), and averages their GPS. Leaderboard error: 11.15 m.

## Run the final model

```
pip install -r requirements.txt
```

Download our dataset from Hugging Face (link in the report) into `my_data_clean/` next to this README, so that
`my_data_clean/metadata.csv` exists. Then:

```
cd final
python build_final.py --data ../my_data_clean --out model.pth
python evaluate.py --data ../my_data_clean
```

`build_final.py` downloads the two pretrained networks and writes `model.pth` (about 430 MB, not included here).
The leaderboard takes `model.py`, `preprocess.py` and `model.pth`. `evaluate.py` prints the leave-one-stop-out error.

## Report

The latest written report is [`latex_report_v6_overleaf.pdf`](latex_report_v6_overleaf.pdf).

## Folders

| Path | Contents |
|---|---|
| `final/` | Final model |
| `train.py`, `model.py`, `preprocess.py` | ResNet-18 regression baseline |
| `knn_cv.py` | First kNN with ImageNet features |
| `teammate_kit/` | EfficientNet-B0 training, adding photos to the dataset, shared helpers |
| `experiments/exp*`, `experiments/v2` | Cross-validation of the early models, with results and logs |
| `experiments/dino` | DINOv2-S, frozen and fine-tuned |
| `experiments/models2` | MegaLoc, BoQ, SALAD, EigenPlaces, label checks, fine-tuning, report figures |

The scripts in `experiments/` are the ones we ran while exploring. `exp*` read the first 1,140 photos from `my_data/`;
`v2`, `dino` and `models2` read all 1,687 photos from `my_data_v2/`. We publish the cleaned 1,661 photos, so numbers
from re-running them on that set will differ slightly from the saved logs. `dino` and `models2` expect pretrained
weights in `~/.cache/torch/hub/checkpoints`, and `models2/frozen.py` has to run first because it caches the features.

## Code and weights from others

The full license texts are in `licenses/`.

| Project | License | How we use it |
|---|---|---|
| [MegaLoc](https://github.com/gmberton/MegaLoc) | MIT | Pretrained weights and network code, modified (`final/model.py`, `experiments/models2/megaloc_model.py`) |
| [Bag-of-Queries (BoQ)](https://github.com/amaralibey/Bag-of-Queries) | MIT | Pretrained weights and network code, modified (`final/model.py`, `experiments/models2/vpr_more.py`) |
| [OpenGlue](https://github.com/ucuapps/OpenGlue) | MIT | Optimal transport code inside MegaLoc |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Apache 2.0 | Backbone of MegaLoc and BoQ; pretrained weights in experiments |
| [SALAD](https://github.com/serizba/salad) | GPL-3.0 | The aggregation layer in MegaLoc's official code (`FeatureAggregator`) closely follows SALAD's. We took it from MegaLoc, which is released under MIT. SALAD's own weights are used in experiments only and not included here |
| [EigenPlaces](https://github.com/gmberton/EigenPlaces) | MIT | Pretrained weights, experiments only, not included here. The small wrapper in `vpr_more.py` is not copied from the repository |

`train.py`, `model.py` and `preprocess.py` started from the course baseline.

We used Claude (Anthropic) and Codex (OpenAI) to assist with coding, identify related work, provide
technical suggestions, and improve the grammar and clarity of this report.
