# Unsupervised Defect Detection for Pill and Capsule Inspection

Detection and localisation of defects on the MVTec AD `pill` and `capsule` categories, using only defect-free images for fitting. Four methods are compared:

| Method | Idea |
|---|---|
| PCA-SPE (baseline) | PCA on pixels, squared prediction error |
| Conv. autoencoder | Reconstruction error |
| PaDiM (ResNet-18) | Gaussian per patch position |
| PatchCore (Wide-ResNet-50-2) | Nearest neighbour in a patch memory bank (re-weighting step omitted) |

## Results

Mean over 5 seeds.

| Method | Pill image AUROC | Pill pixel AUROC | Pill AUPRO | Capsule image AUROC | Capsule pixel AUROC | Capsule AUPRO |
|---|---|---|---|---|---|---|
| PCA-SPE | 0.821 | 0.905 | 0.848 | 0.793 | 0.965 | 0.834 |
| Conv. AE | 0.780 | 0.919 | 0.885 | 0.668 | 0.946 | 0.782 |
| PaDiM | 0.852 | 0.940 | 0.913 | 0.859 | 0.981 | 0.898 |
| PatchCore | **0.962** | **0.975** | **0.931** | **0.977** | **0.988** | **0.928** |

At the 3-sigma threshold calibrated on good validation images, PatchCore recall is 0.69 (pill) and 0.77 (capsule), so the threshold needs care before any practical use.

## Setup

1. Use Python 3.12 (the reported run used 3.12.4).
2. Install the packages (CUDA 12.1 build of PyTorch):
   ```
   pip install -r requirements.txt
   ```
3. Download the `pill` and `capsule` folders from [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (or this [Kaggle copy](https://www.kaggle.com/datasets/ipythonx/mvtec-ad)) and arrange them as:
   ```
   mvtec_anomaly_detection/
     pill/     train/  test/  ground_truth/
     capsule/  train/  test/  ground_truth/
   ```
   To keep the data elsewhere, set `MVTEC_ROOT` to its path.

## Run

Open `anomaly_detection_pill_capsule.ipynb` and run all cells, or:

```
jupyter nbconvert --to notebook --execute anomaly_detection_pill_capsule.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=-1
```

- The first cell expects a CUDA GPU. The reported run used a GTX 1650 (4 GB).
- ImageNet weights are downloaded on the first run.
- `QUICK_MODE=1` runs a short check; its numbers are not the reported results. Use it with a separate `RESULTS_DIR` (for example `results_quick`), otherwise the full run reuses the cached quick runs.
- Runs are cached in `results/runs/`. Delete `results/` to recompute everything.
- The last notebook cell rewrites `README.md` and `requirements.txt`. Restore them with `git checkout README.md requirements.txt` after a full run.

## Authors

Yasmeen Wael, Magda Haytham, Menna Hisham

## Data licence

MVTec AD is released under CC BY-NC-SA 4.0 (non-commercial use). The data is not included in this repository.
