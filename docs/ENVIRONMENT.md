# Runtime environments

All experiments ran on Google Colab (Linux 6.6.159+, glibc 2.39, Python 3.13.18). The versions below are taken from the
`pip freeze` / `env_info.json` files saved in each session.

| Session | Hardware | torch | torchvision | Record |
|---|---|---|---|---|
| Data audit, HOG+SVM (3 Nov 2026) | CPU, 2 vCPU | 2.11.0+cpu | 0.26.0+cpu | `env_info.json` |
| Model training, Optuna, ablation, evaluation | NVIDIA T4 (16 GB) | 2.11.0+cu130 | 0.26.0+cu130 | `pip_freeze_train.txt` |
| Extra CPU latency measurement, fp16 package (19 Nov 2026) | CPU, single thread | 2.14.1+cpu | 0.29.1+cpu | `pip_freeze_final.txt` |

Versions shared by the three sessions: numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, scikit-image 0.25.2, scipy 1.16.3,
matplotlib 3.10.0, Pillow 11.3.0, joblib 1.6.0, timm 1.0.30, ImageHash 4.3.2.
Packages that are not preinstalled on Colab (optuna 5.0.0, grad-cam 1.5.7, captum 0.9.0) are installed at fixed versions with `pip install` in the notebooks that need them.

The latency tables were measured in different sessions, so they should only be compared within the same table.
