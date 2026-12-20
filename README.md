# VS13 · Knee Osteoarthritis Severity (KL 0–4) Classification from Radiographs

MBM6 453 Introduction to Artificial Intelligence course project · Baha Türk · 220709071

Every number comes from `results.csv` and the CSV files in `outputs/final/`; the report was generated from these files.

## Dataset
- **Name:** Knee Osteoarthritis Severity Grading Dataset (Chen, 2018), derived from the OAI
- **Page:** https://data.mendeley.com/datasets/56rmx5bjcr/1 · **DOI:** 10.17632/56rmx5bjcr.1 · **Licence:** CC BY 4.0
- **Part used:** `KneeXrayData.zip` → `kneeKL224` (8,260 images; official split 5,778 / 826 / 1,656)
- The raw data are not included in this submission. The download link, the command and the archive's SHA256 checksum are below.
- **Direct download link:** `https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded`
- **Archive:** `KneeXrayData.zip` (7,171,571,746 bytes)
- **Archive SHA256:** `3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505`

### Download and preparation command
```bash
pip install -r requirements.txt
export KNEE_DATA_ROOT=./data            # raw data and extracted images
export KNEE_OUTPUT_DIR=./outputs
python -m src.data_prep --url "https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded" \
                        --expected-sha256 3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505
```
The command downloads the archive, checks its SHA256 checksum (and stops on a mismatch), extracts only the `kneeKL224`
folder and writes the fixed file lists of the official split (`outputs/splits/`). The data are not re-split; the official
5,778 / 826 / 1,656 split is used as is.

> This model is for education and research; it is **not** a clinical decision support tool.

## Folder structure (submission)
```
220709071_BahaTurk_YZProje/
├── README.md
├── requirements.txt                   # pinned environment (details: docs/ENVIRONMENT.md)
├── 220709071_BahaTurk_YZProje.ipynb   # single notebook that runs start to finish
├── predict.py                         # single image, CPU, no training data needed
├── results.csv                        # one row per model and seed (validation + test metrics, latency)
├── 220709071_BahaTurk_Report.docx / .pdf
├── src/                               # modular source code (data, models, training, evaluation, XAI)
├── deploy/                            # model_fp16.pt + meta.json (class names, preprocessing, temperature, SHA256)
├── outputs/                           # audit, split lists, final tables, figures, XAI outputs
├── notebooks/stages/                  # stage notebooks 01–15
├── tools/                             # results extension, submission package, notebook builders
└── docs/
```
The roles of the `src/` modules:
```
src/
├── config.py           # paths, classes, seeds, constants
├── utils.py            # seeding, logging, environment information
├── data_prep.py        # download, SHA256, kneeKL224 extraction, file lists
├── data.py             # Dataset/DataLoader, augmentation (training only)
├── audit.py            # data audit
├── dup_verify.py       # pixel-level verification of near duplicates
├── baseline.py         # HOG + linear SVM
├── models.py           # 2 CNNs from scratch + 7 transfer models + ViT
├── original.py         # KneeOrdinalNet (original model), design log and variants
├── train.py            # shared training protocol, class balancing
├── optimize.py         # Optuna search
├── seeds.py            # repeats with seeds 42 / 123 / 2026
├── ablation.py         # ablations, control, McNemar
├── hybrid.py           # probability-level fusion (hybrid model)
├── final_eval.py       # test evaluation (once), CI, calibration, latency
├── metrics.py          # all classification metrics
├── results.py          # results.csv management
├── xai.py              # Grad-CAM, Integrated Gradients, rollout and sanity checks
├── challenges.py       # corruption robustness, selective prediction
├── export.py           # deploy/ package
└── plot_style.py, figures_final.py, figures_report.py   # report figures
```

## Reproducing the results (shortest path)
Single executable notebook: **`220709071_BahaTurk_YZProje.ipynb`** (Google Colab, T4 GPU recommended).
1. Upload the submission folder to Google Drive as `MyDrive/YZProje` and open the notebook on Colab.
2. Run all cells from top to bottom. In the default `RETRAIN = False` mode the notebook downloads and audits the data, shows
   the HOG+SVM result and the tables and figures from the saved results, and predicts one image with `predict.py`.
3. With `RETRAIN = True` all training, Optuna, ablation, hybrid and evaluation stages run again in order
   (recorded training time 7.2 hours in total on a T4 GPU; because of Colab's session limit, the stage notebooks are in `notebooks/stages/`).
The stage notebooks (01 → 15) follow the order in which the experiments were actually run.

## Command-line use
```bash
pip install -r requirements.txt
export KNEE_DATA_ROOT=/content/data
python -m src.data_prep --url "<KneeXrayData.zip link>"           # download + extract + file lists
python -m src.audit                                              # data audit
python -m src.dup_verify                                         # near-duplicate verification
python -m src.baseline                                           # HOG+SVM (selection on val only)
python -m src.train --models EfficientNetB0 ResNet50 ...        # model training (selection on validation)
python -c "from src import optimize as O; O.run_search('ConvNeXtTiny'); O.retrain_best('ConvNeXtTiny')"   # Optuna
```

### Test evaluation, XAI and prediction
```bash
python -c "from src import final_eval as F; F.predict_all(); F.analyze(); F.cpu_latency(); F.cpu_latency_extra()"   # test: ONCE
python -c "from src import xai; xai.run()"                         # Grad-CAM, IG, rollout, randomization, deletion curve
python -c "from src import challenges as H; H.robustness(); H.selective()"   # challenge tasks
python -c "from src import export; export.export(); export.export_fp16()"   # deploy/ package
python predict.py sample_image.png                 # single image, CPU (needs deploy/)
python predict.py sample_image.png --temperature   # calibrated with the temperature learned on validation
```
Note: training and experiments were run on Colab in the order of `notebooks/stages/` (01 → 15); with the same seeds
(42, 123, 2026) small GPU-related deviations are possible.

## Deployment package
`deploy/model_fp16.pt` (the original model KneeOrdinalNet, weights stored as float16 because of GitHub's 100 MB limit and
converted to float32 on load) and `deploy/meta.json` (preprocessing mean/standard deviation, temperature, SHA256, float16 check).
Input: a 224×224 knee radiograph. Output: KL0–KL4 probabilities. **For research only; not a clinical decision tool.**

## Stage notebooks (`notebooks/stages/`)
| Notebook | Content |
|---|---|
| `01_data_preparation_and_audit` | download, checksum, file lists, data audit |
| `02_duplicate_check_and_baseline` | pixel-level duplicate check, HOG + linear SVM |
| `03_model_comparison` | balancing comparison, 10 networks (seed 42) |
| `04_hyperparameter_optimization` | Optuna for the best 3 networks |
| `05_multi_seed` | seeds 123 and 2026 for the best 3 networks |
| `06_original_model_design_log` | KneeOrdinalNet design log |
| `07_original_model_optuna` | Optuna for the original model |
| `08_original_model_ablation` | ablations (3 seeds), McNemar |
| `09_control_experiment` | plain ConvNeXt with the same hyperparameters |
| `10_hybrid_model` | fusion methods and member ablation |
| `11_final_test_evaluation` | test set (once), confidence intervals, calibration |
| `12_hog_svm_test_and_figures` | HOG+SVM test, report figures, `deploy/` package |
| `13_xai_and_challenge_tasks` | Grad-CAM/IG/rollout, corruption robustness, selective prediction |
| `14_report_figures` | redraws all report figures from the saved results (no training) |
| `15_latency_and_submission_package` | ablation/control CPU latency, float16 package, submission folder |
