"""Builds the stage notebooks notebooks/stages/01-15 (developer tool).

  python tools/make_stage_notebooks.py

The stages are the order in which the experiments were actually run on Colab. Each notebook only calls functions
from src/; the single start-to-finish notebook is built by tools/make_main_notebook.py.
"""
from pathlib import Path

import nbformat as nbf

from nb_common import DATA_CELL, SETUP_CELL

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
ROOT = Path(__file__).resolve().parents[1] / "notebooks" / "stages"
META_GPU = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
META_CPU = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}

GPU_CHECK = ("import torch\n"
             "assert torch.cuda.is_available(), 'No GPU! Colab: Runtime > Change runtime type > T4 GPU'\n"
             "print(torch.__version__, torch.cuda.get_device_name(0))")
PIP_BASE = "!pip install -q imagehash==4.3.2 tabulate==0.9.0"
PIP_TRAIN = PIP_BASE + " timm==1.0.30\n" + GPU_CHECK
PIP_OPTUNA = PIP_BASE + " timm==1.0.30 optuna==5.0.0\n" + GPU_CHECK
PIP_EVAL = PIP_BASE + " timm==1.0.30 grad-cam==1.5.7 captum==0.9.0 scikit-image==0.25.2\nimport torch\nprint(torch.__version__, torch.cuda.is_available())"


def write(cells, name, meta=META_GPU):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = meta
    ROOT.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, ROOT / name)
    print(ROOT / name)


# --------------------------------------------------------------------------- 01
write([
    md("# 01 · Data preparation and data audit (VS13 – kneeKL224)\n\n"
       "1. Mounts Google Drive and moves to the project folder\n"
       "2. Installs the extra libraries and saves the environment information\n"
       "3. Downloads `KneeXrayData.zip` (or copies it from the Drive cache), checks its SHA256 checksum and extracts **only `kneeKL224`** to the session disk\n"
       "4. Builds the official train/val/test file lists (the split is not changed)\n"
       "5. Runs the data audit: integrity, class distribution, sizes, outlier images, pHash near-duplicate scan, patient overlap\n\n"
       "No GPU is needed. The first run downloads 7.17 GB (about 10–20 min); later sessions copy the archive from Drive."),
    md("## 1. Drive and project folder"),
    code(SETUP_CELL),
    md("## 2. Installation and environment information"),
    code(PIP_BASE + "\n"
         "!mkdir -p outputs/env && pip freeze > outputs/env/pip_freeze.txt\n\n"
         "from src.utils import env_info, save_json, set_seed\n"
         "from src import config as C\n"
         "set_seed(C.SEED)\n"
         "info = env_info(); save_json(info, C.OUTPUT_DIR / 'env' / 'env_info.json'); info"),
    md("## 3. Download, checksum and extraction"),
    code(DATA_CELL + "\n"
         "if not (C.SPLITS_DIR / 'split_info.json').exists():   # build the file lists from the official split\n"
         "    data_prep.main(['--skip-extract'])\n"
         "print(open(C.SPLITS_DIR / 'split_info.json').read())"),
    md("## 4. Data audit"),
    code("from src import audit\n"
         "audit.main([])"),
    code("from IPython.display import Markdown, Image, display\n"
         "display(Markdown(open(C.AUDIT_DIR / 'audit_summary.md', encoding='utf-8').read()))"),
    md("## 5. Figures"),
    code("for f in sorted(C.FIG_DIR.glob('audit_*.png')):\n"
         "    print(f.name); display(Image(filename=str(f), width=900))"),
    md("Outputs: `outputs/audit/` and `outputs/figures/audit_*.png`. The file lists are fixed under `outputs/splits/`; "
       "every later experiment uses these lists."),
], "01_data_preparation_and_audit.ipynb", META_CPU)

# --------------------------------------------------------------------------- 02
write([
    md("# 02 · Near-duplicate verification and classical baseline (HOG + linear SVM)\n\n"
       "1. Verifies the pHash candidates at pixel level with SSIM and correlation\n"
       "2. Trains the HOG + linear SVM baseline; hyperparameters are chosen by macro F1 **on the validation set only**\n\n"
       "The test set is not touched here. No GPU is needed (about 15–25 min)."),
    code(SETUP_CELL),
    code(PIP_BASE),
    code(DATA_CELL),
    md("## 1. Verification of the pHash candidates"),
    code("from src import dup_verify\ndup_verify.main([])\n"
         "from IPython.display import Image, display\n"
         "display(Image(filename=str(C.FIG_DIR / 'audit_duplicate_verification.png'), width=600))"),
    md("## 2. HOG + linear SVM"),
    code("from src import baseline\nbaseline.main([])"),
    code("import pandas as pd\n"
         "g = pd.read_csv(C.OUTPUT_DIR / 'models/baseline_hog_svm/grid_search_val.csv')\n"
         "cols = ['ppc','C','class_weight','n_features','val_macro_f1','val_balanced_accuracy','val_qwk','val_accuracy']\n"
         "display(g[cols].sort_values('val_macro_f1', ascending=False).round(4))\n"
         "display(pd.read_csv(C.OUTPUT_DIR / 'models/baseline_hog_svm/val_per_class.csv').round(3))"),
    md("Outputs: `outputs/audit/duplicate_verification.json`, `outputs/models/baseline_hog_svm/grid_search_val.csv`, `outputs/results.csv`."),
], "02_duplicate_check_and_baseline.ipynb", META_CPU)

# --------------------------------------------------------------------------- 03
write([
    md("# 03 · Model comparison (10 models: 2 CNNs from scratch, 7 transfer, 1 ViT)\n\n"
       "**Turn on the GPU first** (Colab: `Runtime → Change runtime type → T4 GPU`).\n\n"
       "1. Installation, GPU check, data\n"
       "2. Quick trial (≈5 min): do the downloads and the training loop work?\n"
       "3. **Balancing comparison** (validation only): unweighted CE, weighted CE, focal, weighted sampling → the winner is used for all models\n"
       "4. Training of the 10 models (seed 42). **Finished runs are skipped**: if the session drops, simply run the notebook again\n"
       "5. Summary table\n\n"
       "The test set is **never loaded** in this notebook."),
    code(SETUP_CELL),
    code(PIP_TRAIN + "\n!mkdir -p outputs/env && pip freeze > outputs/env/pip_freeze_train.txt"),
    code(DATA_CELL),
    md("## Verified near-duplicate pairs (visual)"),
    code("from src import dup_verify\n"
         "from IPython.display import Image, display\n"
         "dup_verify.main([])\n"
         "display(Image(filename=str(C.FIG_DIR / 'audit_confirmed_duplicates.png'), width=900))"),
    md("## Quick trial\n\nChecks the ImageNet weight download and the training loop on a small subset (1 epoch)."),
    code("from src.train import train_model\n"
         "for k in ['EfficientNetB0', 'SimpleCNN']:\n"
         "    train_model(k, 42, name=f'{k}__quick', subset_fraction=0.1, max_epochs_override=1, force=True)"),
    md("## Balancing comparison (validation only)\n\n"
       "Four options with EfficientNet-B0 (≈10–15 min each). The winner is written to `outputs/balancing_choice.json`."),
    code("from src.train import balancing_comparison, get_chosen_loss\n"
         "import json, pandas as pd\n"
         "if not (C.OUTPUT_DIR / 'balancing_choice.json').exists():\n"
         "    balancing_comparison('EfficientNetB0')\n"
         "ch = json.load(open(C.OUTPUT_DIR / 'balancing_choice.json'))\n"
         "display(pd.DataFrame(ch['results']).T.round(4)); print('Chosen loss:', ch['chosen_loss'])"),
    md("## Training of the 10 models\n\nFastest to slowest. Each run is written to Drive when it finishes."),
    code("from src.models import ZOO\n"
         "ORDER = ['EfficientNetB0', 'MobileNetV3L', 'SimpleCNN', 'MiniResNet', 'ResNet50', 'DenseNet121',\n"
         "         'ConvNeXtTiny', 'DeiTSmall', 'Xception', 'InceptionV3']\n"
         "assert set(ORDER) == set(ZOO) - {'Original'}\n"
         "LOSS = get_chosen_loss(); print('Shared loss:', LOSS)\n"
         "for k in ORDER:\n"
         "    train_model(k, 42, loss=LOSS)"),
    md("## Summary (validation)"),
    code("r = pd.read_csv(C.OUTPUT_DIR / 'results.csv')\n"
         "r = r[~r.model_name.str.contains('__')]\n"
         "cols = ['model_name','param_count','epochs','train_time_s','latency_ms_median','val_accuracy',\n"
         "        'val_balanced_accuracy','val_macro_f1','val_qwk','val_mae_grade','val_roc_auc_macro']\n"
         "display(r[cols].sort_values('val_macro_f1', ascending=False).round(4))"),
], "03_model_comparison.ipynb")

# --------------------------------------------------------------------------- 04
write([
    md("# 04 · Hyperparameter optimization (Optuna) — the 3 strongest models\n\n"
       "**Turn on the GPU first** (T4).\n\n"
       "- Candidates: the best 3 models by validation macro F1 in `results.csv` (chosen automatically)\n"
       "- **25 trials** per model on a fixed-seed 40% subset of the training set with a reduced epoch budget; pruning with MedianPruner\n"
       "- Objective: validation macro F1. **The test set is not loaded.**\n"
       "- Afterwards the model is retrained on the **full training set** with the best parameters (`<model>__opt`)\n"
       "- If the session drops, run the notebook again: finished trials are read from Drive and the search resumes\n\n"
       "About 40–60 min per model (2–3 h in total)."),
    code(SETUP_CELL),
    code(PIP_OPTUNA),
    code(DATA_CELL),
    md("## Choosing the candidates"),
    code("from src import optimize as O\n"
         "import pandas as pd\n"
         "CANDIDATES = O.top_candidates(3)\n"
         "print('Optuna candidates (by val macro F1):', CANDIDATES)\n"
         "r = pd.read_csv(C.OUTPUT_DIR / 'results.csv')\n"
         "display(r[r.model_name.isin(CANDIDATES)][['model_name','val_macro_f1','val_balanced_accuracy','val_qwk']].round(4))"),
    md("## Search + retraining\n\nRuns for each candidate in turn."),
    code("from IPython.display import Image, display\n"
         "for key in CANDIDATES:\n"
         "    O.run_search(key, n_trials=25, subset_fraction=0.4)\n"
         "    O.retrain_best(key)\n"
         "    display(Image(filename=str(C.FIG_DIR / f'optuna_{key}.png'), width=900))"),
    md("## Summary: default vs Optuna-tuned (validation)"),
    code("import json\n"
         "r = pd.read_csv(C.OUTPUT_DIR / 'results.csv')\n"
         "rows = []\n"
         "for k in CANDIDATES:\n"
         "    a = r[r.model_name == k].iloc[0]; b = r[r.model_name == f'{k}__opt'].iloc[0]\n"
         "    s = json.load(open(C.OUTPUT_DIR / 'optuna' / k / 'search_summary.json'))\n"
         "    rows.append({'model': k, 'F1_default': a.val_macro_f1, 'F1_optuna': b.val_macro_f1,\n"
         "                 'difference': b.val_macro_f1 - a.val_macro_f1, 'QWK_default': a.val_qwk, 'QWK_optuna': b.val_qwk,\n"
         "                 'trials': s['trial_states']})\n"
         "display(pd.DataFrame(rows).round(4))\n"
         "for k in CANDIDATES:\n"
         "    print(k, json.load(open(C.OUTPUT_DIR / 'optuna' / k / 'search_summary.json'))['best_params'])"),
], "04_hyperparameter_optimization.ipynb")

# --------------------------------------------------------------------------- 05
write([
    md("# 05 · Multiple seeds: seed 123 and 2026 repeats of the best 3 models\n\n"
       "**Turn on the GPU first** (T4). ConvNeXt-Tiny, DeiT-Small and ResNet50 are trained on the full training set "
       "with the best Optuna parameters and two new seeds (123, 2026); seed 42 already exists.\n\n"
       "- The data split is fixed; only weight initialization, data order and augmentation randomness change\n"
       "- 6 runs, about 50 minutes in total. Finished runs are skipped\n"
       "- The summary uses **validation** only. The test set is not loaded\n"
       "- \"Best existing model\" rule: the model with the highest 3-seed mean validation macro F1"),
    code(SETUP_CELL),
    code(PIP_OPTUNA),
    code(DATA_CELL),
    md("## Seed 123 and 2026 runs"),
    code("from src import optimize as O, seeds as SD\n"
         "import pandas as pd\n"
         "KEYS = O.top_candidates(3); print('Models:', KEYS)\n"
         "SD.run_seeds(KEYS, seeds=(123, 2026))"),
    md("## Summary (validation, mean ± SD over 3 seeds)"),
    code("import json\n"
         "df = SD.summarize(KEYS)\n"
         "show = df[['model','n_seeds','val_macro_f1_mean','val_macro_f1_std','val_balanced_accuracy_mean','val_qwk_mean',\n"
         "           'val_qwk_std','val_mae_grade_mean','val_accuracy_mean']]\n"
         "display(show.round(4))\n"
         "print(json.load(open(C.OUTPUT_DIR / 'best_existing_model.json'))['best_existing_model'])"),
], "05_multi_seed.ipynb")

# --------------------------------------------------------------------------- 06
write([
    md("# 06 · Original model: KneeOrdinalNet design log\n\n"
       "**Turn on the GPU first** (T4). ConvNeXt-Tiny backbone + 4 components specific to this data. The versions are added in order:\n\n"
       "| Version | Content |\n|---|---|\n"
       "| Orig_v1 | multi-scale average+max pooling (B), CE+sampler |\n"
       "| Orig_v2 | v1 + joint-line row attention (C) |\n"
       "| Orig_v3 | v2 + ordinal loss (D) |\n"
       "| Orig_full | v3 + input contrast standardization (A) |\n\n"
       "- Hyperparameters: the Optuna best of ConvNeXt-Tiny (fair comparison, same backbone)\n"
       "- Seed 42, 4 runs, about 35–40 minutes; finished runs are skipped\n"
       "- **Validation** only; the test set is not loaded"),
    code(SETUP_CELL),
    code(PIP_OPTUNA),
    code(DATA_CELL),
    md("## Architecture summary (for the block diagram)"),
    code("from src import original as OR\n"
         "from src.models import build_model, count_params\n"
         "m = build_model('Original', pretrained=False)\n"
         "arch = OR.architecture_summary(m)\n"
         "display(arch)\n"
         "arch.to_csv(C.OUTPUT_DIR / 'original_architecture.csv', index=False)\n"
         "print('total parameters:', sum(p.numel() for p in m.parameters()), '| added:', sum(p.numel() for p in m.new_parameters()))\n"
         "del m"),
    md("## Design log runs"),
    code("import pandas as pd\n"
         "print('hyperparameters:', OR.convnext_hparams())\n"
         "for v in OR.DESIGN_LOG:\n"
         "    OR.train_variant(v, seed=42)"),
    md("## Comparison of the versions (validation)"),
    code("res = pd.read_csv(C.OUTPUT_DIR / 'results.csv')\n"
         "cols = [c for c in ['model_name','seed','val_macro_f1','val_balanced_accuracy','val_qwk','val_mae_grade','val_accuracy',\n"
         "                     'val_distant_error_rate','param_count','epochs'] if c in res.columns]\n"
         "log = res[res.model_name.isin(OR.DESIGN_LOG + ['ConvNeXtTiny__opt'])][cols]\n"
         "display(log.round(4))\n"
         "log.to_csv(C.OUTPUT_DIR / 'original_design_log.csv', index=False)"),
], "06_original_model_design_log.ipynb")

# --------------------------------------------------------------------------- 07
write([
    md("# 07 · Original model: Optuna hyperparameter search\n\n"
       "**Turn on the GPU first** (T4). 25 trials for the original model (Orig_full: all components).\n\n"
       "- Search space: the same as for the other models + the original loss's `ordinal_sigma` and `ordinal_lambda` "
       "(the ordinal loss does not use label smoothing, so `label_smoothing` is not searched)\n"
       "- First trial: the best parameters of the same backbone (ConvNeXt-Tiny), a fair starting point\n"
       "- Same budget: 40% of the training set, 3+10 epochs, MedianPruner; objective validation macro F1\n"
       "- About 1–1.5 hours. If the session drops, run the notebook again and it resumes\n"
       "- Finally retrained on the full training set with the best parameters and seed 42 (`Orig_full__opt`)\n"
       "- The test set is not loaded"),
    code(SETUP_CELL), code(PIP_OPTUNA), code(DATA_CELL),
    md("## Search"),
    code("from src import optimize as O, original as OR\n"
         "warm = {k: v for k, v in OR.convnext_hparams().items() if k != 'label_smoothing'}\n"
         "warm.update(ordinal_sigma=0.75, ordinal_lambda=0.3)\n"
         "spec = OR.VARIANTS['Orig_full']\n"
         "study = O.run_search('Original', n_trials=25, subset_fraction=0.4, loss=spec['loss'],\n"
         "                     model_kwargs=spec['model'], warm_start=warm)\n"
         "print(study.best_params, study.best_value)"),
    md("## Full training with the best parameters (seed 42)"),
    code("r = O.retrain_best('Original', seed=42, name='Orig_full__opt', loss=spec['loss'], model_kwargs=spec['model'])\n"
         "r['val_metrics']"),
], "07_original_model_optuna.ipynb")

# --------------------------------------------------------------------------- 08
write([
    md("# 08 · Original model: ablations (3 seeds) and McNemar\n\n"
       "**Turn on the GPU first** (T4). 5 variants × 3 seeds (42, 123, 2026), all with the original model's Optuna hyperparameters:\n\n"
       "| Variant | What is removed |\n|---|---|\n"
       "| full | nothing |\n| - multi-scale fusion | last-stage features only |\n"
       "| - row attention | no RowAttention |\n| - ordinal loss | CE+sampler instead |\n"
       "| - input contrast standardization | no per-image standardization |\n\n"
       "- 15 runs (`Orig_full__opt` seed 42 already exists), 2–2.5 hours in total. Finished runs are skipped\n"
       "- **Validation** only. McNemar: full model vs the ablation without the most contributing component, per seed"),
    code(SETUP_CELL), code(PIP_OPTUNA), code(DATA_CELL),
    md("## Runs"),
    code("from src import ablation as A\n"
         "A.run_ablations(seeds=(42, 123, 2026))"),
    md("## Summary"),
    code("import json\n"
         "df = A.summarize(seeds=(42, 123, 2026))\n"
         "show = df[['variant','n_seeds','param_count','val_macro_f1_mean','val_macro_f1_std','delta_f1_vs_full',\n"
         "           'val_qwk_mean','val_mae_grade_mean','val_distant_error_rate_mean','val_accuracy_mean']]\n"
         "display(show.round(4))\n"
         "print(json.dumps(json.load(open(C.OUTPUT_DIR / 'ablation_mcnemar.json')), indent=1))"),
], "08_original_model_ablation.ipynb")

# --------------------------------------------------------------------------- 09
write([
    md("# 09 · Control experiment and all McNemar tests\n\n"
       "**Turn on the GPU first** (T4). Question: does the original model's gain over ConvNeXt come from the design or from the new hyperparameters?\n\n"
       "- Control: ConvNeXt-Tiny without any original component, with the **same** Optuna hyperparameters (3 seeds, about 35 minutes)\n"
       "- Then per-seed McNemar tests between the full model and every ablation and the control (no new training)\n"
       "- **Validation** only"),
    code(SETUP_CELL), code(PIP_OPTUNA), code(DATA_CELL),
    code("from src import ablation as A\n"
         "A.run_control(seeds=(42, 123, 2026))"),
    code("import pandas as pd, json\n"
         "mc = A.control_summary(seeds=(42, 123, 2026))\n"
         "display(mc.round(4))\n"
         "print(json.dumps(json.load(open(C.OUTPUT_DIR / 'control_summary.json')), indent=1))"),
], "09_control_experiment.ipynb")

# --------------------------------------------------------------------------- 10
write([
    md("# 10 · Hybrid model: fusion methods and member ablation\n\n"
       "**No GPU needed** (the saved validation probabilities are fused; a few minutes). Members: Orig (original), DeiT, ConvNeXt, ResNet50 "
       "(`__opt` models, each seed with its own seed). Weights and the meta-learner are chosen by macro F1 (project rule).\n\n"
       "- 4 fusion methods: `mean` (equal weights), `weighted` (weights on validation), `stack` (logistic regression meta-learner), "
       "`mean_ord` (mean + ordinal decision rule)\n"
       "- 11 member sets (all combinations of 2, 3 and 4 members) = member ablation\n"
       "- For learned methods the validation results use 5-fold cross-validation (out-of-fold), so they are not optimistic\n"
       "- **Validation** only; the test set is not used"),
    code(SETUP_CELL),
    code("from src import hybrid as H\n"
         "import pandas as pd\n"
         "summ = H.run_all(seeds=(42, 123, 2026))\n"
         "show = ['method','members','macro_f1_mean','macro_f1_std','qwk_mean','mae_grade_mean','distant_error_rate_mean','accuracy_mean']\n"
         "display(summ[show].head(15).round(4))"),
    md("## Member ablation (parameter-free `mean` method only, so that the method effect does not mix in)"),
    code("display(summ[summ.method == 'mean'].sort_values('macro_f1_mean', ascending=False)[show].round(4))\n"
         "print(H.choose_final(summ))"),
], "10_hybrid_model.ipynb", META_CPU)

# --------------------------------------------------------------------------- 11
write([
    md("# 11 · Final test evaluation\n\n"
       "**This notebook uses the test set. All selections (best model, hybrid, ablation target) were made on the "
       "validation set and frozen before this point.** Each model predicts on the test set only once; the probabilities "
       "are stored and every later analysis is computed from them.\n\n"
       "- Turn on the GPU first (T4). About 20–30 min (test: 1,656 images × ~40 runs)\n"
       "- If the session drops, run it again; runs that already have predictions are skipped\n"
       "- Outputs: `outputs/final/`"),
    code(SETUP_CELL), code(PIP_EVAL), code(DATA_CELL),
    md("## 1 · Freeze and save the selections"),
    code("from src import final_eval as F\nimport json\nprint(json.dumps(F.freeze(), indent=2))"),
    md("## 2 · Test probabilities (each run once)"),
    code("F.predict_all(include_appendix=True)"),
    md("## 3 · Metrics, confidence intervals, calibration, paired tests"),
    code("info = F.analyze(include_appendix=True)\nprint(info)"),
    code("import pandas as pd\n"
         "pd.set_option('display.width', 250, 'display.max_columns', 40)\n"
         "T = pd.read_csv(F.OUT / 'main_table_test_raw.csv')\n"
         "cols = ['model','n_seeds'] + [f'{k}_mean' for k in ['accuracy','balanced_accuracy','macro_f1','qwk','mcc','roc_auc_macro','mae_grade','ece15']]\n"
         "T[cols].round(4)"),
    code("print(open(F.OUT / 'mcnemar_test.json').read())\n"
         "pd.read_csv(F.OUT / 'paired_bootstrap.csv').round(4)"),
    md("## 4 · CPU latency (batch 1)"),
    code("L = F.cpu_latency(); L.round(2)"),
], "11_final_test_evaluation.ipynb")

# --------------------------------------------------------------------------- 12
write([
    md("# 12 · HOG+SVM test, report figures, deployment package\n\n"
       "Notebook 11 must have been run (`outputs/final/` filled).\n\n"
       "1. The HOG+SVM baseline is evaluated on the test set **once**\n"
       "2. Report figures (Figures 1–7): workflow, architecture, training curves, confusion matrices, ROC/PR, reliability, efficiency\n"
       "3. Deployment package (`deploy/`): original model + a `predict.py` trial"),
    code(SETUP_CELL), code(PIP_EVAL), code(DATA_CELL),
    md("## 1 · HOG+SVM test (once)"),
    code("!python -m src.baseline --final-test\n"
         "from src import final_eval as F\n"
         "F.baseline_summary().T"),
    md("## 2 · Figures"),
    code("from src import figures_final as FF\nprint(FF.run_all())"),
    code("from IPython.display import Image, display\n"
         "from src import config as C\n"
         "for f in sorted(C.FIG_DIR.glob('fig0[1-7]*.png')):\n"
         "    print(f.name); display(Image(str(f), width=800))"),
    md("## 3 · Deployment package and predict.py trial"),
    code("from src import export\nprint(export.export())"),
    code("from src.data import read_split\n"
         "from src.data_prep import get_dataset_root\n"
         "r = read_split('val').iloc[0]\n"
         "!python predict.py \"{get_dataset_root() / r.relpath}\"\n"
         "print('true grade:', r.label)"),
], "12_hog_svm_test_and_figures.ipynb")

# --------------------------------------------------------------------------- 13
write([
    md("# 13 · Explainability (XAI) and challenge tasks\n\n"
       "Turn on the GPU first (T4). Notebook 11 must have been run. About 25–40 min.\n\n"
       "- **XAI:** Grad-CAM + Integrated Gradients (two models), attention rollout for DeiT; 20 correct + 12 wrong samples; "
       "randomization test; deletion curve\n"
       "- **Challenge 1:** corruption robustness (4 corruptions × 5 severities; original, DeiT, control)\n"
       "- **Challenge 2:** selective prediction (risk-coverage; thresholds from validation only)"),
    code(SETUP_CELL), code(PIP_EVAL), code(DATA_CELL),
    md("## 1 · XAI"),
    code("from src import xai\nprint(xai.run())"),
    code("import pandas as pd\n"
         "pd.set_option('display.width', 220)\n"
         "print(pd.read_csv(xai.XAI / 'deletion_auc.csv').round(4))\n"
         "print(pd.read_csv(xai.XAI / 'randomization_test.csv').round(3))"),
    md("## 2 · Corruption robustness"),
    code("from src import challenges as H\nH.robustness().round(4)"),
    md("## 3 · Selective prediction"),
    code("df = H.selective(); H.captions()\n"
         "df[df.confidence == 'max. probability'][['model','probability','target_coverage(val)','test_coverage','macro_f1','qwk','mae_grade','AURC']].round(4)"),
    code("from IPython.display import Image, display\nfrom src import config as C\n"
         "for f in ['fig10_deletion_curve','fig11_randomization','fig12_corruption_robustness','fig13_selective_prediction','fig08_xai_correct_a','fig09_xai_errors_a']:\n"
         "    display(Image(str(C.FIG_DIR / f'{f}.png'), width=800))"),
], "13_xai_and_challenge_tasks.ipynb")

# --------------------------------------------------------------------------- 14
write([
    md("# 14 · Report figure set\n\n"
       "Redraws every report figure from the saved results (`outputs/figures/`). **No model is retrained and no new choice "
       "is made on the test set**; figures are drawn only from saved results and trained models. Turn on the GPU (T4). "
       "About 40–60 min (sections 2 and 3 take longest).\n\n"
       "1. Audit figures + data augmentation panel + Figures 1–7\n"
       "2. XAI figures (Figures 8–11)\n"
       "3. Challenge task figures (Figures 12–13)"),
    code(SETUP_CELL), code(PIP_EVAL), code(DATA_CELL),
    md("## 1 · Audit, augmentation and Figures 1–7"),
    code("from src import figures_report as R\nprint(R.run_all())"),
    md("## 2 · XAI (Figures 8–11)"),
    code("from src import xai\nprint(xai.run())"),
    md("## 3 · Challenge tasks (Figures 12–13)"),
    code("from src import challenges as H\nH.robustness().round(4)"),
    code("df = H.selective(); H.captions()\nprint(len(df))"),
    md("## 4 · Visual check"),
    code("from IPython.display import Image, display\nfrom src import config as C\n"
         "for p in sorted(C.FIG_DIR.glob('*.png')):\n"
         "    print(p.name); display(Image(str(p), width=700))"),
], "14_report_figures.ipynb")

# --------------------------------------------------------------------------- 15
write([
    md("# 15 · Extra CPU latency measurement and submission package\n\n"
       "**Runtime: CPU** (no GPU needed; Runtime → Change runtime type → CPU). About 10–15 min. "
       "Notebooks 11–12 must have been run (model weights in `outputs/runs/`).\n\n"
       "1. CPU latency for the ablation variants and the control model (batch 1). For comparability the full model, "
       "ConvNeXt-Tiny and DeiT-Small are re-measured in the same session.\n"
       "2. Deployment package: a float16 weight copy in `deploy/` (for GitHub's 100 MB limit) and an accuracy check against float32\n"
       "3. `predict.py` trial (CPU)\n"
       "4. Environment record (`pip freeze`, versions)\n"
       "5. Submission folder"),
    code(SETUP_CELL), code(PIP_EVAL), code(DATA_CELL),
    md("## 1 · CPU latency (ablations + control)"),
    code("import os, platform, subprocess\n"
         "print(platform.processor() or platform.machine(), '| CPU count:', os.cpu_count())\n"
         "print(subprocess.run(['bash','-c','lscpu | grep -E \"Model name|Thread|Core\"'], capture_output=True, text=True).stdout)\n"
         "from src import final_eval as F\n"
         "df = F.cpu_latency_extra()\n"
         "df[['model','params','latency_ms_median','latency_ms_p95','round_medians']].round(1)"),
    md("## 2 · Deployment package (float16 copy + accuracy check)"),
    code("from src import export\nprint(export.export())          # model.pt + meta.json (float32)\n"
         "print(export.export_fp16())      # model_fp16.pt and comparison on val"),
    md("## 3 · predict.py trial"),
    code("from src.data import read_split\n"
         "from src.data_prep import get_dataset_root\n"
         "r = read_split('val').iloc[3]\n"
         "!python predict.py \"{get_dataset_root() / r.relpath}\"\n"
         "print('true grade:', r.label)"),
    md("## 4 · Environment record"),
    code("import subprocess\n"
         "from src import config as C\n"
         "(C.OUTPUT_DIR / 'env').mkdir(parents=True, exist_ok=True)\n"
         "(C.OUTPUT_DIR / 'env' / 'pip_freeze_final.txt').write_text(subprocess.run(['pip','freeze'], capture_output=True, text=True).stdout)"),
    md("## 5 · Submission folder (last, once the report is final)\n\n"
       "Put the report files (`220709071_BahaTurk_Report.docx/.pdf`) in the `YZProje/report/` folder on Drive, then run this cell. "
       "Output: `220709071_BahaTurk_YZProje.zip`."),
    code("!python tools/make_submission.py --project {C.PROJECT_ROOT} --out /content\n"
         "from google.colab import files\n"
         "files.download('/content/220709071_BahaTurk_YZProje.zip')"),
], "15_latency_and_submission_package.ipynb", META_CPU)
