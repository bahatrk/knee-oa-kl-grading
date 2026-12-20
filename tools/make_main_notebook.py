"""Builds the single start-to-finish submission notebook: notebooks/220709071_BahaTurk_YZProje.ipynb
  python tools/make_main_notebook.py
The notebook is written clean (no outputs); before submission it is run start to finish on Colab and saved with its outputs."""
import json
from pathlib import Path

NAME = "220709071_BahaTurk_YZProje"
cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})


md("""# VS13 · KL grading of knee radiographs: single notebook
MBM6 453 Introduction to Artificial Intelligence · Baha Türk · 220709071

This notebook runs the project from start to finish: data download and audit, classical baseline, main tables and figures from the saved results, single-image prediction.
The long training stages are switched on with `RETRAIN = True` (off by default; the saved results are in `results.csv` and `outputs/`).
The test set is used only once, in the final evaluation; model and hyperparameter selection used validation macro F1 only.
For research only; not a clinical decision tool.""")

md("## 0. Settings and environment")
code("""RETRAIN = False   # True: all training, Optuna, ablation, hybrid and final test stages run from scratch (needs a GPU, takes hours)

import os, sys, subprocess
IN_COLAB = 'google.colab' in sys.modules or os.path.exists('/content')
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT = next((p for p in ('/content/drive/MyDrive/YZProje', '/content/drive/MyDrive/YZProje/YZProje')
                    if os.path.isfile(p + '/src/config.py')), None)
    assert PROJECT, "YZProje/src/config.py not found on Drive: put the submission folder at MyDrive/YZProje."
    os.environ.setdefault('KNEE_DATA_ROOT', '/content/data')
else:
    PROJECT = os.getcwd()
    assert os.path.isfile(PROJECT + '/src/config.py'), 'Open the notebook from the project folder.'
    os.environ.setdefault('KNEE_DATA_ROOT', PROJECT + '/data')
os.chdir(PROJECT); sys.path.insert(0, PROJECT)
os.environ['KNEE_OUTPUT_DIR'] = PROJECT + '/outputs'
print('Project folder:', PROJECT, '| RETRAIN =', RETRAIN)""")
code("""# Packages not preinstalled on Colab (torch and torchvision are Colab's own; all versions are pinned in requirements.txt)
!pip install -q imagehash==4.3.2 tabulate==0.9.0 timm==1.0.30 optuna==5.0.0 grad-cam==1.5.7 captum==0.9.0 scikit-image==0.25.2
import torch
print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')
if RETRAIN:
    assert torch.cuda.is_available(), 'RETRAIN needs a GPU (Colab: Runtime > Change runtime type > T4 GPU).'
from src.utils import env_info, save_json, set_seed
from src import config as C
set_seed(C.SEED)
save_json(env_info(), C.OUTPUT_DIR / 'env' / 'env_info.json')""")

md("## 1. Data: download, SHA256 check, official split\n`ensure_data()` downloads the archive from the link in the README, checks its SHA256 checksum and extracts only the `kneeKL224` folder. It does nothing if the images are already extracted.")
code("""from src import data_prep
root = data_prep.ensure_data()
print('Data ready:', root)
if not (C.SPLITS_DIR / 'split_info.json').exists():      # build the file lists from the official split if they are missing
    data_prep.main(['--skip-extract'])
import json
print(json.dumps(json.load(open(C.SPLITS_DIR / 'split_info.json')), indent=1)[:600])""")

md("## 2. Data audit and near-duplicate verification")
code("""from src import audit, dup_verify
from IPython.display import Markdown, Image, display
audit.main([])
display(Markdown(open(C.AUDIT_DIR / 'audit_summary.md', encoding='utf-8').read()))""")
code("""dup_verify.main([])
for f in sorted(C.FIG_DIR.glob('audit_*.png')):
    print(f.name); display(Image(filename=str(f), width=800))""")

md("## 3. Classical baseline: HOG + linear SVM (selection on the validation set only)")
code("""from src import baseline
import pandas as pd
if RETRAIN:
    baseline.main([])
    g = pd.read_csv(C.OUTPUT_DIR / 'models/baseline_hog_svm/grid_search_val.csv')
    display(g[['ppc','C','class_weight','n_features','val_macro_f1','val_balanced_accuracy','val_qwk']].sort_values('val_macro_f1', ascending=False).head(5).round(4))
else:   # saved result: the HOG+SVM row in results.csv with its one-time test metrics
    r0 = pd.read_csv(PROJECT + '/results.csv' if os.path.isfile(PROJECT + '/results.csv') else C.OUTPUT_DIR / 'results.csv')
    cols = [c for c in ['model_name','param_count','val_macro_f1','val_balanced_accuracy','val_qwk','test_macro_f1','test_qwk'] if c in r0.columns]
    display(r0[r0.model_name.str.contains('HOG')][cols].round(4))""")

md("""## 4. Training stages (only with `RETRAIN = True`)
Order: shared loss selection and training of the 10 networks, Optuna (best 3 networks), 3 seeds, original model (design log, Optuna, ablations, control), hybrid fusion, final test evaluation, XAI and challenge tasks.
The stages make the same calls as the notebooks in `notebooks/stages/`. Because of Colab's session limit, it is safer to run those notebooks one by one for the long stages.""")
code("""if RETRAIN:
    from src.train import balancing_comparison, get_chosen_loss, train_model
    from src.models import ZOO
    if not (C.OUTPUT_DIR / 'balancing_choice.json').exists():
        balancing_comparison('EfficientNetB0')
    LOSS = get_chosen_loss(); print('Shared loss:', LOSS)
    ORDER = ['EfficientNetB0', 'MobileNetV3L', 'SimpleCNN', 'MiniResNet', 'ResNet50', 'DenseNet121',
             'ConvNeXtTiny', 'DeiTSmall', 'Xception', 'InceptionV3']
    assert set(ORDER) == set(ZOO) - {'Original'}
    for k in ORDER:
        train_model(k, 42, loss=LOSS)
else:
    print('RETRAIN is off: stage skipped; results are read from results.csv and outputs/.')""")
code("""if RETRAIN:
    from src import optimize as O, seeds as SD
    CANDIDATES = O.top_candidates(3); print('Optuna candidates:', CANDIDATES)
    for key in CANDIDATES:
        O.run_search(key, n_trials=25, subset_fraction=0.4)
        O.retrain_best(key)
    SD.run_seeds(CANDIDATES, seeds=(123, 2026)); SD.summarize(CANDIDATES)""")
code("""if RETRAIN:
    from src import original as OR, ablation as A
    for v in OR.DESIGN_LOG:
        OR.train_variant(v, seed=42)
    warm = {k: v for k, v in OR.convnext_hparams().items() if k != 'label_smoothing'}
    warm.update(ordinal_sigma=0.75, ordinal_lambda=0.3)
    spec = OR.VARIANTS['Orig_full']
    O.run_search('Original', n_trials=25, subset_fraction=0.4, loss=spec['loss'], model_kwargs=spec['model'], warm_start=warm)
    O.retrain_best('Original', seed=42, name='Orig_full__opt', loss=spec['loss'], model_kwargs=spec['model'])
    A.run_ablations(seeds=(42, 123, 2026)); A.summarize(seeds=(42, 123, 2026))
    A.run_control(seeds=(42, 123, 2026)); A.control_summary(seeds=(42, 123, 2026))""")
code("""if RETRAIN:
    from src import hybrid as H, final_eval as F
    summ = H.run_all(seeds=(42, 123, 2026)); print(H.choose_final(summ))
    print(json.dumps(F.freeze(), indent=2))                          # freeze the selections before the test
    F.predict_all(include_appendix=True)                             # test set: ONCE
    F.analyze(include_appendix=True)
    F.cpu_latency(); F.cpu_latency_extra()
    !python -m src.baseline --final-test
    F.baseline_summary()""")
code("""if RETRAIN:
    from src import xai, challenges as CH, export, figures_report
    xai.run(); CH.robustness(); CH.selective(); CH.captions()
    print(figures_report.run_all())
    print(export.export()); print(export.export_fp16())""")
code("""if RETRAIN and not (C.OUTPUT_DIR / 'results_final.csv').exists():
    # completes results.csv: hybrid rows and CPU latency columns (no new training)
    !python tools/extend_results.py --results outputs/results.csv --hybrid-val outputs/hybrid/hybrid_val_runs.csv \\
        --test-runs outputs/final/test_runs_all.csv --cpu-a outputs/final/cpu_latency.csv \\
        --cpu-b outputs/final/cpu_latency_extra.csv --out outputs/results_final.csv""")

md("## 5. Results (from the saved outputs)\n`results.csv`: one row per model and seed, with validation and test metrics, parameter count, training time and latency.")
code("""res_path = next(p for p in (str(C.OUTPUT_DIR / 'results_final.csv'), PROJECT + '/results.csv', str(C.OUTPUT_DIR / 'results.csv')) if os.path.isfile(p))
res = pd.read_csv(res_path)
print(res_path, '| rows:', len(res), '| models:', res.model_name.nunique())
need = ['model_name','model_family','seed','input_size','param_count','epochs','batch_size','optimizer','learning_rate','train_time_s']
print('missing required columns:', [c for c in need if c not in res.columns])
display(res.head(3))""")
code("""from pathlib import Path
pd.set_option('display.width', 250, 'display.max_columns', 40)
FINAL = C.OUTPUT_DIR / 'final'
def show(path, n=None, cols=None):
    p = Path(path)
    if not p.exists():
        print('not found:', p); return
    d = pd.read_csv(p)
    display((d[cols] if cols else d).round(4) if n is None else (d[cols] if cols else d).head(n).round(4))
print('Main comparison (test set, seed mean)'); show(FINAL / 'main_table_test_raw.csv')""")
code("""print('95% confidence intervals of the test metrics (bootstrap, 1000)'); show(FINAL / 'bootstrap_ci.csv')
print('Calibration (ECE 15 bins, Brier, temperature scaling)'); show(FINAL / 'calibration.csv')
print('Paired bootstrap differences'); show(FINAL / 'paired_bootstrap.csv')""")
code("""print('Ablation (3 seeds)'); show(C.OUTPUT_DIR / 'ablation_summary.csv')
print('Per-class test metrics'); show(FINAL / 'per_class_test.csv', n=20)
print('CPU latency'); show(FINAL / 'cpu_latency_extra.csv')""")

md("## 6. Figures (`outputs/figures`)")
code("""figs = sorted(C.FIG_DIR.glob('*.png'))
print(len(figs), 'figures')
for p in figs:
    print(p.name); display(Image(filename=str(p), width=700))""")

md("## 7. Single-image prediction (CPU, no training data needed)\n`predict.py` uses only `deploy/model_fp16.pt` and `deploy/meta.json`.")
code("""from src.data import read_split
r = read_split('test').iloc[0]
img = data_prep.get_dataset_root() / r.relpath
print('image:', img.name, '| true grade:', r.label)
!python predict.py "{img}" """)
code("""# For your own image:  !python predict.py /path/to/image.png        (optional: --temperature)""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / f"{NAME}.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written:", out, len(cells), "cells")
