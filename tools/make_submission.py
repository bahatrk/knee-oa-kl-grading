"""Builds the submission folder: 220709071_BahaTurk_YZProje (and its zip).
  python tools/make_submission.py --project <YZProje folder> --out /content
Raw data and large/reproducible files are left out; the float32 model.pt is left out (the fp16 copy goes in)."""
import argparse, json, shutil, zipfile
from pathlib import Path

NAME = "220709071_BahaTurk_YZProje"
REPORT = "220709071_BahaTurk_Report"


def main(project: Path, out: Path):
    dst = out / NAME
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    ig = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")
    for d in ("src", "notebooks", "tools", "docs"):
        if (project / d).exists():
            shutil.copytree(project / d, dst / d, ignore=ig)
    mn = project / "notebooks" / f"{NAME}.ipynb"
    if mn.exists():
        shutil.copy(mn, dst / mn.name)
        shutil.rmtree(dst / "notebooks", ignore_errors=True)
        shutil.copytree(project / "notebooks" / "stages", dst / "notebooks" / "stages", ignore=shutil.ignore_patterns(
            "__pycache__", ".ipynb_checkpoints"))
    for f in ("predict.py", "requirements.txt", "README.md"):
        shutil.copy(project / f, dst / f)
    # deploy: fp16 + meta only
    dep = project / "deploy"
    (dst / "deploy").mkdir()
    for f in ("model_fp16.pt", "meta.json"):
        shutil.copy(dep / f, dst / "deploy" / f)
    o = project / "outputs"
    # results.csv (root) + result files
    shutil.copy(o / "results.csv", dst / "results.csv")
    for sub in ("final", "audit", "splits", "env", "figures"):
        if (o / sub).exists():
            shutil.copytree(o / sub, dst / "outputs" / sub, ignore=shutil.ignore_patterns("*.npy", "*.npz", "__pycache__"))
    for f in ("best_existing_model.json", "balancing_choice.json", "hybrid_choice.json", "ablation_mcnemar.json",
              "ablation_summary.csv", "control_summary.json", "original_design_log.csv", "mcnemar_all.csv", "seed_summary.csv"):
        if (o / f).exists():
            (dst / "outputs").mkdir(exist_ok=True); shutil.copy(o / f, dst / "outputs" / f)
    if (o / "xai").exists():
        shutil.copytree(o / "xai", dst / "outputs" / "xai", ignore=shutil.ignore_patterns("*.npy"), dirs_exist_ok=True)
    # README: SHA256
    sha = "?"
    info = o / "audit" / "download_info.json"
    if info.exists():
        sha = json.loads(info.read_text(encoding="utf-8")).get("sha256", "?")
    r = dst / "README.md"; r.write_text(r.read_text(encoding="utf-8").replace("{{SHA256}}", sha), encoding="utf-8")
    # report, if present
    for rep in (project / "report").glob(f"{REPORT}.*") if (project / "report").exists() else []:
        shutil.copy(rep, dst / rep.name)
    # are the required files there? (missing ones are printed as a warning)
    need = ["README.md", "requirements.txt", "predict.py", "results.csv", "deploy/model_fp16.pt", "deploy/meta.json",
            f"{NAME}.ipynb", "src/config.py"]
    missing = [f for f in need if not (dst / f).exists()]
    if not list(dst.glob("*.docx")) or not list(dst.glob("*.pdf")):
        missing.append(f"report .docx/.pdf (put {REPORT}.docx/.pdf in the report/ folder on Drive)")
    if missing:
        print("WARNING - missing:", missing)
    z = out / f"{NAME}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dst.rglob("*")):
            if p.is_file():
                zf.write(p, Path(NAME) / p.relative_to(dst))
    big = [(p.relative_to(dst), p.stat().st_size / 2**20) for p in dst.rglob("*") if p.is_file() and p.stat().st_size > 50 * 2**20]
    print("ready:", z, f"{z.stat().st_size / 2**20:.1f} MB", "| files over 50 MB:", big, "| SHA256:", sha)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--project", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); main(a.project, a.out)
