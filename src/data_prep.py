"""Stages 0-2: data download, integrity checksum (SHA256), extraction of the kneeKL224 folder
and creation of the official train/val/test file lists.

No manual steps are needed. Example usage (Colab):
    python -m src.data_prep --url "<direct download link from the Excel file>"
    python -m src.data_prep --zip /content/drive/MyDrive/KneeXrayData.zip

Notes
- The official split is used AS IS (VS13 usage note). No re-splitting is done here.
- Non-image / junk files (Thumbs.db etc.) are left out of the lists and their number is reported.
- The file lists are saved once; every later experiment reads the same lists.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config as C
from .utils import get_logger, load_json, save_json

log = get_logger("data_prep", C.LOG_DIR)

# OAI patient IDs are 7-digit numbers (e.g. 9001695). The digit sequence at the start of the file name
# is taken as the patient ID and the L/R letter right after it as the knee side.
# If the pattern does not match, the ID is left empty and this is reported in the audit.
PATIENT_RE = re.compile(r"^(?P<pid>\d{5,})[_\-]?(?P<side>[LRlr])?")


# --------------------------------------------------------------------------- download
def sha256sum(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    """Downloads following redirects (curl -L) and resumes after an interruption."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl"):
        cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5",
               "-C", "-", "-o", str(dest), url]
        log.info("Downloading: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
    else:  # requests if curl is missing
        import requests
        with requests.get(url, stream=True, allow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for block in r.iter_content(1 << 22):
                    f.write(block)
    return dest


# --------------------------------------------------------------------------- extraction
def _is_target_member(name: str) -> bool:
    low = name.replace("\\", "/").lower()
    return f"{C.DATASET_SUBDIR.lower()}/" in low and "__macosx" not in low


def extract_target(zip_path: Path, out_dir: Path, depth: int = 0) -> int:
    """Extracts only the files under kneeKL224 from the archive. If kneeKL224 is not found directly,
    descends into nested ZIPs (at most 3 levels). Returns the number of extracted files."""
    if depth > 3:
        return 0
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        targets = [m for m in names if _is_target_member(m) and not m.endswith("/")]
        if targets:
            log.info("%s: found %d target files, extracting...", zip_path.name, len(targets))
            for m in targets:
                zf.extract(m, out_dir)
            return len(targets)
        inner = [m for m in names if m.lower().endswith(".zip") and "__macosx" not in m.lower()]
        # prefer an inner ZIP named after kneeKL224
        inner.sort(key=lambda m: (C.DATASET_SUBDIR.lower() not in m.lower(), "kl" not in m.lower()))
        for m in inner:
            log.info("Descending into inner archive: %s", m)
            tmp_dir = C.RAW_DIR / f"_nested_{depth}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            inner_path = Path(zf.extract(m, tmp_dir))
            # If the inner ZIP is called kneeKL224.zip, the content may be at its root; then extract everything.
            if Path(m).stem.lower() == C.DATASET_SUBDIR.lower():
                with zipfile.ZipFile(inner_path) as izf:
                    has_prefix = any(_is_target_member(x) for x in izf.namelist())
                    dest = out_dir if has_prefix else out_dir / C.DATASET_SUBDIR
                    izf.extractall(dest)
                    n = sum(1 for x in izf.namelist() if not x.endswith("/"))
            else:
                n = extract_target(inner_path, out_dir, depth + 1)
            inner_path.unlink(missing_ok=True)
            if n:
                break
    return n


def locate_dataset_root(base: Path) -> Path:
    """Finds the kneeKL224 folder with train/val/test subfolders under base."""
    candidates = [p for p in base.rglob("*") if p.is_dir() and p.name.lower() == C.DATASET_SUBDIR.lower()]
    for c in candidates:
        subs = {d.name.lower() for d in c.iterdir() if d.is_dir()}
        if {"train", "test"} <= {C.SPLIT_ALIASES.get(s, s) for s in subs}:
            return c
    raise FileNotFoundError(f"No '{C.DATASET_SUBDIR}' folder with train/val/test found under {base}. "
                            f"Candidates found: {candidates}")


# --------------------------------------------------------------------------- file list
def parse_patient(filename: str) -> tuple[str | None, str | None]:
    m = PATIENT_RE.match(Path(filename).stem)
    if not m:
        return None, None
    side = m.group("side")
    return m.group("pid"), side.upper() if side else None


def build_file_list(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the list from the official folder structure (split/class/file).
    Returns: (image list, list of skipped files)."""
    rows, skipped = [], []
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = C.SPLIT_ALIASES.get(split_dir.name.lower())
        if split is None:
            log.warning("Skipped unrecognized folder: %s", split_dir)
            continue
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            if not cls_dir.name.isdigit() or int(cls_dir.name) >= C.NUM_CLASSES:
                log.warning("Skipped unrecognized class folder: %s", cls_dir)
                continue
            label = int(cls_dir.name)
            for f in sorted(cls_dir.iterdir()):
                if f.is_dir():
                    continue
                rel = f.relative_to(root).as_posix()
                if f.name.lower() in C.JUNK_FILES or f.suffix.lower() not in C.IMAGE_EXTS:
                    skipped.append({"split": split, "relpath": rel, "reason": "not an image / junk file"})
                    continue
                if f.stat().st_size == 0:
                    skipped.append({"split": split, "relpath": rel, "reason": "empty file (0 bytes)"})
                    continue
                pid, side = parse_patient(f.name)
                rows.append({"split": split, "label": label, "class_name": C.CLASS_NAMES[label],
                             "relpath": rel, "filename": f.name, "patient_id": pid, "side": side,
                             "bytes": f.stat().st_size})
    df = pd.DataFrame(rows)
    df["split"] = pd.Categorical(df["split"], C.SPLITS, ordered=True)
    df = df.sort_values(["split", "label", "filename"]).reset_index(drop=True)
    return df, pd.DataFrame(skipped, columns=["split", "relpath", "reason"])


def save_split_lists(df: pd.DataFrame, root: Path) -> None:
    C.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.SPLITS_DIR / "all_files.csv", index=False)
    for s in C.SPLITS:
        df[df.split == s][["relpath", "label", "class_name", "patient_id", "side"]].to_csv(
            C.SPLITS_DIR / f"{s}.csv", index=False)
    save_json({"dataset_root": str(root), "created": datetime.now().isoformat(timespec="seconds"),
               "note": "The official kneeKL224 split was used as is; these lists are fixed for all experiments."},
              C.SPLITS_DIR / "split_info.json")
    log.info("File lists saved: %s", C.SPLITS_DIR)


def get_dataset_root() -> Path:
    """Later stages reach the data root from here."""
    info = C.SPLITS_DIR / "split_info.json"
    if info.exists():
        p = Path(load_json(info)["dataset_root"])
        if p.exists():
            return p
    return locate_dataset_root(C.EXTRACT_DIR)


def ensure_data(url: str | None = None) -> Path:
    """The notebooks' single data call. In order: (1) if the images are already extracted on the session disk, do nothing;
    (2) if there is an archive copy on Drive, copy it to the session disk and extract it; (3) otherwise download it, save the
    archive to Drive once and extract it. The file lists (outputs/splits) are not regenerated: the split was made once."""
    info_p = C.AUDIT_DIR / "download_info.json"
    info = load_json(info_p) if info_p.exists() else {}
    if C.EXTRACT_DIR.exists() and any(C.EXTRACT_DIR.rglob(C.DATASET_SUBDIR)):
        return get_dataset_root()
    C.ensure_dirs()
    cached = C.ARCHIVE_CACHE / C.ARCHIVE_NAME
    local = C.RAW_DIR / C.ARCHIVE_NAME
    if cached.exists():
        log.info("Copying the archive from the Drive cache (%.1f GB)...", cached.stat().st_size / 1e9)
        shutil.copyfile(cached, local)
        if local.stat().st_size != (info.get("archive_bytes") or C.ARCHIVE_BYTES):
            raise RuntimeError("The cached archive size does not match the record; delete the file and download again.")
    else:
        url = url or info.get("download_url") or C.DATASET_URL
        download(url, local)
        digest = sha256sum(local)
        expected = info.get("sha256") or C.ARCHIVE_SHA256
        if digest != expected:
            raise ValueError(f"SHA256 mismatch! expected={expected} found={digest}")
        try:
            C.ARCHIVE_CACHE.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, cached)
            log.info("Archive saved for later sessions: %s", cached)
        except OSError as e:
            log.warning("Could not save the archive to Drive (%s); it will be downloaded again next session.", e)
    if extract_target(local, C.EXTRACT_DIR) == 0:
        raise RuntimeError("kneeKL224 not found in the archive.")
    local.unlink(missing_ok=True)   # free space on the session disk
    return get_dataset_root()


# --------------------------------------------------------------------------- main flow
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="VS13 data download and preparation")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--url", help="Direct download link of KneeXrayData.zip")
    src.add_argument("--zip", type=Path, help="Path of an already downloaded archive (e.g. on Drive)")
    ap.add_argument("--expected-sha256", default=None, help="Expected SHA256 checksum, if known")
    ap.add_argument("--skip-extract", action="store_true", help="Only build the lists if the data are already extracted")
    args = ap.parse_args(argv)
    C.ensure_dirs()

    info: dict = {"dataset": C.DATASET_NAME, "page": C.DATASET_PAGE, "doi": C.DATASET_DOI,
                  "license": C.DATASET_LICENSE}
    if not args.skip_extract:
        if args.url:
            zip_path = C.RAW_DIR / C.ARCHIVE_NAME
            download(args.url, zip_path)
            info["download_url"] = args.url
        elif args.zip:
            zip_path = args.zip
        else:
            ap.error("--url or --zip must be given (or --skip-extract)")
        log.info("Computing SHA256 (may take a few minutes)...")
        digest = sha256sum(zip_path)
        info.update({"archive": zip_path.name, "archive_bytes": zip_path.stat().st_size,
                     "sha256": digest, "downloaded_at": datetime.now().isoformat(timespec="seconds")})
        if args.expected_sha256 and digest.lower() != args.expected_sha256.lower():
            raise ValueError(f"SHA256 mismatch! expected={args.expected_sha256} found={digest}")
        log.info("SHA256 = %s", digest)
        try:   # later sessions copy from here instead of the internet
            C.ARCHIVE_CACHE.mkdir(parents=True, exist_ok=True)
            if not (C.ARCHIVE_CACHE / C.ARCHIVE_NAME).exists():
                shutil.copyfile(zip_path, C.ARCHIVE_CACHE / C.ARCHIVE_NAME)
        except OSError as e:
            log.warning("Could not save the archive to the cache: %s", e)
        n = extract_target(zip_path, C.EXTRACT_DIR)
        if n == 0:
            raise RuntimeError("kneeKL224 not found in the archive. Check the archive contents.")
        info["extracted_files"] = n

    root = locate_dataset_root(C.EXTRACT_DIR)
    df, skipped = build_file_list(root)
    save_split_lists(df, root)
    C.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    skipped.to_csv(C.AUDIT_DIR / "skipped_files.csv", index=False)

    info.update({"dataset_root": str(root), "n_images": len(df), "n_skipped": len(skipped),
                 "split_counts": df.split.value_counts().reindex(C.SPLITS).astype(int).to_dict()})
    prev = C.AUDIT_DIR / "download_info.json"
    if args.skip_extract and prev.exists():
        info = {**load_json(prev), **info}
    save_json(info, prev)
    log.info("Images: %d | skipped: %d | splits: %s",
             len(df), len(skipped), info["split_counts"])


if __name__ == "__main__":
    main()
