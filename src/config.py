"""Project-wide constants and paths (VS13 - knee osteoarthritis KL grade).

Default layout on Colab:
  - Code and outputs : /content/drive/MyDrive/YZProje   (persistent Drive)
  - Raw data         : /content/data                    (session disk, NOT copied to Drive)
Paths can be changed with the environment variables KNEE_DATA_ROOT and KNEE_OUTPUT_DIR.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("KNEE_DATA_ROOT", "/content/data"))
RAW_DIR = DATA_ROOT / "raw"            # downloaded archive
EXTRACT_DIR = DATA_ROOT / "extracted"  # only kneeKL224 is extracted

# The raw ARCHIVE (unextracted zip) is stored once on Drive and copied from there instead of being downloaded every session.
# Extracted images are never put on Drive (project brief: large data stays on the session disk).
ARCHIVE_CACHE = Path(os.environ.get("KNEE_ARCHIVE_CACHE", "/content/drive/MyDrive/YZProje_cache"))

OUTPUT_DIR = Path(os.environ.get("KNEE_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
SPLITS_DIR = OUTPUT_DIR / "splits"     # fixed file lists (identical in all experiments)
AUDIT_DIR = OUTPUT_DIR / "audit"       # data audit tables / json
FIG_DIR = OUTPUT_DIR / "figures"      # report figures (>= 200 dpi)
LOG_DIR = OUTPUT_DIR / "logs"

# --------------------------------------------------------------------------- dataset
DATASET_CODE = "VS13"
DATASET_NAME = "Knee Osteoarthritis Severity Grading Dataset"
DATASET_PAGE = "https://data.mendeley.com/datasets/56rmx5bjcr/1"
DATASET_DOI = "10.17632/56rmx5bjcr.1"
DATASET_LICENSE = "CC BY 4.0"
DATASET_SUBDIR = "kneeKL224"           # the project brief says only this folder is used
ARCHIVE_NAME = "KneeXrayData.zip"
# Public download link and the archive's recorded checksum (same as the README; used for a clean download)
DATASET_URL = "https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded"
ARCHIVE_SHA256 = "3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505"
ARCHIVE_BYTES = 7171571746

NUM_CLASSES = 5
CLASS_NAMES = ["KL0", "KL1", "KL2", "KL3", "KL4"]
CLASS_DESCRIPTIONS = ["Normal", "Doubtful", "Mild", "Moderate", "Severe"]
SPLITS = ["train", "val", "test"]
# Possible folder names in the archive -> standard name
SPLIT_ALIASES = {"train": "train", "training": "train",
                 "val": "val", "valid": "val", "validation": "val",
                 "test": "test", "testing": "test"}

# Counts given in the project brief and the literature; recomputed and compared during the audit.
EXPECTED_SPLIT_COUNTS = {"train": 5778, "val": 826, "test": 1656}
EXPECTED_TOTAL = 8260
# Class distribution reported in the literature (Chen et al., 2019) - for comparison only.
EXPECTED_CLASS_COUNTS = {
    "train": [2286, 1046, 1516, 757, 173],
    "val":   [328, 153, 212, 106, 27],
    "test":  [639, 296, 447, 223, 51],
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
JUNK_FILES = {"thumbs.db", ".ds_store", "desktop.ini"}

# --------------------------------------------------------------------------- experiment
SEED = 42                      # fixed seed for split / subset selection
SEEDS = [42, 123, 2026]        # repeated runs with several seeds
IMBALANCE_RATIO_THRESHOLD = 3.0

# pHash near-duplicate scan
PHASH_HASH_SIZE = 8            # 64 bit
PHASH_THRESHOLDS = [0, 2, 4, 6, 8, 10]
PHASH_PRIMARY_THRESHOLD = 4    # Hamming threshold reported as "near duplicate"


def ensure_dirs() -> None:
    for d in (RAW_DIR, EXTRACT_DIR, OUTPUT_DIR, SPLITS_DIR, AUDIT_DIR, FIG_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
