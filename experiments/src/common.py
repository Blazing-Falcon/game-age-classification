"""Paths and constants shared by all steps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
DATASET_V2 = ROOT / "dataset_v2"
DATASET_V3 = ROOT / "dataset_v3"
SPLITS = ROOT / "splits"
FEATURES = ROOT / "features"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 20261017
CLASSES = ["anak", "remaja", "dewasa"]
ORDER = {c: i for i, c in enumerate(CLASSES)}

# Annotation columns that define the target. They never enter the feature matrix.
ASPECTS = ["violence", "blood", "gore", "weapons", "sexual", "tobacco", "alcohol",
           "drugs", "horror", "gambling", "discrimination", "human_realism", "not_gameplay"]
