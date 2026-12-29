"""Paths and settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
MODELS, RESULTS, FIGURES = ROOT / "models", ROOT / "results", ROOT / "figures"
SEED = 42
