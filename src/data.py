"""Paths of the project and loading of the evaluation data built by create_datasets.py."""

import json
import os
from pathlib import Path

import pandas as pd

# On Colab, MT_ROOT points to a Google Drive folder so that outputs survive a disconnection.
ROOT = Path(os.environ.get("MT_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"

LANG = "ru"
LANG_NAME = "Russian"
NLLB_CODE = "rus_Cyrl"
TEXT_TYPES = ["specialised", "literary"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(split: str, lang: str = LANG) -> pd.DataFrame:
    """One row per segment: id, split, text_type, lang, source, reference, doc_id, origin."""
    path = DATA_DIR / lang / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run src/create_datasets.py first")
    return pd.DataFrame(read_jsonl(path))


def n_words(text: str) -> int:
    return len(str(text).split())
