from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

VALID_LABELS = {"positive", "negative"}

_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")


def strip_html(text) -> str:
    return _WHITESPACE.sub(" ", _HTML_TAG.sub(" ", text)).strip()


def load_raw(csv_path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download 'IMDB Dataset of 50K Movie Reviews' from Kaggle and place 'IMDB Dataset.csv' there (see data/raw/README.md)."
        )

    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1")

    if not {"review", "sentiment"} <= set(df.columns):
        raise ValueError(f"Unexpected columns {list(df.columns)}; expected 'review' and 'sentiment'.")
    return df[["review", "sentiment"]]


def clean(df) -> pd.DataFrame:
    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["text"] = df["review"].astype(str).map(strip_html)
    df["label"] = df["sentiment"].astype(str).str.strip().str.lower()
    df = df[df["text"] != ""]

    unknown = set(df["label"]) - VALID_LABELS
    if unknown:
        raise ValueError(f"Unknown labels in data: {sorted(unknown)}")

    labels_per_text = df.groupby("text")["label"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    df = df[~df["text"].isin(conflicting)]

    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["is_positive"] = (df["label"] == "positive").astype(int)
    return df[["text", "label", "is_positive"]]


def load_dataset(csv_path) -> pd.DataFrame:
    return clean(load_raw(csv_path))