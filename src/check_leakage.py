"""
check_leakage.py - Find documents that appear more than once in the dataset,
especially the same text in two different splits.

Usage: python -m src.check_leakage
"""
import re

import pandas as pd

from src.config import DATA_CSV

SPLITS = ["train", "val", "test"]


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """One row per repeated text: the splits, labels and files it appears in."""
    df = df.assign(key=df["text"].map(normalise))
    df = df[df["key"] != ""]
    groups = df.groupby("key").agg(
        copies=("filename", "size"),
        splits=("split", lambda s: sorted(set(s))),
        labels=("category", lambda s: sorted(set(s))),
        files=("filename", list),
    )
    return groups[groups["copies"] > 1].reset_index(drop=True)


def main():
    df = pd.read_csv(DATA_CSV).dropna(subset=["text"])
    print(f"{len(df)} documents")
    print(pd.crosstab(df["category"], df["split"]).reindex(columns=SPLITS), "\n")

    groups = duplicate_groups(df)
    crossed = groups[groups["splits"].map(len) > 1]
    conflicting = groups[groups["labels"].map(len) > 1]
    print(f"Repeated texts:            {len(groups)}")
    print(f"  in more than one split:  {len(crossed)}")
    print(f"  with different labels:   {len(conflicting)}")
    for _, row in crossed.iterrows():
        print(f"  {row['splits']} {row['files']}")


if __name__ == "__main__":
    main()
