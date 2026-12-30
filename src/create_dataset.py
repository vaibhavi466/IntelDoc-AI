"""
create_dataset.py - OCR every image in data/raw into one CSV.

Expects data/raw/<train|val|test>/<class>/<image>. Images that
already have text in the CSV are skipped and progress is saved as it goes, so it
is safe to stop and rerun. Images that failed or came out blank are tried again.

Usage:
    python -m src.create_dataset                  # everything
    python -m src.create_dataset --per-class 500  # at most 500 images per class and split
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytesseract
from tqdm import tqdm

from src.check_leakage import normalise
from src.config import DATA_CSV, DATA_RAW_DIR
from src.ocr_engine import extract_text

SPLITS = ["train", "val", "test"]
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
COLUMNS = ["filename", "category", "split", "text"]
SAVE_EVERY = 200
ATTEMPTS = 3


def find_images(raw_dir, per_class=None) -> list:
    """List (split, category, filename) for the images on disk, in a fixed order."""
    found = []
    for split in SPLITS:
        split_dir = os.path.join(raw_dir, split)
        if not os.path.isdir(split_dir):
            print(f"Warning: {split_dir} not found, skipping")
            continue
        for category in sorted(os.listdir(split_dir)):
            folder = os.path.join(split_dir, category)
            if not os.path.isdir(folder):
                continue
            images = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))
            found += [(split, category, name) for name in images[:per_class]]
    return found


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one copy of each text. Test copies win over val, and val over train."""
    order = df["split"].map({"test": 0, "val": 1, "train": 2})
    keys = df["text"].map(normalise)
    keep = df.assign(order=order, key=keys).sort_values("order", kind="stable")
    keep = keep[(keep["key"] == "") | ~keep.duplicated("key")]
    return df.loc[sorted(keep.index)].reset_index(drop=True)


def save(rows, path):
    """Write to a temporary file first, so stopping midway cannot damage the CSV."""
    tmp = f"{path}.tmp"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, path)


def create_dataset(raw_dir, output, per_class=None, workers=None):
    os.makedirs(os.path.dirname(output), exist_ok=True)
    partial = f"{output}.partial"
    rows, done = [], set()
    source = partial if os.path.exists(partial) else output
    if os.path.exists(source):
        saved = pd.read_csv(source, keep_default_na=False)[COLUMNS]
        rows = saved[saved["text"] != ""].to_dict("records")
        done = {(r["split"], r["category"], r["filename"]) for r in rows}

    todo = [item for item in find_images(raw_dir, per_class) if item not in done]
    print(f"{len(done)} images already done, {len(todo)} to go")

    def read(item):
        split, category, name = item
        for attempt in range(1, ATTEMPTS + 1):
            try:
                text = extract_text(os.path.join(raw_dir, split, category, name)).strip()
                return {"filename": name, "category": category, "split": split, "text": text}
            except Exception as e:
                # Windows sometimes fails to start Tesseract when many run at once
                if attempt == ATTEMPTS:
                    tqdm.write(f"Could not read {split}/{category}/{name}: {e}")
        return None

    failed = 0
    # Tesseract runs as its own process, so threads are enough here
    with ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(tqdm(pool.map(read, todo), total=len(todo)), start=1):
            if row is None:
                failed += 1
            else:
                rows.append(row)
            if i % SAVE_EVERY == 0:
                save(rows, partial)
    save(rows, partial)

    df = pd.DataFrame(rows, columns=COLUMNS)
    with_text = df[df["text"] != ""].reset_index(drop=True)
    final = drop_duplicates(with_text)
    save(final, output)
    print(f"{len(df)} images | {len(df) - len(with_text)} without text | {failed} failed | "
          f"{len(with_text) - len(final)} duplicates removed | {len(final)} saved to {output}")
    print(pd.crosstab(final["category"], final["split"]))
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--per-class", type=int, help="limit images per class and split")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        raise SystemExit("Tesseract not found. Install it or set TESSERACT_CMD (see Readme).")
    # One Tesseract thread per image is faster when many images run at once
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    create_dataset(str(DATA_RAW_DIR), str(DATA_CSV), args.per_class, args.workers)
