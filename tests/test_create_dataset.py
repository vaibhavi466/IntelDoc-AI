import pandas as pd
from PIL import Image

from src import create_dataset as cd


def make_images(root, split, names):
    folder = root / split / "form"
    folder.mkdir(parents=True)
    for name in names:
        Image.new("L", (10, 10)).save(folder / name)


def test_dataset_is_clean_and_can_resume(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out" / "data.csv"
    make_images(raw, "train", ["a.png", "b.png", "blank.png"])
    make_images(raw, "test", ["a.png"])
    seen = []

    def fake_ocr(path):
        seen.append(path)
        return "" if "blank" in path else f"text of {path[-5]}"

    monkeypatch.setattr(cd, "extract_text", fake_ocr)
    df = cd.create_dataset(str(raw), str(out), workers=2)
    # "a" is in train and test: only the test copy stays
    assert sorted(zip(df["split"], df["filename"])) == [("test", "a.png"), ("train", "b.png")]
    assert len(pd.read_csv(out)) == 2
    assert len(seen) == 4

    # A second run only looks at the blank image again and gives the same result
    again = cd.create_dataset(str(raw), str(out), workers=2)
    assert len(seen) == 5 and "blank" in seen[-1]
    assert again.equals(df)


def test_failed_image_is_retried(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out" / "data.csv"
    make_images(raw, "train", ["flaky.png", "broken.png"])
    calls = []

    def fake_ocr(path):
        calls.append(path)
        if "broken" in path or sum("flaky" in c for c in calls) < 2:
            raise OSError("The handle is invalid")
        return "some text"

    monkeypatch.setattr(cd, "extract_text", fake_ocr)
    df = cd.create_dataset(str(raw), str(out), workers=1)
    assert df["filename"].tolist() == ["flaky.png"]
    # The broken image is not recorded, so the next run tries it again
    before = len(calls)
    cd.create_dataset(str(raw), str(out), workers=1)
    assert len(calls) == before + cd.ATTEMPTS


def test_per_class_limit(tmp_path):
    make_images(tmp_path, "train", ["a.png", "b.png", "c.png"])
    assert [name for _, _, name in cd.find_images(str(tmp_path), 2)] == ["a.png", "b.png"]
