import io

import fitz
import pandas as pd
from PIL import Image

from src.check_leakage import duplicate_groups
from src.compare_models import pick_threshold
from src.config import MAX_PDF_PAGES
from src.inference import enlarge_small_page
from src.utils import clean_ocr_text, load_pages


def make_pdf(n):
    doc = fitz.open()
    for i in range(n):
        doc.new_page().insert_text((72, 72), f"page {i + 1}")
    return doc.tobytes()


def test_all_pdf_pages_are_loaded():
    pages, total = load_pages(make_pdf(3), "pdf")
    assert (len(pages), total) == (3, 3)


def test_long_pdf_is_capped():
    pages, total = load_pages(make_pdf(MAX_PDF_PAGES + 2), "pdf")
    assert (len(pages), total) == (MAX_PDF_PAGES, MAX_PDF_PAGES + 2)


def test_image_is_loaded():
    buf = io.BytesIO()
    Image.new("RGBA", (20, 10)).save(buf, "PNG")
    pages, total = load_pages(buf.getvalue(), "png")
    assert (pages[0].size, total) == ((20, 10), 1)


def test_cleaning_keeps_currency_and_email_characters():
    assert clean_ocr_text("₹500 |~ a_b@x.com\n+91") == "₹500 a_b@x.com +91"


def test_duplicates_across_splits_are_found():
    df = pd.DataFrame({
        "filename": ["a", "b", "c"], "split": ["train", "test", "test"],
        "category": ["form", "form", "email"], "text": ["Hello, World", "hello world", "other"],
    })
    groups = duplicate_groups(df)
    assert len(groups) == 1
    assert groups.loc[0, "splits"] == ["test", "train"]


def test_threshold_stays_zero_when_rules_do_not_help():
    texts = ["Dear sir, hello", "Dear sir, bye"]
    assert pick_threshold(texts, ["letter", "letter"], [("letter", 0.9), ("letter", 0.8)]) == 0.0


def test_only_small_pictures_are_enlarged():
    assert enlarge_small_page(Image.new("RGB", (422, 674))).size == (1266, 2022)
    assert enlarge_small_page(Image.new("RGB", (754, 1000))).size == (754, 1000)
