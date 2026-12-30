import pytest

from src import summarization
from src.summarization import generate_summary

FILLER = "\nPaper and boxes delivered to the library. Please pay within thirty days of this date. Thank you."


def test_invoice_summary_uses_vendor_and_total():
    text = "Northwind Paper Supplies INVOICE\nInvoice No. NP-20417\nDate 05/12/2026\nTotal Due $457.38" + FILLER
    assert generate_summary(text, "invoice") == (
        "Structured Summary: Invoice #NP-20417 from Northwind Paper Supplies dated 05/12/2026 for a total of $457.38.")


def test_invoice_summary_leaves_out_missing_details():
    assert generate_summary("Total Due $10.00" + FILLER, "invoice") == (
        "Structured Summary: Invoice for a total of $10.00.")


def test_demo_mode_shows_opening_lines_without_a_model(monkeypatch):
    monkeypatch.setattr(summarization, "DEMO_MODE", True)
    monkeypatch.setattr(summarization, "_get_summarizer", lambda: pytest.fail("model was loaded"))
    text = "Dear Sir. The first point is this. The second is that. The third one is hidden. " + "More words follow. " * 20
    assert generate_summary(text, "letter") == "Opening lines: Dear Sir. The first point is this. The second is that."


def test_resume_summary_names_the_candidate():
    text = "Asha Verma\nasha@example.com\nEXPERIENCE\nSoftware Engineer at Brightline Labs\nEDUCATION\nExample University\nSKILLS\nPython and SQL"
    assert generate_summary(text, "resume") == (
        "Structured Summary: Professional resume of Asha Verma (Contact: asha@example.com).")
