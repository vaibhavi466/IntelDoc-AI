import pytest

from src import summarization
from src.summarization import generate_summary

FILLER = "\nPaper and boxes delivered to the library. Please pay within thirty days of this date. Thank you."


def test_invoice_summary_uses_vendor_and_total():
    text = "Northwind Paper Supplies INVOICE\nInvoice No. NP-20417\nDate 05/12/2026\nTotal Due $457.38" + FILLER
    assert generate_summary(text, "invoice") == (
        "Invoice #NP-20417 from Northwind Paper Supplies dated 05/12/2026 for a total of $457.38.")


def test_invoice_summary_leaves_out_missing_details():
    assert generate_summary("Total Due $10.00" + FILLER, "invoice") == (
        "Invoice for a total of $10.00.")


LETTER = """Sector 17
Vashi

6 July 2010

Dear Sir / Madam,

I am writing to complain about a meal we had in your
restaurant yesterday.

We had booked a table for six but there were no free tables. The
fish tasted awful and the waiter was rude.

I would like you to improve the food and service in your restaurant.

Yours faithfully
Ravi Menon"""


def test_demo_summary_uses_whole_sentences_without_a_model(monkeypatch):
    monkeypatch.setattr(summarization, "DEMO_MODE", True)
    monkeypatch.setattr(summarization, "_get_summarizer", lambda: pytest.fail("model was loaded"))
    summary = generate_summary(LETTER, "letter")
    assert summary.startswith("I am writing to complain about a meal we had in your restaurant yesterday.")
    assert "Vashi" not in summary and "Dear" not in summary


def test_unreadable_text_is_not_summarised(monkeypatch):
    monkeypatch.setattr(summarization, "DEMO_MODE", True)
    assert "unclear" in generate_summary("fl tnd rcarhes fhe Pune ed teste " * 5, "news_article")


def test_resume_summary_names_the_candidate():
    text = "Asha Verma\nasha@example.com\nEXPERIENCE\nSoftware Engineer at Brightline Labs\nEDUCATION\nExample University\nSKILLS\nPython and SQL"
    assert generate_summary(text, "resume") == (
        "Resume of Asha Verma (Contact: asha@example.com).")
