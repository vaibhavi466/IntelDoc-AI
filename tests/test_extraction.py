import pytest

from src.extraction import extract_information, find_invoice_number, find_phones, find_total


@pytest.mark.parametrize("text, expected", [
    ("INVOICE No. 4521", "4521"),
    ("Invoice #113856", "113856"),
    ("INVOICE\n# INV-000001", "INV-000001"),
    ("Invoice#\nPW-O3Hy8PK", "PW-O3Hy8PK"),
    ("Invoice\nBill To: Acme", None),
    ("kids involved 12345678", None),
])
def test_invoice_number(text, expected):
    assert find_invoice_number(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Subtotal €100.00 Total €120.00", "€120.00"),
    ("Grand Total ₹ 2,499.00", "₹2,499.00"),
    ("Total Rs. 500.00", "₹500.00"),
    ("Total: 75.50", "75.50"),
    ("no amounts here", None),
])
def test_total_keeps_currency(text, expected):
    assert find_total(text) == expected


@pytest.mark.parametrize("text", ["+91 98765 43210", "9876543210", "(415) 555-0132", "+1 415-555-0132"])
def test_phone_formats(text):
    assert find_phones(f"call {text} now") == [text]


def test_phone_ignores_long_ids():
    assert find_phones("order 123456789012345678") == []


def test_full_invoice():
    info = extract_information("Invoice No. A-778\nDate 05/08/2024\nTotal ₹1,200.00", "invoice")
    assert info["Invoice No."] == "A-778"
    assert info["Total Amount"] == "₹1,200.00"
    assert info["Dates"] == ["05/08/2024"]


def test_empty_text():
    assert extract_information("  ", "invoice") == {}
