import pytest

from src.extraction import (extract_information, find_candidate, find_email_details, is_person, find_invoice_number, find_phones, find_total,
                            find_vendor, is_valid_name)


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


@pytest.mark.parametrize("text, expected", [
    ("Northwind Paper Supplies INVOICE\n14 Sample Street", "Northwind Paper Supplies"),
    ("INVOICE\nThe American Tobacco Company\nNew York", "The American Tobacco Company"),
    ("q estes co\n123", None),
    ("Bill To:\nMaple Grove Library", None),
])
def test_vendor(text, expected):
    assert find_vendor(text) == expected


@pytest.mark.parametrize("name, valid", [
    ("Bill", False), ("Bill Smith", True), ("Subtotal", False),
    ("Exampleville Description Quantity Unit", False), ("Total Due", False), ("12/05", False),
])
def test_field_labels_are_not_names(name, valid):
    assert is_valid_name(name) is valid


def test_table_headings_stay_out_of_invoice_names():
    text = ("Northwind Paper Supplies INVOICE\nInvoice No. NP-20417\nBill To:\nMaple Grove Library\n"
            "220 Demo Avenue, Exampleville\nDescription Quantity Unit Price Amount\nSubtotal 423.50\nTotal Due $457.38")
    info = extract_information(text, "invoice")
    assert info["Vendor"] == "Northwind Paper Supplies"
    assert "Bill" not in info.get("People/Names", [])
    assert not any("Quantity" in org for org in info.get("Organizations", []))


@pytest.mark.parametrize("text, expected", [
    ("Asha Verma\nasha@example.com\nEXPERIENCE", "Asha Verma"),
    ("DANIEL REYES\nData Analyst", "Daniel Reyes"),
    ("CURRICULUM VITAE\nMary L. Jones\nBorn 1930", "Mary L. Jones"),
    ("Software Engineer\nWork Experience\nBrightline", None),
])
def test_candidate_name(text, expected):
    assert find_candidate(text) == expected


def test_dates_with_the_day_first():
    assert extract_information("Vashi\n6 July 2010\nDear Sir", "letter")["Dates"] == ["6 July 2010"]


def test_tools_on_a_resume_are_not_people():
    info = extract_information("Asha Verma\nEXPERIENCE\nLangChain, Streamlit, MLflow\nModel Benchmarking", "resume")
    assert info == {"Name": "Asha Verma"}


@pytest.mark.parametrize("name, valid", [
    ("Ravi Menon", True), ("Roxy Mathew Koll", True), ("inbox x @ @", False), ("tom", False), ("desracton duet", False),
])
def test_person_names(name, valid):
    assert is_person(name) is valid


def test_email_headers():
    assert find_email_details("From: Priya Nair <priya@example.com>\nSubject: Project update\nHi") == {
        "From": "Priya Nair <priya@example.com>", "Subject": "Project update"}


def test_email_screenshot():
    text = "@inbo 1038 [GitHub] A new app was added to your account _ inbox x @ @ e\nx\nStarred GitHub <noreply@github.com> Wed\nto me"
    assert find_email_details(text) == {
        "From": "GitHub (noreply@github.com)", "Subject": "[GitHub] A new app was added to your account"}
