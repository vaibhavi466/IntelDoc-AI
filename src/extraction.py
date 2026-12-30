import re
from functools import lru_cache

import spacy

from src.text_layout import paragraphs
from src.utils import clean_ocr_text

# The value must contain a digit, so "INVOICE No." is not read as a number
INVOICE_NO = re.compile(
    r"\b(?:invoice|inv|bill)\b\s*(?:no\b\.?|number\b|#)?\s*[:#]?\s*"
    r"((?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{2,})", re.IGNORECASE)
MONEY = re.compile(r"(₹|\$|€|£|Rs\.?|INR)\s*([\d,]+\.\d{2})", re.IGNORECASE)
# Fallback when OCR loses the currency symbol
LABELLED_AMOUNT = re.compile(
    r"(?:total|due|amount|payment|balance)\s*[:\-\s]*([\d,]+\.\d{2})", re.IGNORECASE)
INDIAN_MOBILE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)")


# Words that are never part of a name when they are all it consists of
LABEL_WORDS = set("""
    invoice bill to from ship sold date due no number phone tel fax email address page total
    tax terms order po customer client name subject re cc sent attn screenshot click search
    image menu button user profile monday tuesday wednesday thursday friday saturday sunday
    january february march april may june july august september october november december
    education experience employment projects skills certifications certification achievements
    internship internships publications languages awards qualifications objective gpa cgpa
    technical professional work relevant academic
""".split())
# Words that show a line at the top of a resume is not the person's name
NOT_A_NAME = {"curriculum", "vitae", "resume", "engineer", "developer", "analyst", "manager", "designer",
              "scientist", "consultant", "university", "college", "institute", "department", "summary", "profile",
              "biographical", "sketch", "personal", "data", "date", "place", "about", "the", "and", "dean",
              "corporation", "company", "associates", "inc", "inc."}
# Shown by mail apps around a message
MAIL_APP_WORDS = {"starred", "inbox", "snoozed", "sent", "drafts", "compose", "important", "unread", "purchases", "more"}
SENDER = re.compile(r"((?:[A-Z][\w.&'-]*\s+){0,4})<\s*([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})\s*>")
ORG_WORD = re.compile(
    r"\b(?:Inc|Corp|Corporation|Company|Ltd|Limited|LLC|LLP|GmbH|University|Institute|College|School|"
    r"Laborator(?:y|ies)|Labs?|Associates|Industries|Group|Department|Council|Hospital|Bank|Foundation|"
    r"Services|Solutions|Technologies|Library|Agency)\b", re.IGNORECASE)
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
# Table headings: a "name" containing one of these is a misread table row
TABLE_WORDS = {"subtotal", "quantity", "qty", "description", "amount"}
# Two to six words made of letters, with a company word at the end
COMPANY_NAME = re.compile(
    r"(?:[A-Z][A-Za-z.'&-]*,? ){1,5}"
    r"(?:Inc|Incorporated|Corp|Corporation|Co|Company|Ltd|Limited|LLC|LLP|Pvt|GmbH|Supplies|Services|"
    r"Associates|Industries|Group|Laboratories|Press|Agency|Store|Stores|Solutions|Technologies)\.?",
    re.IGNORECASE)


@lru_cache(maxsize=1)
def get_nlp():
    try:
        return spacy.load("en_core_web_sm")
    except OSError as e:
        raise RuntimeError("The spaCy model is missing. Run: pip install -r requirements.txt") from e


def unique(items) -> list:
    """Remove duplicates but keep the order they appear in the document."""
    return list(dict.fromkeys(items))


def find_invoice_number(text: str) -> str | None:
    match = INVOICE_NO.search(text)
    return match.group(1) if match else None


def find_total(text: str) -> str | None:
    """Largest amount in the document, shown with the currency it was written in."""
    amounts = MONEY.findall(text) or [("", a) for a in LABELLED_AMOUNT.findall(text)]
    parsed = []
    for symbol, amount in amounts:
        try:
            parsed.append((float(amount.replace(",", "")), symbol))
        except ValueError:
            continue
    if not parsed:
        return None
    value, symbol = max(parsed, key=lambda p: p[0])
    if symbol.lower().rstrip(".") in ("rs", "inr"):
        symbol = "₹"
    return f"{symbol}{value:,.2f}"


def find_phones(text: str) -> list:
    found = [m.group().strip() for m in INDIAN_MOBILE.finditer(text)]
    rest = INDIAN_MOBILE.sub(" ", text)
    return unique(found + [m.group().strip() for m in PHONE.finditer(rest)])


def find_names(text: str, category: str) -> tuple[list, list]:
    """
    People and organisations found by spaCy. Invoices, forms and resumes are read
    line by line, because joining the lines mixes table headings into the names.
    """
    if category in ("invoice", "form", "resume"):
        parts = [clean_ocr_text(line) for line in text.splitlines()]
    else:
        parts = [clean_ocr_text(block) for block in paragraphs(text)]
    ents = [ent for doc in get_nlp().pipe(p for p in parts if p) for ent in doc.ents]
    people = [ent.text.strip() for ent in ents if ent.label_ == "PERSON"]
    orgs = [ent.text.strip() for ent in ents if ent.label_ == "ORG"]
    return people, orgs


def is_valid_name(name: str) -> bool:
    """Filter out OCR noise and field labels that spaCy mistakes for names."""
    if not 3 <= len(name) <= 40 or not re.search(r"[A-Za-z]{2}", name):
        return False
    words = re.findall(r"[a-z]+", name.lower())
    return not all(w in LABEL_WORDS for w in words) and not any(w in TABLE_WORDS for w in words)


def is_person(name: str) -> bool:
    """Two to four capitalised words. Single words are too often OCR noise."""
    words = name.split()
    return (2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Z][A-Za-z.'-]*", w) for w in words)
            and is_valid_name(name) and not NOT_A_NAME.intersection(name.lower().split()))


def is_organisation(name: str, category: str) -> bool:
    if not re.fullmatch(r"[A-Z][A-Za-z.,&' -]*", name) or not is_valid_name(name):
        return False
    if category in ("resume", "form", "invoice"):
        return ORG_WORD.search(name) is not None  # short lines give spaCy too little context
    return len(name.split()) >= 2


def find_email_details(text: str) -> dict:
    """Subject and sender, from email headers or from a screenshot of a mail app."""
    details = {}
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        header = re.match(r"\W*(subject|from)\s*:\s*(.+)", line, re.IGNORECASE)
        if header:
            details.setdefault(header.group(1).title(), header.group(2).strip())
    for i, line in enumerate(lines):
        sender = SENDER.search(line)
        if not sender:
            continue
        name = " ".join(w for w in sender.group(1).split() if w.lower() not in MAIL_APP_WORDS)
        details.setdefault("From", f"{name} ({sender.group(2)})" if name else sender.group(2))
        above = [ln for ln in lines[max(0, i - 3):i] if len(ln.split()) >= 3]
        if "Subject" not in details and above:
            # Mail apps show the subject above the sender, next to an "Inbox x" label
            subject = re.split(r"[\s_]+inbox\s*[x×]", above[-1], flags=re.IGNORECASE)[0]
            subject = re.sub(r"^\W*[A-Za-z]*\W*\d+\s+", "", subject).strip(" _")
            if len(subject.split()) >= 2:
                details["Subject"] = subject
        break
    return details


def find_vendor(text: str) -> str | None:
    """The sender of an invoice, if one of the first lines looks like a company name."""
    lines = [clean_ocr_text(line) for line in text.splitlines()]
    for line in [ln for ln in lines if ln][:3]:
        name = re.sub(r"\b(?:tax\s+)?invoice\b", " ", line, flags=re.IGNORECASE)
        name = re.sub(r"\s+", " ", name).strip(" .,:-#&")
        if name[:1].isupper() and COMPANY_NAME.fullmatch(name) and is_valid_name(name):
            return name
    return None


def find_candidate(text: str) -> str | None:
    """The person a resume is about: one of the first lines, if it looks like a name."""
    lines = [clean_ocr_text(line) for line in text.splitlines()]
    for line in [ln for ln in lines if ln][:3]:
        if is_person(line):
            return line.title() if line.isupper() else line
    return None


def extract_information(text: str, category: str) -> dict:
    """
    Extracts important information from document text based on predicted category.
    Cleans text first and filters out noisy entities.
    """
    category = category.lower().strip()
    results = {}

    if not text or not text.strip():
        return results

    # 1. Find people and organisations
    cleaned_text = clean_ocr_text(text)
    raw_people, raw_orgs = find_names(text, category)
    people = unique(p for p in raw_people if is_person(p))
    orgs = unique(o for o in raw_orgs if is_organisation(o, category))

    # If "Google" and "Google Inc." both exist, keep "Google Inc.", in document order
    def remove_substrings(names):
        return [n for n in names if not any(n != other and n in other for other in names)]

    people = remove_substrings(people)
    orgs = remove_substrings(orgs)

    # On a resume, spaCy takes tools such as "LangChain" for people. The candidate is found below
    if people and category != "resume":
        results["People/Names"] = people[:5]
    if orgs:
        results["Organizations"] = orgs[:5]

    # 3. Enhanced Date Extraction
    # Match dd/mm/yyyy (or with . and -), Month dd, yyyy and dd Month yyyy
    date_patterns = [
        r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
        rf"\b{MONTH}\.? \d{{1,2}},? \d{{4}}\b",
        rf"\b\d{{1,2}}(?:st|nd|rd|th)? {MONTH},? \d{{4}}\b",
    ]
    dates = []
    for pattern in date_patterns:
        dates.extend(re.findall(pattern, text, re.IGNORECASE))
    dates = unique(dates)
    if dates:
        results["Dates"] = dates[:3]

    # 4. Email Extraction
    emails = re.findall(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", cleaned_text)
    if emails:
        results["Emails"] = unique(emails)[:3]

    # 5. Phone Extraction
    phones = find_phones(cleaned_text)
    if phones:
        results["Phones"] = phones[:2]

    # 6. Category-specific extraction details
    if category == "invoice":
        vendor = find_vendor(text)
        if vendor:
            results["Vendor"] = vendor
        inv_no = find_invoice_number(text)
        if inv_no:
            results["Invoice No."] = inv_no
        total = find_total(text)
        if total:
            results["Total Amount"] = total

    elif category == "resume":
        candidate = find_candidate(text)
        if candidate:
            results = {"Name": candidate, **results}
        linkedin = re.findall(r"linkedin\.com/in/[\w\-]+", text, re.IGNORECASE)
        if linkedin:
            results["LinkedIn"] = linkedin[0]
            
        git = re.findall(r"github\.com/[\w\-]+", text, re.IGNORECASE)
        if git:
            results["GitHub"] = git[0]

    elif category == "email":
        results = {**find_email_details(text), **results}

    return results
