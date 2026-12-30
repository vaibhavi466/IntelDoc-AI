"""
rules.py - Keyword rules that can override the classifier.

Kept separate from inference.py so they can be tested and evaluated
without Streamlit or the model.
"""
import re

INVOICE_KEYWORDS = [
    'invoice', 'inv', 'bill to', 'purchase order', 'invoice number', 'total amount',
    'total due', 'amount due', 'subtotal', 'unit price', 'quantity', 'qty', 'payment',
    'balance due', 'tax', 'price', 'customer', 'customer id', 'client', 'remit to',
    'due date', 'invoice date', 'grand total', 'description', 'charges', 'amount'
]
# Common OCR misreads of "invoice"
INVOICE_TYPOS = ['invoic', 'ewoice', 'invno', 'inv_no']

RESUME_KEYWORDS = [
    'resume', 'curriculum vitae', 'education', 'work experience', 'experience',
    'projects', 'skills', 'languages', 'hobbies', 'c.v.', 'gpa', 'extracurricular'
]
EMAIL_HEADERS = ['subject:', 'from:', 'to:', 'sent:', 'cc:', 'bcc:']

MIN_SCORE = 4


def has_term(term: str, text: str) -> bool:
    """Whole-word match, so 'inv' does not match 'invited'."""
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None


def rule_scores(text: str) -> dict:
    """Score each class the rules know about."""
    text = text.lower()

    invoice = sum(has_term(kw, text) for kw in INVOICE_KEYWORDS)
    if has_term('invoice', text) or any(has_term(t, text) for t in INVOICE_TYPOS):
        invoice += 2
    if has_term('total', text):
        invoice += 1

    resume = sum(has_term(kw, text) for kw in RESUME_KEYWORDS)
    if any(has_term(kw, text) for kw in ('resume', 'curriculum vitae', 'c.v.')):
        resume += 2
    if has_term('education', text) and (has_term('experience', text) or has_term('skills', text)):
        resume += 2

    email = sum(has_term(kw, text) for kw in EMAIL_HEADERS)
    if has_term('from:', text) and any(has_term(kw, text) for kw in ('to:', 'subject:', 'sent:')):
        email += 3

    return {'invoice': invoice, 'resume': resume, 'email': email}


def rule_label(text: str) -> str | None:
    """Best class according to the rules, or None if nothing scores high enough."""
    scores = rule_scores(text)
    best = max(scores, key=scores.get)
    return best if scores[best] >= MIN_SCORE else None


def apply_rules(text: str, model_label: str, model_confidence: float,
                threshold: float) -> tuple[str, bool]:
    """
    Let the rules replace the model's label only when the model's own
    confidence is below `threshold`. A threshold of 0 turns the rules off.
    Returns (label, overridden).
    """
    if model_confidence >= threshold:
        return model_label, False
    label = rule_label(text)
    if label is None or label == model_label:
        return model_label, False
    return label, True


# A resume section heading alone on its line, such as "WORK EXPERIENCE" or "Technical Skills:"
RESUME_HEADING = re.compile(
    r"^\W*(?:(?:work|professional|technical|relevant|academic|key|core)\s+)?"
    r"(education|experience|employment|projects|skills|certifications?|achievements|"
    r"internships?|publications|languages|awards|qualifications)\W*$", re.IGNORECASE)
EMAIL_HEADER = re.compile(r"^\W*(?:from|to|sent|subject|cc)\s*:", re.IGNORECASE)


def is_modern_resume(text: str, model_label: str) -> bool:
    """
    Catch resumes that the model calls emails. The training resumes are decades old,
    so contact lines with email addresses and links look like emails to the model.
    Needs two different section headings and no email header.
    """
    if model_label != "email":
        return False
    lines = text.splitlines()
    if any(EMAIL_HEADER.match(line) for line in lines):
        return False
    headings = {m.group(1).lower() for m in map(RESUME_HEADING.match, lines) if m}
    return len(headings) >= 2
