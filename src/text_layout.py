"""
text_layout.py - Turn raw OCR text into paragraphs and sentences.

OCR breaks lines where the page does. Summaries, names and sentence counts need
the original sentences back.
"""
import re
from collections import Counter

ABBREVIATIONS = r"(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bMrs\.)(?<!\bNo\.)(?<!\bSt\.)(?<!\b[A-Z]\.)"
SENTENCE_BREAK = re.compile(ABBREVIATIONS + r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]*[A-Z0-9])")
STOP_WORDS = set("""
    a about after all also an and any are as at be been but by can could did do for from had has have he her
    his how i if in into is it its more no not of on one only or our out over she should so some such than
    that the their them then there these they this to too up us very was we were what when where which who
    will with would you your said according
""".split())


def paragraphs(text: str) -> list:
    """Join the lines of each paragraph, including ones split across columns."""
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        block = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", block.strip())  # heat-\nwaves
        block = re.sub(r"\s+", " ", block)
        if not block:
            continue
        # A block starting in lower case continues the one before it
        if blocks and block[0].islower() and blocks[-1][-1] not in ".!?:":
            blocks[-1] += " " + block
        else:
            blocks.append(block)
    return blocks


def sentences(text: str) -> list:
    """Complete sentences only: headings, addresses and table rows are left out."""
    found = []
    for block in paragraphs(text):
        for part in SENTENCE_BREAK.split(block):
            part = part.strip(" '\"‘’“”")
            if len(re.findall(r"[A-Za-z]{2,}", part)) >= 4 and re.search(r"[.!?]$", part):
                found.append(part)
    return found


def key_sentences(text: str, count: int = 3) -> str:
    """The opening sentence plus those with the document's most frequent words, in order."""
    # Very long "sentences" are usually several run together by bad OCR
    found = [s for s in list(dict.fromkeys(sentences(text))) if len(s.split()) <= 60]
    if len(found) <= count:
        return " ".join(found)
    words = [[w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP_WORDS] for s in found]
    frequency = Counter(w for ws in words for w in ws)

    def score(i):
        return sum(frequency[w] for w in set(words[i])) / (len(words[i]) + 5)

    best = sorted(range(1, len(found)), key=score, reverse=True)[:count - 1]
    return " ".join(found[i] for i in sorted([0, *best]))


def text_metrics(text: str, category: str) -> dict:
    """Counts for the dashboard. Sentences and reading level only make sense for prose."""
    words = [w for w in text.split() if re.search(r"[A-Za-z0-9]", w)]
    if not words:
        return {}
    letters = [len(re.findall(r"[A-Za-z0-9]", w)) for w in words]
    metrics = {"Words": len(words), "Lines": sum(1 for ln in text.splitlines() if ln.strip()),
               "Avg word length": round(sum(letters) / len(words), 1)}
    found = sentences(text)
    if category in ("letter", "news_article", "email") and found:
        metrics["Sentences"] = len(found)
        if category != "email":
            prose = [w for w in " ".join(found).split() if re.search(r"[A-Za-z0-9]", w)]
            chars = sum(len(re.findall(r"[A-Za-z0-9]", w)) for w in prose)
            grade = 4.71 * chars / len(prose) + 0.5 * len(prose) / len(found) - 21.43
            metrics["Reading grade (ARI)"] = round(max(grade, 1), 1)
    return metrics
