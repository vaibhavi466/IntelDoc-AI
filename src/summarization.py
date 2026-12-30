import streamlit as st
from transformers import pipeline
from src.config import DEMO_MODE
from src.extraction import extract_information
from src.text_layout import key_sentences, sentences
from src.utils import clean_ocr_text


@st.cache_resource
def _get_summarizer():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=-1  # force CPU
    )

def generate_summary(text: str, category: str = "general")->str:
    """
    Summarizes document text. Uses structured summaries for standard document types
    and the abstractive model for text-heavy documents (news articles, letters).
    """
    category = category.lower().strip()
    
    # 1. Clean OCR text
    cleaned = clean_ocr_text(text)
    
    # If text is too short, avoid summarization model
    words = cleaned.split()
    if len(words) < 15:
        return "Document text is too brief to summarize."

    # 2. Category-Aware Smart Summarization
    if category == "invoice":
        info = extract_information(text, "invoice")
        parts = ["Invoice"]
        for text_before, field in (("#", "Invoice No."), ("from ", "Vendor"),
                                   ("dated ", "Dates"), ("for a total of ", "Total Amount")):
            value = info.get(field)
            if value:
                parts.append(text_before + (value[0] if isinstance(value, list) else value))
        if len(parts) == 1:
            return "Invoice. No details could be read."
        return f"{' '.join(parts)}."

    elif category == "resume":
        info = extract_information(text, "resume")
        name = f" of {info['Name']}" if info.get("Name") else ""
        email = f" (Contact: {info['Emails'][0]})" if info.get("Emails") else ""
        return f"Resume{name}{email}."

    elif category == "email":
        info = extract_information(text, "email")
        sender = f" from {info['From']}" if info.get("From") else ""
        subject = f" about \"{info['Subject']}\"" if info.get("Subject") else ""
        return f"Email{sender}{subject}."

    elif category == "form":
        info = extract_information(text, "form")
        names = info.get("People/Names") or info.get("Organizations") or []
        return f"Form mentioning {', '.join(names)}." if names else "Form. No names could be read."

    # 3. Letters and news articles
    if len(sentences(text)) < 2 or not key_sentences(text):
        return "The text is too short or too unclear to summarize. Try a larger or sharper image."

    if DEMO_MODE:
        # The summarisation model needs more memory than free hosting offers
        return key_sentences(text)

    prose = " ".join(sentences(text))
    try:
        summary_output = _get_summarizer()(prose[:3000], max_length=130, min_length=30, do_sample=False)
        return summary_output[0]['summary_text']
    except Exception:
        return key_sentences(text)
