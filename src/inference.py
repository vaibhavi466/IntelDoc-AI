"""
inference.py - Document prediction pipeline for IntelDoc AI.

Runs OCR on the page images of a document and classifies the text with the
fine-tuned DistilBERT model.
"""
import torch  # keep first: importing it later fails on Windows (WinError 1114)

import os

import pytesseract
import streamlit as st
from PIL import Image
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import MODEL_DIR, HF_MODEL_ID, MAX_SEQ_LENGTH, RULE_THRESHOLD
from src.rules import apply_rules, is_modern_resume

# Cross-platform Tesseract path configuration
tesseract_path = os.getenv("TESSERACT_CMD")
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path


# Pages with a longest side below this many pixels are enlarged before OCR
SMALL_PAGE = 1000


# Cached so the model is not reloaded on every Streamlit rerun
@st.cache_resource
def load_model():
    """Load the local model, or download it from Hugging Face if HF_MODEL_ID is set."""
    if os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        source = str(MODEL_DIR)
    elif HF_MODEL_ID:
        source = HF_MODEL_ID
    else:
        return None, None
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    return tokenizer, model


def classify_text(text: str, tokenizer, model) -> tuple[str, float]:
    """Return the model's label and its softmax probability."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LENGTH).to(model.device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)
    confidence, idx = torch.max(probs, dim=-1)
    return model.config.id2label[idx.item()], confidence.item()


def enlarge_small_page(page):
    """Tesseract needs letters about 20 pixels tall, so scale up small pictures."""
    longest = max(page.size)
    if longest >= SMALL_PAGE:
        return page
    factor = min(4, round(1800 / longest))
    return page.convert("L").resize((page.width * factor, page.height * factor), Image.LANCZOS)


def predict_document(pages: list) -> dict:
    """
    Classify a document given its page images.
    Returns {"error": ...} or {"label", "confidence", "text", "overridden"}.
    `confidence` is always the model's probability for its own prediction.
    """
    tokenizer, model = load_model()
    if model is None:
        return {"error": "Model not found. Train it, or set HF_MODEL_ID (see Readme)."}

    try:
        text = "\n".join(pytesseract.image_to_string(enlarge_small_page(page)) for page in pages)
    except Exception as e:
        return {"error": f"OCR failed: {e}"}

    if not text.strip():
        return {"error": "No text found in document"}

    label, confidence = classify_text(text, tokenizer, model)
    if is_modern_resume(text, label):
        label, overridden = "resume", True
    else:
        label, overridden = apply_rules(text, label, confidence, RULE_THRESHOLD)
    return {"label": label, "confidence": confidence, "text": text, "overridden": overridden}
