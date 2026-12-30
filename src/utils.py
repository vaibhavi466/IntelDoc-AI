import datetime
import io
import os
import re
import sqlite3

import fitz
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import DB_PATH, DEMO_MODE, MAX_PDF_PAGES

DB_NAME = str(DB_PATH)

# --- FILE LOADING ---
def load_pages(file_bytes: bytes, extension: str) -> tuple[list, int]:
    """
    Turn an uploaded image or PDF into page images, without writing to disk.
    Returns (images, total pages in the file). Only MAX_PDF_PAGES are rendered.
    """
    if extension != "pdf":
        return [Image.open(io.BytesIO(file_bytes)).convert("RGB")], 1

    pages = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        total = doc.page_count
        for i in range(min(total, MAX_PDF_PAGES)):
            pix = doc.load_page(i).get_pixmap(dpi=150)
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return pages, total

# --- DATABASE FUNCTIONS ---
CREATE_TABLE = """CREATE TABLE IF NOT EXISTS documents
   (id             INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_date    TIMESTAMP,
    filename       TEXT,
    file_blob      BLOB,
    file_type      TEXT,
    category       TEXT,
    confidence     REAL,
    extracted_text TEXT,
    summary        TEXT)"""


def connect() -> sqlite3.Connection:
    """The shared database file, or in demo mode a private in-memory one per visitor."""
    if not DEMO_MODE:
        return sqlite3.connect(DB_NAME)
    if "history_db" not in st.session_state:
        # Streamlit can rerun a session on another thread
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.execute(CREATE_TABLE)
        st.session_state["history_db"] = conn
    return st.session_state["history_db"]


def init_db() -> None:
    """Create the documents table if it does not exist."""
    if not DEMO_MODE:
        os.makedirs(os.path.dirname(DB_NAME), exist_ok=True)
    with connect() as conn:
        conn.execute(CREATE_TABLE)

def save_to_db(uploaded_file, category: str, confidence: float, text: str, summary: str) -> str:
    """Save a processed document record to the database."""
    try:
        uploaded_file.seek(0)
        file_bytes = None if DEMO_MODE else uploaded_file.read()
        with connect() as conn:
            conn.execute(
                """INSERT INTO documents
                   (upload_date, filename, file_blob, file_type, category, confidence, extracted_text, summary)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (datetime.datetime.now(), uploaded_file.name, file_bytes,
                 uploaded_file.type, category, confidence, text, summary)
            )
        return "Added to your history for this visit" if DEMO_MODE else "Document saved to Database!"
    except Exception as e:
        return f"DB Error: {e}"

def get_db_history() -> pd.DataFrame:
    """Return the full document history ordered by most recent first."""
    with connect() as conn:
        return pd.read_sql_query(
            "SELECT id, upload_date, filename, category, confidence, summary "
            "FROM documents ORDER BY upload_date DESC",
            conn
        )
    

def delete_db_entries(ids_to_delete: list) -> bool:
    """Delete database rows by a list of IDs."""
    if not ids_to_delete:
        return False
    try:
        placeholders = ",".join(["?"] * len(ids_to_delete))
        with connect() as conn:
            conn.execute(
                f"DELETE FROM documents WHERE id IN ({placeholders})",
                ids_to_delete
            )
        return True
    except Exception as e:
        print(f"Delete Error: {e}")
        return False

# --- TEXT METRIC FUNCTIONS ---
def calculate_text_metrics(text):
    if not text: return None
    words = text.split()
    sentences = [s for s in text.split('.') if s.strip()]
    word_count = len(words)
    sentence_count = len(sentences)
    avg_word_len = sum(len(word) for word in words) / word_count if word_count > 0 else 0
    
    return {
        "Word Count": word_count,
        "Sentence Count": sentence_count,
        "Avg Word Length": round(avg_word_len, 1),
        "Readability Score (ARI)": round(4.71 * (len(text)/word_count) + 0.5 * (word_count/sentence_count) - 21.43, 1) if word_count > 0 and sentence_count > 0 else 0
    }

def clean_ocr_text(text: str) -> str:
    """
    Cleans raw OCR text to reduce noise, fix spacing, and remove non-standard characters
    which confuse NER and summarization models.
    """
    if not text:
        return ""
    # Replace newlines/tabs with spaces
    cleaned = text.replace('\n', ' ').replace('\t', ' ')
    # Remove nonsense sequences of special characters, keeping basic punctuation, letters, numbers, currency symbols
    cleaned = re.sub(r"[^a-zA-Z0-9\s.,@#$₹€£%+_'\-\/()&:]", ' ', cleaned)
    # Remove any extra space
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()
