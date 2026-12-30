import os
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()

# Paths
DATA_RAW_DIR     = ROOT / "data" / "raw"
DATA_CSV         = ROOT / "data" / "processed" / "documind_dataset.csv"
MODEL_DIR        = ROOT / "models" / "documind_v1"
DB_PATH          = ROOT / "documind.db"
EVAL_METRICS     = ROOT / "models" / "eval_metrics.json"
CONFUSION_MATRIX = ROOT / "models" / "confusion_matrix.png"
COMPARISON       = ROOT / "models" / "comparison.json"
ERRORS_CSV       = ROOT / "models" / "test_errors.csv"

# Hugging Face model id (e.g. "username/model-name"), used when MODEL_DIR is missing
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "")

# Set DEMO_MODE=1 for a public demo: each visitor gets a private history that is
# kept in memory only and disappears when they leave. Uploaded files are not stored.
DEMO_MODE = os.getenv("DEMO_MODE", "0") == "1"

# Model config
BASE_MODEL_NAME = "distilbert-base-uncased"
MAX_SEQ_LENGTH  = 512
BATCH_SIZE      = 8
LEARNING_RATE   = 2e-5
NUM_EPOCHS      = 3

# Rules can override the model only below this confidence. 0 = rules off.
# Pick the value from the validation split with: python -m src.compare_models
RULE_THRESHOLD = 0.0

# Only the first pages of long PDFs are read
MAX_PDF_PAGES = 10

# Categories (must match training data folder names)
DOCUMENT_CLASSES = ["email", "form", "invoice", "letter", "news_article", "resume"]
