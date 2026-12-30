"""
upload_model.py - Publish the trained model on Hugging Face.

Only the model files and a short model card are uploaded, never any documents.
Asks for a Hugging Face token (with write access) if you are not logged in.

Usage: python -m src.upload_model <username>/<model-name>
"""
import json
import sys

from huggingface_hub import HfApi, get_token, login

from src.config import BASE_MODEL_NAME, DOCUMENT_CLASSES, EVAL_METRICS, MODEL_DIR

MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


def model_card(metrics: dict) -> str:
    return f"""---
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: {BASE_MODEL_NAME}
---

# IntelDoc document classifier

DistilBERT fine-tuned to classify the OCR text of scanned documents into six types:
{", ".join(DOCUMENT_CLASSES)}.

Accuracy {metrics["accuracy"]:.3f} and macro F1 {metrics["macro_f1"]:.3f} on a held-out test set.
It was trained on older scanned business papers, so results on modern documents may differ.

Code, evaluation and limitations: https://github.com/vaibhavi466/IntelDoc-AI
"""


def main(repo_id: str):
    missing = [f for f in MODEL_FILES if not (MODEL_DIR / f).exists()]
    if missing:
        raise SystemExit(f"Missing in {MODEL_DIR}: {', '.join(missing)}")
    if not get_token():
        login()

    api = HfApi()
    api.create_repo(repo_id, exist_ok=True)
    with open(EVAL_METRICS) as f:
        card = model_card(json.load(f))
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=repo_id, allow_patterns=MODEL_FILES)
    print(f"Done: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        raise SystemExit(__doc__)
    main(sys.argv[1])
