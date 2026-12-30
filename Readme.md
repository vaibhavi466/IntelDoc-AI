# IntelDoc AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit 1.35](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io/)
[![DistilBERT](https://img.shields.io/badge/Model-DistilBERT-yellow.svg)](https://huggingface.co/distilbert-base-uncased)

IntelDoc AI reads a scanned document (image or PDF), works out what kind of document it is, pulls out the key details and writes a short summary. It handles six types: email, form, invoice, letter, news article and resume.

## How it works

```
Image / PDF -> Tesseract OCR -> DistilBERT classifier -> entity extraction -> summary -> SQLite + Streamlit
```

1. **OCR**: Tesseract reads up to the first 10 pages.
2. **Classification**: a fine-tuned DistilBERT model classifies the raw OCR text, the same kind of text it was trained on.
3. **Extraction**: spaCy finds people and organisations. Regular expressions find dates, emails, phone numbers, invoice numbers and totals.
4. **Summary**: letters and news articles go through DistilBART. The other types use a sentence template filled with the extracted details.

There is also a set of keyword rules that can override the model when it is unsure. They are **off by default** (`RULE_THRESHOLD = 0` in `src/config.py`) because they have not yet been shown to improve results.

## Results

DistilBERT on 500 test documents, without the keyword rules:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| email | 0.98 | 0.99 | 0.98 |
| form | 0.92 | 0.79 | 0.85 |
| invoice | 0.81 | 0.93 | 0.87 |
| letter | 0.90 | 0.90 | 0.90 |
| news_article | 0.95 | 0.94 | 0.94 |
| resume | 0.97 | 0.97 | 0.97 |
| **Accuracy / macro F1** | | | **0.918 / 0.918** |

![Confusion matrix](data/confusion_matrix.png)

The most common mistake is reading a form as an invoice (11 of 84 forms).

## Limitations

- With 500 test documents, the 95% interval on accuracy is roughly 89% to 94%.
- The training documents are mostly older scanned business papers, using six of the RVL-CDIP categories. Results on modern digital documents may differ.
- DistilBERT only sees the first 512 tokens, so later pages rarely affect the predicted type.
- Entity extraction has not been measured on labelled data. It depends heavily on OCR quality, and the ₹ symbol is often lost.
- The app has no login. Everyone using the same deployment shares one history, so do not upload private documents to a public instance.

## Setup

Install Python 3.10 or 3.11 and Tesseract ([Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)). On Windows, set `TESSERACT_CMD` to the path of `tesseract.exe`.

```bash
git clone https://github.com/vaibhavi466/IntelDoc-AI.git
cd IntelDoc-AI
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The model weights are not stored in this repository. Train the model (below), or set `HF_MODEL_ID` to a copy hosted on Hugging Face. Then start the app:

```bash
streamlit run app.py
```

## Training and evaluation

Put the images in `data/raw/<train|val|test>/<class>/`, then run these from the project root:

```bash
python -m src.create_dataset    # OCR every image into one CSV
python -m src.check_leakage     # look for the same document in two splits
python -m src.train_model       # fine-tune DistilBERT, tracked in MLflow
python -m src.evaluate          # test metrics and confusion matrix
python -m src.compare_models    # TF-IDF baseline vs rules vs DistilBERT vs both
```

Run the tests with `python -m pytest`.

## Project structure

| Path | What it does |
|---|---|
| [app.py](app.py) | Streamlit app |
| [src/inference.py](src/inference.py) | OCR and classification |
| [src/rules.py](src/rules.py) | Optional keyword rules |
| [src/extraction.py](src/extraction.py) | Names, dates, phones, invoice fields |
| [src/summarization.py](src/summarization.py) | Template and DistilBART summaries |
| [src/train_model.py](src/train_model.py) | Fine-tuning |
| [src/evaluate.py](src/evaluate.py) | Test metrics |
| [src/compare_models.py](src/compare_models.py) | Baseline and rules comparison |
| [src/check_leakage.py](src/check_leakage.py) | Duplicate check across splits |
| [experiments/](experiments) | Early prototypes, not used by the app |
