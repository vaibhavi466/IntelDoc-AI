# IntelDoc AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit 1.35](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io/)
[![DistilBERT](https://img.shields.io/badge/Model-DistilBERT-yellow.svg)](https://huggingface.co/distilbert-base-uncased)

IntelDoc AI reads a scanned document (image or PDF), works out what kind of document it is, pulls out the key details and writes a short summary. It handles six types: email, form, invoice, letter, news article and resume.

**[Try the live demo](https://inteldoc-ai.streamlit.app)** with [this sample invoice](samples/sample_invoice.png), which is fictional. If the app is asleep, press the button to wake it up. Please do not upload private documents.

![The app analysing the sample invoice](samples/demo_screenshot.png)

## How it works

```
Image / PDF -> Tesseract OCR -> DistilBERT classifier -> entity extraction -> summary -> SQLite + Streamlit
```

1. **OCR**: Tesseract reads up to the first 10 pages.
2. **Classification**: a fine-tuned DistilBERT model classifies the raw OCR text, the same kind of text it was trained on.
3. **Extraction**: spaCy finds people and organisations. Regular expressions find dates, emails, phone numbers, invoice numbers and totals.
4. **Summary**: letters and news articles go through DistilBART. The other types use a sentence template filled with the extracted details.

There is also a set of keyword rules that can override the model when it is unsure. They are **off by default** (`RULE_THRESHOLD = 0` in `src/config.py`) because they did not improve results on the validation data.

## Results

All models are scored on the same 2,984 test documents. The learned models were trained on the same 8,891 documents, with duplicates across splits removed.

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.887 | 0.887 |
| **DistilBERT** | **0.907** | **0.907** |

The keyword rules were tested at several confidence thresholds on the validation data. None beat leaving them off.

DistilBERT by class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| email | 0.94 | 0.94 | 0.94 |
| form | 0.85 | 0.83 | 0.84 |
| invoice | 0.83 | 0.93 | 0.87 |
| letter | 0.91 | 0.88 | 0.89 |
| news_article | 0.93 | 0.90 | 0.92 |
| resume | 0.99 | 0.96 | 0.98 |

![Confusion matrix](data/confusion_matrix.png)

### Where it goes wrong

- 156 of the 277 mistakes involve forms. The most common one is reading a form as an invoice (56 of 495 forms).
- 56 mistakes are pages where OCR found fewer than 20 words. Others are garbled text, some of it apparently from rotated scans.
- Half of the mistakes were made with over 90% confidence, so the confidence score alone is not enough to catch errors.

### Fixing the evaluation

The first version of this project scored 0.918 on 500 test documents. That dataset only used the first 100 files of each class and split in alphabetical order. On the full test set the same model scored 0.819. I rebuilt the dataset from all 15,021 scans, removed duplicates and retrained, which gave the 0.907 above.

## Limitations

- With 2,984 test documents, the 95% interval on accuracy is roughly 90% to 92%.
- The training documents are mostly older scanned business papers, using six of the RVL-CDIP categories. In a sample of 252 resumes with a readable year, half have none after 1982 and only 7 reach 2000.
- Because of that, the model often calls modern resumes emails. In a small check, it did so for all 4 fictional modern resumes that have a contact line and section headings. The app corrects this with a narrow rule (`is_modern_resume` in `src/rules.py`). The rule is not part of the scores above, and did not change any of 1,196 validation and test documents it was checked on. The proper fix is to train on modern documents.
- DistilBERT only sees the first 512 tokens, so later pages rarely affect the predicted type.
- Entity extraction has not been measured on labelled data. It depends heavily on OCR quality, and the ₹ symbol is often lost.
- The app has no login. Everyone using the same deployment shares one history unless demo mode is on.

## Setup

Install Python 3.10 or 3.11 and Tesseract ([Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)). On Windows, set `TESSERACT_CMD` to the path of `tesseract.exe`.

```bash
git clone https://github.com/vaibhavi466/IntelDoc-AI.git
cd IntelDoc-AI
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

The model weights are [on Hugging Face](https://huggingface.co/Vaibhavi466/inteldoc-distilbert), not in this repository. To use them, set the environment variable `HF_MODEL_ID=Vaibhavi466/inteldoc-distilbert`, or train the model yourself (below). Then start the app:

```bash
streamlit run app.py
```

### Running a public demo

Set `DEMO_MODE=1` and `HF_MODEL_ID`. Each visitor then gets a private history that is never saved, and letters and news articles show their key sentences instead of an AI-written summary, because the summary model needs more memory than free hosting offers. `packages.txt` installs Tesseract on Streamlit Community Cloud.

## Training and evaluation

Put the images in `data/raw/<train|val|test>/<class>/`, then run these from the project root:

```bash
python -m src.create_dataset    # OCR every image into one CSV
python -m src.check_leakage     # look for the same document in two splits
python -m src.train_model       # fine-tune DistilBERT, tracked in MLflow
python -m src.evaluate          # test metrics and confusion matrix
python -m src.compare_models    # TF-IDF baseline vs rules vs DistilBERT vs both
```

To train on a free GPU, use [the Colab notebook](notebooks/02_train_on_colab.ipynb).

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
| [src/upload_model.py](src/upload_model.py) | Publishes the model on Hugging Face |
| [experiments/](experiments) | Early prototypes, not used by the app |
