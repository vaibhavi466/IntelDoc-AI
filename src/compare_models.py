"""
compare_models.py - Does each part of the classifier earn its place?

Compares TF-IDF + logistic regression, keyword rules, DistilBERT, and
DistilBERT + rules on the test split. The rule threshold is chosen on the
validation split, so the test split is only used for the final numbers.

Usage: python -m src.compare_models
"""
import torch  # keep first: importing it later fails on Windows (WinError 1114)

import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from tqdm import tqdm

from src.config import COMPARISON, DATA_CSV, ERRORS_CSV
from src.inference import classify_text, load_model
from src.rules import apply_rules, rule_label

THRESHOLDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0,
                                   labels=sorted(set(y_true))), 4),
    }


def with_rules(texts, predictions, threshold) -> list:
    return [apply_rules(t, label, conf, threshold)[0]
            for t, (label, conf) in zip(texts, predictions)]


def pick_threshold(texts, y_true, predictions) -> float:
    """Best validation macro F1. Ties go to the lower threshold (fewer overrides)."""
    return max(THRESHOLDS,
               key=lambda t: (score(y_true, with_rules(texts, predictions, t))["macro_f1"], -t))


def main():
    df = pd.read_csv(DATA_CSV).dropna(subset=["text"])
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    print(f"train {len(train)} | val {len(val)} | test {len(test)}")

    tokenizer, model = load_model()
    if model is None:
        raise SystemExit("Model not found. Train it first or set HF_MODEL_ID.")
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    def predict(frame, name):
        return [classify_text(t, tokenizer, model) for t in tqdm(frame["text"], desc=name)]

    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    ).fit(train["text"], train["category"])

    val_preds, test_preds = predict(val, "val"), predict(test, "test")
    threshold = pick_threshold(val["text"], val["category"], val_preds)

    y = test["category"].tolist()
    results = {
        "TF-IDF + LogReg": score(y, baseline.predict(test["text"])),
        # "none" = the rules had no answer, counted as wrong
        "Rules only": score(y, [rule_label(t) or "none" for t in test["text"]]),
        "DistilBERT": score(y, [label for label, _ in test_preds]),
        "DistilBERT + rules": score(y, with_rules(test["text"], test_preds, threshold)),
    }
    print("\n", pd.DataFrame(results).T)
    print(f"\nRule threshold picked on validation: {threshold}"
          + (" (rules did not help, keep them off)" if threshold == 0 else ""))

    with open(COMPARISON, "w") as f:
        json.dump({"test_size": len(test), "rule_threshold": threshold, "results": results}, f, indent=2)

    errors = test[["filename", "category", "text"]].assign(
        predicted=[p[0] for p in test_preds], confidence=[round(p[1], 3) for p in test_preds])
    errors = errors[errors["category"] != errors["predicted"]]
    errors["text"] = errors["text"].str[:300]
    errors.sort_values("confidence", ascending=False).to_csv(ERRORS_CSV, index=False)
    print(f"{len(errors)} DistilBERT mistakes written to {ERRORS_CSV}")


if __name__ == "__main__":
    main()
