from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import csv


LABEL_TO_SCORE = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}


def classification_from_score(score: float, low_threshold: float, high_threshold: float) -> str:
    if score >= high_threshold:
        return "High Risk"
    if score <= low_threshold:
        return "Low Risk"
    return "Medium Risk"


def evaluate_rows(rows: Iterable[dict], low_threshold: float, high_threshold: float) -> dict[str, float]:
    labels: list[str] = []
    predictions: list[str] = []
    for row in rows:
        if "predicted_score" not in row or "label" not in row:
            continue
        labels.append(row["label"])
        predictions.append(classification_from_score(float(row["predicted_score"]), low_threshold, high_threshold))

    if not labels:
        return {"f1_macro": 0.0, "precision_macro": 0.0, "recall_macro": 0.0}

    unique_labels = sorted(set(labels) | set(predictions))
    precision_scores = []
    recall_scores = []
    f1_scores = []
    for label in unique_labels:
        tp = sum(1 for truth, pred in zip(labels, predictions, strict=True) if truth == label and pred == label)
        fp = sum(1 for truth, pred in zip(labels, predictions, strict=True) if truth != label and pred == label)
        fn = sum(1 for truth, pred in zip(labels, predictions, strict=True) if truth == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

    return {
        "f1_macro": sum(f1_scores) / len(f1_scores),
        "precision_macro": sum(precision_scores) / len(precision_scores),
        "recall_macro": sum(recall_scores) / len(recall_scores),
        "support": len(labels),
        "label_counts": Counter(labels),
    }


def load_dataset(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate threshold selection against a golden dataset.")
    parser.add_argument("dataset", help="CSV dataset with label and predicted_score columns")
    parser.add_argument("--low-threshold", type=float, default=1.8)
    parser.add_argument("--high-threshold", type=float, default=5.0)
    args = parser.parse_args()

    metrics = evaluate_rows(load_dataset(args.dataset), args.low_threshold, args.high_threshold)
    print(metrics)


if __name__ == "__main__":
    main()
