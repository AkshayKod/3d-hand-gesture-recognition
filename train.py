from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sign_language_utils import (
    TrainingArtifacts,
    get_feature_columns,
    load_dataset,
    maybe_augment_dataset,
    save_artifacts,
    train_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a sign language recognition model from landmarks CSV.")
    parser.add_argument("--data", default="landmarks.csv", help="Input CSV file with normalized hand landmarks.")
    parser.add_argument(
        "--model",
        default="xgboost",
        choices=["xgboost", "gradient_boosting", "random_forest", "mlp"],
        help="Model family to train.",
    )
    parser.add_argument("--use-z", action="store_true", help="Train with 63-dimensional xyz features.")
    parser.add_argument("--augment", type=int, default=2, help="Number of augmented samples to generate per row.")
    parser.add_argument("--cv-splits", type=int, default=5, help="Stratified K-Fold splits.")
    parser.add_argument("--search-iterations", type=int, default=20, help="Randomized search iterations.")
    parser.add_argument("--output-model", default="sign_language_model.joblib", help="Saved model artifact path.")
    parser.add_argument("--confusion-matrix", default="confusion_matrix.png", help="Confusion matrix image path.")
    return parser.parse_args()


def print_metrics(report: Dict[str, Dict[str, float]], accuracy: float) -> None:
    print(f"\nOverall Accuracy: {accuracy:.4f}\n")
    print("Per-class metrics:")
    for label, metrics in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        print(
            f"  {label:<20} "
            f"precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} "
            f"f1={metrics['f1-score']:.4f} "
            f"support={int(metrics['support'])}"
        )

    macro = report["macro avg"]
    weighted = report["weighted avg"]
    print("\nSummary:")
    print(
        f"  Macro Precision={macro['precision']:.4f} "
        f"Macro Recall={macro['recall']:.4f} "
        f"Macro F1={macro['f1-score']:.4f}"
    )
    print(
        f"  Weighted Precision={weighted['precision']:.4f} "
        f"Weighted Recall={weighted['recall']:.4f} "
        f"Weighted F1={weighted['f1-score']:.4f}"
    )


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    output_path: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Sign Language Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    features, labels = load_dataset(args.data, use_z=args.use_z)
    features, labels = maybe_augment_dataset(
        features=features,
        labels=labels,
        use_z=args.use_z,
        num_augments=args.augment,
    )

    model, label_encoder, summary = train_model(
        features=features,
        labels=labels,
        model_name=args.model,
        search_iterations=args.search_iterations,
        cv_splits=args.cv_splits,
    )

    encoded_labels = summary["encoded_labels"]
    predictions = summary["cv_predictions"]
    decoded_true = label_encoder.inverse_transform(encoded_labels)
    decoded_pred = label_encoder.inverse_transform(predictions)

    accuracy = accuracy_score(encoded_labels, predictions)
    report = classification_report(
        decoded_true,
        decoded_pred,
        output_dict=True,
        zero_division=0,
    )
    print(f"Best Params: {summary['best_params']}")
    print(f"Best CV Macro-F1: {summary['best_score']:.4f}")
    print_metrics(report, accuracy)

    save_confusion_matrix(decoded_true, decoded_pred, list(label_encoder.classes_), Path(args.confusion_matrix))

    artifacts = TrainingArtifacts(
        model=model,
        label_encoder=label_encoder,
        use_z=args.use_z,
        feature_columns=get_feature_columns(args.use_z),
        model_name=args.model,
    )
    save_artifacts(artifacts, args.output_model)

    print(f"\nSaved trained model to {Path(args.output_model).resolve()}")
    print(f"Saved confusion matrix to {Path(args.confusion_matrix).resolve()}")


if __name__ == "__main__":
    main()
