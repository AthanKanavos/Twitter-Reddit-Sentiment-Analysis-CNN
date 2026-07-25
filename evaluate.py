from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data import CLASS_NAMES, load_dataset, make_dataset, split_dataset
from src.utils import ensure_directory, load_vectorizer, save_json


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the CNN sentiment model.")
    parser.add_argument("--csv-path")
    parser.add_argument("--twitter-csv")
    parser.add_argument("--reddit-csv")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vectorizer-path", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    output_dir = ensure_directory(args.output_dir or model_path.parent)

    dataframe = load_dataset(
        csv_path=args.csv_path,
        twitter_csv=args.twitter_csv,
        reddit_csv=args.reddit_csv,
    )
    _, _, test_df = split_dataset(dataframe, seed=args.seed)

    vectorizer = load_vectorizer(args.vectorizer_path)
    test_ds = make_dataset(
        test_df["text"],
        test_df["label"],
        vectorizer,
        args.batch_size,
        False,
        args.seed,
    )

    model = tf.keras.models.load_model(model_path)
    evaluation = model.evaluate(test_ds, return_dict=True)

    probabilities = model.predict(test_ds)
    predictions = np.argmax(probabilities, axis=1)
    labels = test_df["label"].to_numpy()

    cm = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    save_json(
        {
            **{key: float(value) for key, value in evaluation.items()},
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        },
        output_dir / "evaluation.json",
    )

    plt.figure(figsize=(7, 6))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1, 2], CLASS_NAMES)
    plt.yticks([0, 1, 2], CLASS_NAMES)

    for row in range(3):
        for col in range(3):
            plt.text(col, row, str(cm[row, col]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
