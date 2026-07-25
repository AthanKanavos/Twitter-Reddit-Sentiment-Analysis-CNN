from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf

from src.data import CLASS_NAMES, clean_text
from src.utils import load_vectorizer


def parse_args():
    parser = argparse.ArgumentParser(description="Predict sentiment for one text.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vectorizer-path", required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    vectorizer = load_vectorizer(args.vectorizer_path)
    model = tf.keras.models.load_model(args.model_path)

    cleaned = clean_text(args.text)
    sequence = vectorizer(tf.constant([cleaned])).numpy().astype("int32")
    probabilities = model.predict(sequence, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    print(f"Predicted sentiment: {CLASS_NAMES[predicted_index]}")
    print(f"Confidence: {probabilities[predicted_index]:.4f}")


if __name__ == "__main__":
    main()
