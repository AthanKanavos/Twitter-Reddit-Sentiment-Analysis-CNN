from __future__ import annotations

import argparse

import tensorflow as tf

from src.data import (
    build_text_vectorizer,
    load_dataset,
    make_dataset,
    split_dataset,
)
from src.models import build_cnn_model
from src.utils import (
    ensure_directory,
    save_history,
    save_json,
    save_vectorizer,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the CNN sentiment classifier."
    )
    parser.add_argument("--csv-path")
    parser.add_argument("--twitter-csv")
    parser.add_argument("--reddit-csv")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=49957)
    parser.add_argument("--sequence-length", type=int, default=1211)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_directory(args.output_dir)
    save_json(vars(args), output_dir / "config.json")

    dataframe = load_dataset(
        csv_path=args.csv_path,
        twitter_csv=args.twitter_csv,
        reddit_csv=args.reddit_csv,
    )
    train_df, val_df, test_df = split_dataset(dataframe, seed=args.seed)

    vectorizer = build_text_vectorizer(
        train_df["text"],
        max_tokens=args.max_tokens,
        sequence_length=args.sequence_length,
    )
    save_vectorizer(vectorizer, output_dir / "text_vectorizer.pkl")

    train_ds = make_dataset(
        train_df["text"],
        train_df["label"],
        vectorizer,
        args.batch_size,
        True,
        args.seed,
    )
    val_ds = make_dataset(
        val_df["text"],
        val_df["label"],
        vectorizer,
        args.batch_size,
        False,
        args.seed,
    )
    test_ds = make_dataset(
        test_df["text"],
        test_df["label"],
        vectorizer,
        args.batch_size,
        False,
        args.seed,
    )

    model = build_cnn_model(
        vocabulary_size=len(vectorizer.get_vocabulary()),
        sequence_length=args.sequence_length,
        learning_rate=args.learning_rate,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            output_dir / "best_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(output_dir / "training_log.csv"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    save_history(history, output_dir)

    results = model.evaluate(test_ds, return_dict=True)
    save_json(
        {key: float(value) for key, value in results.items()},
        output_dir / "test_metrics.json",
    )


if __name__ == "__main__":
    main()
