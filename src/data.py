from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


TEXT_CANDIDATES = ["text", "clean_comment", "comment", "tweet", "content"]
LABEL_CANDIDATES = ["sentiment", "category", "label"]
LABEL_MAP = {-1: 0, 0: 1, 1: 2}
CLASS_NAMES = ["negative", "neutral", "positive"]


def _find_column(columns: Iterable[str], candidates: list[str]) -> str:
    lookup = {column.lower().strip(): column for column in columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    raise ValueError(
        f"Could not detect a required column. Available columns: {list(columns)}"
    )


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _load_one_csv(path: str | Path, source_name: str) -> pd.DataFrame:
    dataframe = pd.read_csv(path)

    text_column = _find_column(dataframe.columns, TEXT_CANDIDATES)
    label_column = _find_column(dataframe.columns, LABEL_CANDIDATES)

    result = dataframe[[text_column, label_column]].copy()
    result.columns = ["text", "label"]
    result["source"] = source_name
    result = result.dropna(subset=["text", "label"])

    result["label"] = pd.to_numeric(result["label"], errors="coerce")
    result = result.dropna(subset=["label"])
    result["label"] = result["label"].astype(int)

    invalid = sorted(set(result["label"]) - set(LABEL_MAP))
    if invalid:
        raise ValueError(f"Unsupported sentiment labels: {invalid}")

    result["label"] = result["label"].map(LABEL_MAP)
    result["text"] = result["text"].map(clean_text)
    result = result[result["text"].str.len() > 0]
    result = result.drop_duplicates(subset=["text", "label"])

    return result.reset_index(drop=True)


def load_dataset(
    csv_path: str | Path | None = None,
    twitter_csv: str | Path | None = None,
    reddit_csv: str | Path | None = None,
) -> pd.DataFrame:
    frames = []

    if csv_path:
        frames.append(_load_one_csv(csv_path, "combined"))
    if twitter_csv:
        frames.append(_load_one_csv(twitter_csv, "twitter"))
    if reddit_csv:
        frames.append(_load_one_csv(reddit_csv, "reddit"))

    if not frames:
        raise ValueError(
            "Provide --csv-path or at least one of --twitter-csv / --reddit-csv."
        )

    return pd.concat(frames, ignore_index=True)


def split_dataset(
    dataframe: pd.DataFrame,
    test_size: float = 0.20,
    validation_size: float = 0.10,
    seed: int = 42,
):
    train_df, test_df = train_test_split(
        dataframe,
        test_size=test_size,
        random_state=seed,
        stratify=dataframe["label"],
    )

    relative_validation_size = validation_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=relative_validation_size,
        random_state=seed,
        stratify=train_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_text_vectorizer(
    texts,
    max_tokens: int = 49957,
    sequence_length: int = 1211,
):
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize=None,
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(texts).batch(256))
    return vectorizer


def make_dataset(
    texts,
    labels,
    vectorizer,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
):
    sequences = vectorizer(tf.constant(texts)).numpy().astype("int32")
    labels = np.asarray(labels, dtype="int32")

    dataset = tf.data.Dataset.from_tensor_slices((sequences, labels))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(labels),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
