"""
features.py - Data cleaning and feature engineering:
  - clean the review text
  - build the numeric features + the target (is_critical)
  - prepare the model input (one-hot encoding of app_name)
"""

import re

import pandas as pd

from config import CRITICAL_WORDS, FEATURE_COLUMNS


def clean_text(text):
    """Lowercase, remove links, and remove extra spaces."""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)   # remove URLs
    text = re.sub(r"\s+", " ", text)       # many spaces -> one space
    return text.strip()


def count_critical_words(text):
    """How many critical words appear in the comment."""
    total = 0
    for word in CRITICAL_WORDS:
        if word in text:
            total += 1
    return total


def build_features(df):
    """Clean the merged table and engineer the numeric features + target."""
    df = df.copy()

    # 1) Cleaning
    df = df.drop_duplicates(subset="reviewId")
    df["content"] = df["content"].fillna("")
    df["clean_content"] = df["content"].apply(clean_text)
    df = df[df["clean_content"] != ""]          # drop reviews with no text
    df = df.dropna(subset=["score"])

    # 2) Feature engineering
    df["comment_length"] = df["clean_content"].str.len()
    df["exclamation_count"] = df["content"].str.count("!")
    df["thumbs_up"] = df["thumbsUpCount"].fillna(0).astype(int)
    df["critical_words_count"] = df["clean_content"].apply(count_critical_words)
    df["at"] = pd.to_datetime(df["at"])
    df["hour"] = df["at"].dt.hour

    # 3) Target: 1 = critical complaint (rating 1 or 2 stars)
    df["is_critical"] = (df["score"] <= 2).astype(int)

    columns_order = ["app_name", "reviewId", "score", "content", "clean_content", "at"]
    columns_order = columns_order + FEATURE_COLUMNS + ["is_critical"]
    return df[columns_order].reset_index(drop=True)


def make_model_input(df, model_columns=None):
    """Numeric features + one-hot encoded app_name (same idea as get_dummies in class)."""
    X = df[FEATURE_COLUMNS + ["app_name"]]
    X = pd.get_dummies(X, columns=["app_name"], dtype=int)
    if model_columns is not None:
        # Make sure a single new comment has exactly the same columns as training
        X = X.reindex(columns=model_columns, fill_value=0)
    return X
