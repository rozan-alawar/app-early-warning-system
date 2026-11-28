"""
model.py - Machine learning:
  - train LogisticRegression and RandomForest
  - compare them (Accuracy / Precision / Recall / Confusion Matrix)
  - pick the winner with the highest Recall
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

from features import make_model_input


def train_and_compare(df):
    """Train LogisticRegression vs RandomForest and pick the highest Recall."""
    X = make_model_input(df)
    y = df["is_critical"]

    # Use stratify only if each class has at least 2 rows
    use_stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=use_stratify
    )

    # class_weight="balanced" helps the models notice the (usually fewer) critical reviews
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42),
    }

    rows = []
    matrices = {}
    trained = {}
    for algo_name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        rows.append({
            "Model": algo_name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
        })
        matrices[algo_name] = confusion_matrix(y_test, preds, labels=[0, 1])
        trained[algo_name] = clf

    results_df = pd.DataFrame(rows)

    # Winner = highest Recall (if equal, the higher Accuracy wins)
    results_df = results_df.sort_values(by=["Recall", "Accuracy"], ascending=False).reset_index(drop=True)
    best_name = results_df.loc[0, "Model"]
    best_model = trained[best_name]

    # Feature importance for explainability
    if hasattr(best_model, "feature_importances_"):
        importance = pd.Series(best_model.feature_importances_, index=X.columns)
    else:
        importance = pd.Series(np.abs(best_model.coef_[0]), index=X.columns)
    importance = importance.sort_values(ascending=False)

    return {
        "results": results_df,
        "matrices": matrices,
        "best_name": best_name,
        "best_model": best_model,
        "columns": X.columns.tolist(),
        "importance": importance,
        "test_size": len(y_test),
    }
