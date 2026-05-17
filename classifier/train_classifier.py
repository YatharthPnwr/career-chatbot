"""
train_classifier.py
--------------------
Trains an Interest Classifier on top of MiniLM sentence embeddings.

Pipeline:
  1. Load dataset/career_dataset.csv
  2. Generate sentence embeddings using all-MiniLM-L6-v2
  3. Train a Logistic Regression classifier on embeddings
  4. Evaluate and print accuracy, classification report, confusion matrix
  5. Save the trained classifier to models/interest_classifier.pkl
  6. Save the label map to models/label_map.json

Run: python classifier/train_classifier.py
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATASET_PATH = "dataset/career_dataset.csv"
MODEL_DIR    = "models"
CLF_PATH     = os.path.join(MODEL_DIR, "interest_classifier.pkl")
LABEL_PATH   = os.path.join(MODEL_DIR, "label_map.json")

# ---------------------------------------------------------------------------
# Label map (must match generate_dataset.py)
# ---------------------------------------------------------------------------
LABEL_MAP = {
    0: "Civil Engineering",
    1: "Mechanical Engineering",
    2: "Electrical Engineering",
    3: "Computer Science Engineering",
    4: "Biology",
    5: "Chemistry",
    6: "Physics",
    7: "Management (BBA/MBA)",
}


def load_data(path):
    """Load and validate the CSV dataset."""
    if not os.path.exists(path):
        print(f"[Error] Dataset not found at {path}.")
        print("[Info] Run: python dataset/generate_dataset.py first.")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"[Data] Loaded {len(df)} samples.")
    print(f"[Data] Class distribution:\n{df['stream'].value_counts().to_string()}\n")
    return df["text"].tolist(), df["label"].tolist()


def embed(texts, model_name="all-MiniLM-L6-v2"):
    """
    Generate sentence embeddings using MiniLM.
    MiniLM produces 384-dim dense vectors — fast and accurate for short text.
    """
    print(f"[Embed] Loading sentence transformer: {model_name}")
    embedder = SentenceTransformer(model_name)
    print(f"[Embed] Generating embeddings for {len(texts)} sentences ...")
    embeddings = embedder.encode(texts, show_progress_bar=True, batch_size=64)
    print(f"[Embed] Embedding shape: {embeddings.shape}\n")
    return embeddings, embedder


def train(X_train, y_train):
    """
    Train Logistic Regression on MiniLM embeddings.
    Why Logistic Regression:
      - MiniLM embeddings are already rich semantic features
      - LR is fast, interpretable, and performs well on top of good embeddings
      - Avoids overfitting on small synthetic datasets
    """
    print("[Train] Fitting Logistic Regression classifier ...")
    clf = LogisticRegression(
        max_iter=1000,
        C=1.0,             # regularization strength
        solver="lbfgs",
        random_state=42,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate(clf, X_train, y_train, X_test, y_test):
    """Print accuracy, cross-val score, classification report, and confusion matrix."""
    y_pred = clf.predict(X_test)

    test_acc = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, clf.predict(X_train))

    print("=" * 60)
    print("              CLASSIFIER EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Train Accuracy : {train_acc * 100:.2f}%")
    print(f"  Test  Accuracy : {test_acc * 100:.2f}%")
    print("=" * 60)

    # 5-fold cross validation on training set
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"\n  5-Fold Cross-Val Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
    print(f"  CV Scores: {[f'{s*100:.1f}%' for s in cv_scores]}")

    # Per-class report
    target_names = [LABEL_MAP[i] for i in sorted(LABEL_MAP.keys())]
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("--- Confusion Matrix (rows=actual, cols=predicted) ---")
    header = "  ".join([f"{n[:4]:>4}" for n in target_names])
    print(f"{'':20}  {header}")
    for i, row in enumerate(cm):
        row_str = "  ".join([f"{v:>4}" for v in row])
        print(f"  {target_names[i][:18]:20}  {row_str}")
    print()


def save(clf, embedder, label_map):
    """Save classifier and label map to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save classifier + embedder together in one pickle for easy loading
    with open(CLF_PATH, "wb") as f:
        pickle.dump({"classifier": clf, "embedder_name": embedder}, f)

    with open(LABEL_PATH, "w") as f:
        json.dump({str(k): v for k, v in label_map.items()}, f, indent=2)

    print(f"[Save] Classifier saved to: {CLF_PATH}")
    print(f"[Save] Label map saved to:  {LABEL_PATH}")


def main():
    print("\n========== CAREER INTEREST CLASSIFIER TRAINING ==========\n")

    # 1. Load data
    texts, labels = load_data(DATASET_PATH)

    # 2. Generate embeddings
    embeddings, embedder = embed(texts)

    # 3. Train/test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"[Split] Train: {len(X_train)} | Test: {len(X_test)}\n")

    # 4. Train
    clf = train(X_train, y_train)

    # 5. Evaluate
    evaluate(clf, X_train, y_train, X_test, y_test)

    # 6. Save
    save(clf, "all-MiniLM-L6-v2", LABEL_MAP)

    print("\n[Done] Training complete. Run the app with: uvicorn app.main:app --reload\n")


if __name__ == "__main__":
    main()
