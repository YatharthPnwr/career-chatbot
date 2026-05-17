"""
classifier/predictor.py
------------------------
Loads the trained Interest Classifier and provides prediction utilities.

Used by the FastAPI app to tag each student response with an interest stream
and its confidence score.
"""

import os
import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
CLF_PATH   = os.path.join("models", "interest_classifier.pkl")
LABEL_PATH = os.path.join("models", "label_map.json")


class InterestPredictor:
    """
    Wraps the trained MiniLM + Logistic Regression pipeline.

    Usage:
        predictor = InterestPredictor()
        result = predictor.predict("I love building circuits and electronics")
        # result -> {"stream": "Electrical Engineering", "confidence": 0.87, "all_scores": {...}}
    """

    def __init__(self):
        self._clf        = None
        self._embedder   = None
        self._label_map  = None
        self._loaded     = False

    def load(self):
        """Lazily load model and embedder. Called once on app startup."""
        if self._loaded:
            return

        if not os.path.exists(CLF_PATH):
            raise FileNotFoundError(
                f"Classifier not found at {CLF_PATH}. "
                "Run: python classifier/train_classifier.py"
            )

        # Load classifier and embedder name
        with open(CLF_PATH, "rb") as f:
            bundle = pickle.load(f)

        self._clf = bundle["classifier"]
        embedder_name = bundle["embedder_name"]

        # Load sentence transformer
        print(f"[Predictor] Loading embedder: {embedder_name}")
        self._embedder = SentenceTransformer(embedder_name)

        # Load label map
        with open(LABEL_PATH, "r") as f:
            raw = json.load(f)
        self._label_map = {int(k): v for k, v in raw.items()}

        self._loaded = True
        print("[Predictor] Classifier loaded successfully.")

    def predict(self, text: str) -> dict:
        """
        Predict interest stream from a student response.

        Args:
            text: Raw student response string

        Returns:
            {
                "stream": "Computer Science Engineering",
                "confidence": 0.91,
                "all_scores": {
                    "Computer Science Engineering": 0.91,
                    "Electrical Engineering": 0.04,
                    ...
                }
            }
        """
        if not self._loaded:
            self.load()

        # Embed the input text
        embedding = self._embedder.encode([text])

        # Get predicted class and probability distribution
        pred_label = int(self._clf.predict(embedding)[0])
        proba      = self._clf.predict_proba(embedding)[0]

        # Build full score dict for all streams
        all_scores = {
            self._label_map[i]: round(float(proba[i]), 4)
            for i in range(len(proba))
        }

        return {
            "stream":     self._label_map[pred_label],
            "confidence": round(float(proba[pred_label]), 4),
            "all_scores": all_scores,
        }

    def top_streams(self, accumulated_scores: dict, top_n: int = 3) -> list:
        """
        Given accumulated scores across multiple turns,
        return top N streams sorted by score.

        Used by the chatbot to build the final recommendation.
        """
        sorted_streams = sorted(
            accumulated_scores.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_streams[:top_n]


# Singleton instance — imported by the FastAPI app
predictor = InterestPredictor()
