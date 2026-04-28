"""
models/predictor.py — ML Match Winner Predictor for Cricket AI System

Uses scikit-learn RandomForestClassifier with label encoding.
Features: team1, team2, venue, toss_winner, toss_decision
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loader import load_matches

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "match_predictor.pkl")
ENCODERS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_encoders.pkl")


class MatchPredictor:
    """
    Random Forest model to predict match winner given:
    team1, team2, venue, toss_winner, toss_decision
    """

    FEATURE_COLS = ["team1", "team2", "venue", "toss_winner", "toss_decision"]
    TARGET_COL = "winner"

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.encoders = {col: LabelEncoder() for col in self.FEATURE_COLS + [self.TARGET_COL]}
        self.is_trained = False
        self._classes = []

    # ─── Training ──────────────────────────────────────────────────────────────

    def train(self, force_retrain: bool = False) -> float:
        """
        Train the model on match data.
        Returns accuracy score (0–1).
        Loads saved model if exists (unless force_retrain=True).
        """
        if not force_retrain and os.path.exists(MODEL_PATH):
            self._load()
            return -1  # loaded from disk

        df = load_matches()
        df = df.dropna(subset=self.FEATURE_COLS + [self.TARGET_COL])

        # Fit label encoders on all known values
        all_teams = list(set(
            df["team1"].tolist() + df["team2"].tolist() +
            df["winner"].tolist() + df["toss_winner"].tolist()
        ))
        for col in ["team1", "team2", "winner", "toss_winner"]:
            self.encoders[col].fit(all_teams)

        self.encoders["venue"].fit(df["venue"])
        self.encoders["toss_decision"].fit(df["toss_decision"])

        # Encode features
        X = pd.DataFrame()
        for col in self.FEATURE_COLS:
            X[col] = self.encoders[col].transform(df[col])

        y = self.encoders[self.TARGET_COL].transform(df[self.TARGET_COL])
        self._classes = self.encoders[self.TARGET_COL].classes_

        # Split and train
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        self.is_trained = True

        # Save model
        self._save()

        print(f"✅ Model trained. Accuracy: {accuracy * 100:.1f}%")
        return accuracy

    # ─── Prediction ────────────────────────────────────────────────────────────

    def predict(
        self,
        team1: str,
        team2: str,
        venue: str,
        toss_winner: str,
        toss_decision: str
    ) -> dict:
        """
        Predict likely winner for a new match.
        Returns: {
            "predicted_winner": str,
            "confidence": float,
            "probabilities": {team: prob, ...}
        }
        """
        if not self.is_trained:
            self.train()

        try:
            features = []
            input_map = {
                "team1": team1,
                "team2": team2,
                "venue": venue,
                "toss_winner": toss_winner,
                "toss_decision": toss_decision
            }
            for col in self.FEATURE_COLS:
                val = input_map[col]
                enc = self.encoders[col]
                if val not in enc.classes_:
                    # Unseen label — use closest or default mapping
                    return {
                        "predicted_winner": team1,
                        "confidence": 0.5,
                        "probabilities": {team1: 0.5, team2: 0.5},
                        "note": f"Unknown value '{val}' for '{col}'. Using fallback."
                    }
                features.append(enc.transform([val])[0])

            X = np.array(features).reshape(1, -1)
            proba = self.model.predict_proba(X)[0]
            pred_class_idx = np.argmax(proba)
            pred_winner = self.encoders[self.TARGET_COL].inverse_transform([pred_class_idx])[0]
            confidence = float(proba[pred_class_idx])

            # Build probability dict for team1 and team2 only
            prob_dict = {}
            for team in [team1, team2]:
                if team in self.encoders[self.TARGET_COL].classes_:
                    idx = list(self.encoders[self.TARGET_COL].classes_).index(team)
                    if idx < len(proba):
                        prob_dict[team] = round(float(proba[idx]), 3)
                    else:
                        prob_dict[team] = 0.0
                else:
                    prob_dict[team] = 0.0

            return {
                "predicted_winner": pred_winner,
                "confidence": round(confidence * 100, 1),
                "win_probabilities": prob_dict,
                "match_info": {
                    "team1": team1,
                    "team2": team2,
                    "venue": venue,
                    "toss_winner": toss_winner,
                    "toss_decision": toss_decision
                }
            }

        except Exception as e:
            return {
                "predicted_winner": "Unknown",
                "confidence": 0.0,
                "error": str(e)
            }

    # ─── Persistence ───────────────────────────────────────────────────────────

    def _save(self):
        """Save model and encoders to disk."""
        joblib.dump(self.model, MODEL_PATH)
        joblib.dump(self.encoders, ENCODERS_PATH)
        print(f"💾 Model saved to {MODEL_PATH}")

    def _load(self):
        """Load model and encoders from disk."""
        self.model = joblib.load(MODEL_PATH)
        self.encoders = joblib.load(ENCODERS_PATH)
        self._classes = self.encoders[self.TARGET_COL].classes_
        self.is_trained = True
        print(f"📂 Model loaded from {MODEL_PATH}")

    # ─── Feature Importance ────────────────────────────────────────────────────

    def feature_importance(self) -> dict:
        """Return feature importance scores."""
        if not self.is_trained:
            return {}
        importance = self.model.feature_importances_
        return {col: round(float(imp), 4) for col, imp in zip(self.FEATURE_COLS, importance)}


if __name__ == "__main__":
    predictor = MatchPredictor()
    acc = predictor.train(force_retrain=True)
    if acc > 0:
        print(f"Training accuracy: {acc * 100:.1f}%")

    # Test predictions
    test_cases = [
        ("India", "Australia", "Wankhede Stadium Mumbai", "India", "bat"),
        ("England", "Pakistan", "Lords Cricket Ground London", "Pakistan", "field"),
        ("India", "England", "Eden Gardens Kolkata", "India", "bat"),
    ]

    print("\n=== Predictions ===")
    for team1, team2, venue, toss_winner, toss_decision in test_cases:
        result = predictor.predict(team1, team2, venue, toss_winner, toss_decision)
        print(f"{team1} vs {team2} → Predicted Winner: {result['predicted_winner']} (Confidence: {result['confidence']}%)")

    print("\n=== Feature Importance ===")
    for feature, score in predictor.feature_importance().items():
        print(f"  {feature}: {score}")
