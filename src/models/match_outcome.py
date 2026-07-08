import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MatchOutcomeModel:
    """Logistic regression model for predicting match outcomes."""

    def __init__(self):
        self.model = LogisticRegression(multi_class="multinomial", max_iter=1000, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_cols = None

    def train(self, X_train, y_train):
        """
        Train the logistic regression model.

        Args:
            X_train: Training features
            y_train: Training targets (0=away win, 1=draw, 2=home win)
        """
        logger.info("Training Match Outcome Model...")

        # Standardize features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        self.feature_cols = X_train.columns.tolist()

        logger.info("Model training complete")

    def _prepare_features(self, X):
        """Scale features, aligning columns to the training order when possible."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        if self.feature_cols is not None and isinstance(X, pd.DataFrame):
            X = X.reindex(columns=self.feature_cols)

        return self.scaler.transform(X)

    def predict(self, X):
        """Predict match outcomes."""
        return self.model.predict(self._prepare_features(X))

    def predict_proba(self, X):
        """Get prediction probabilities."""
        return self.model.predict_proba(self._prepare_features(X))

    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set.

        Args:
            X_test: Test features
            y_test: Test targets

        Returns:
            Dict with evaluation metrics
        """
        y_pred = self.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred, zero_division=0),
        }

        logger.info("Model Evaluation Results:")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1']:.4f}")

        return metrics

    def save(self, filepath):
        """Save model to disk."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        import os

        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler, "feature_cols": self.feature_cols}, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath):
        """Load model from disk."""
        data = joblib.load(filepath)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.feature_cols = data["feature_cols"]
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")


def train_match_outcome_model(features_df, model_path="models/match_outcome_model.pkl"):
    """
    Main training function for match outcome model.

    Args:
        features_df: DataFrame with engineered features
        model_path: Path to save trained model
    """
    from src.feature_engineering.match_features import prepare_training_data

    # Prepare data
    X_train, X_test, y_train, y_test = prepare_training_data(features_df)

    # Train model
    model = MatchOutcomeModel()
    model.train(X_train, y_train)

    # Evaluate
    metrics = model.evaluate(X_test, y_test)

    # Save
    model.save(model_path)

    return model, metrics


if __name__ == "__main__":
    from src.data_collection.fetch_wcup_data import load_or_create_sample_matches
    from src.feature_engineering.match_features import engineer_match_features

    # Load data
    matches = load_or_create_sample_matches()

    # Engineer features
    features = engineer_match_features(matches)

    # Train model
    model, metrics = train_match_outcome_model(features)

    print("\nEvaluation Metrics:")
    print(metrics["classification_report"])
    print("\nModel saved to models/match_outcome_model.pkl")
