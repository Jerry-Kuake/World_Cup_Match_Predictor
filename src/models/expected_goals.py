import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.ensemble import GradientBoostingClassifier
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExpectedGoalsModel:
    """Gradient boosting model for predicting shot conversion (Expected Goals)."""

    def __init__(self, random_state=42):
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            random_state=random_state,
        )
        self.is_trained = False
        self.feature_cols = None

    def train(self, X_train, y_train, eval_set=None):
        """
        Train the gradient boosting model.

        Args:
            X_train: Training features
            y_train: Training targets (0=no goal, 1=goal)
            eval_set: Optional evaluation set (ignored for sklearn)
        """
        logger.info("Training Expected Goals Model...")

        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.feature_cols = X_train.columns.tolist()

        logger.info("Model training complete")

    def predict(self, X):
        """Predict goal (0 or 1)."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        return self.model.predict(X)

    def predict_proba(self, X):
        """Get predicted probability of goal."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        return self.model.predict_proba(X)[:, 1]  # Probability of goal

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
        y_pred_proba = self.predict_proba(X_test)

        metrics = {
            "roc_auc": roc_auc_score(y_test, y_pred_proba),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "predictions": y_pred,
            "probabilities": y_pred_proba,
        }

        logger.info("Model Evaluation Results:")
        logger.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1']:.4f}")

        return metrics

    def get_feature_importance(self):
        """Get feature importance from the model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")

        importance_df = pd.DataFrame(
            {
                "feature": self.feature_cols,
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

        return importance_df

    def save(self, filepath):
        """Save model to disk."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        joblib.dump({"model": self.model, "feature_cols": self.feature_cols}, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath):
        """Load model from disk."""
        data = joblib.load(filepath)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")


def train_expected_goals_model(features_df, model_path="models/expected_goals_model.pkl"):
    """
    Main training function for expected goals model.

    Args:
        features_df: DataFrame with engineered shot features
        model_path: Path to save trained model
    """
    from src.feature_engineering.shot_features import prepare_shot_training_data

    # Prepare data
    X_train, X_test, y_train, y_test = prepare_shot_training_data(features_df)

    # Train model
    model = ExpectedGoalsModel()
    model.train(X_train, y_train, eval_set=[(X_test, y_test)])

    # Evaluate
    metrics = model.evaluate(X_test, y_test)

    # Show feature importance
    importance = model.get_feature_importance()
    logger.info("\nTop 10 Important Features:")
    logger.info(importance.head(10).to_string())

    # Save
    model.save(model_path)

    return model, metrics


if __name__ == "__main__":
    from src.data_collection.fetch_shots_data import create_sample_shots_data
    from src.feature_engineering.shot_features import engineer_shot_features

    # Load data
    shots = create_sample_shots_data()

    # Engineer features
    features = engineer_shot_features(shots)

    # Train model
    model, metrics = train_expected_goals_model(features)

    print("\nEvaluation Metrics:")
    for key, value in metrics.items():
        if key not in ["predictions", "probabilities"]:
            print(f"{key}: {value:.4f}")

    print("\nModel saved to models/expected_goals_model.pkl")
