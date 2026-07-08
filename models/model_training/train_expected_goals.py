"""
Main training script for expected goals model.
Run this script to train and save the shot conversion prediction model.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_collection.fetch_shots_data import create_sample_shots_data
from src.feature_engineering.shot_features import engineer_shot_features
from src.models.expected_goals import train_expected_goals_model


def main():
    print("=" * 60)
    print("EXPECTED GOALS MODEL - Training Pipeline")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/3] Loading shot data...")
    shots = create_sample_shots_data()
    print(f"    Loaded {len(shots)} shots")
    print(f"    Goals: {shots['goal'].sum()}, No Goals: {(shots['goal']==0).sum()}")

    # Step 2: Engineer features
    print("\n[2/3] Engineering features...")
    features = engineer_shot_features(shots)
    print(f"    Created features for {len(features)} shots")
    print(f"    Feature columns: {features.shape[1]}")

    # Save features to CSV
    os.makedirs("data/processed", exist_ok=True)
    features.to_csv("data/processed/shots_features.csv", index=False)
    print(f"    Features saved to data/processed/shots_features.csv")

    # Step 3: Train model
    print("\n[3/3] Training gradient boosting model...")
    os.makedirs("models", exist_ok=True)
    model, metrics = train_expected_goals_model(features)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")

    # Feature importance
    print("\nTop 10 Important Features:")
    importance = model.get_feature_importance()
    for idx, row in importance.head(10).iterrows():
        print(f"  {row['feature']:30s} {row['importance']:.4f}")

    print("\n" + "=" * 60)
    print("Model saved to: models/expected_goals_model.pkl")
    print("=" * 60)


if __name__ == "__main__":
    main()
