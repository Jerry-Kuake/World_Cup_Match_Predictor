"""
Main training script for match outcome model.
Run this script to train and save the match outcome prediction model.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_collection.fetch_wcup_data import load_or_create_sample_matches
from src.feature_engineering.match_features import engineer_match_features
from src.models.match_outcome import train_match_outcome_model


def main():
    print("=" * 60)
    print("MATCH OUTCOME MODEL - Training Pipeline")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/3] Loading World Cup match data...")
    matches = load_or_create_sample_matches()
    print(f"    Loaded {len(matches)} matches")

    # Step 2: Engineer features
    print("\n[2/3] Engineering features...")
    features = engineer_match_features(matches)
    print(f"    Created features for {len(features)} matches")
    print(f"    Feature columns: {features.shape[1]}")

    # Save features to CSV
    os.makedirs("data/processed", exist_ok=True)
    features.to_csv("data/processed/matches_features.csv", index=False)
    print(f"    Features saved to data/processed/matches_features.csv")

    # Step 3: Train model
    print("\n[3/3] Training logistic regression model...")
    os.makedirs("models", exist_ok=True)
    model, metrics = train_match_outcome_model(features)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")

    print("\n" + "=" * 60)
    print("Model saved to: models/match_outcome_model.pkl")
    print("=" * 60)


if __name__ == "__main__":
    main()
