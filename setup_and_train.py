#!/usr/bin/env python
"""
Main setup and training script for World Cup Match Outcome Predictor.

This script trains both models:
1. Match Outcome Model (Logistic Regression)
2. Expected Goals Model (Gradient Boosting)

Run with: python setup_and_train.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import ensure_directories
from src.data_collection.fetch_wcup_data import load_or_create_sample_matches
from src.data_collection.fetch_shots_data import create_sample_shots_data
from src.feature_engineering.match_features import engineer_match_features
from src.feature_engineering.shot_features import engineer_shot_features
from src.models.match_outcome import train_match_outcome_model
from src.models.expected_goals import train_expected_goals_model


def main():
    print("\n" + "=" * 70)
    print("WORLD CUP MATCH OUTCOME PREDICTOR - SETUP & TRAINING")
    print("=" * 70)

    # Step 0: Ensure directories exist
    print("\n[0/4] Setting up directory structure...")
    ensure_directories()
    print("    [OK] Directories created")

    # ========================================================================
    # MATCH OUTCOME MODEL
    # ========================================================================

    print("\n" + "-" * 70)
    print("PHASE 1: MATCH OUTCOME MODEL")
    print("-" * 70)

    print("\n[1a/4] Loading World Cup match data...")
    matches = load_or_create_sample_matches()
    print(f"    [OK] Loaded {len(matches)} matches")

    print("\n[1b/4] Engineering match features...")
    match_features = engineer_match_features(matches)
    print(f"    [OK] Created features for {len(match_features)} matches")

    # Save features
    match_features.to_csv("data/processed/matches_features.csv", index=False)
    print(f"    [OK] Saved to data/processed/matches_features.csv")

    print("\n[1c/4] Training Match Outcome Model (Logistic Regression)...")
    match_model, match_metrics = train_match_outcome_model(match_features)

    print("\n    Match Model Results:")
    print(f"    - Accuracy:  {match_metrics['accuracy']:.4f}")
    print(f"    - Precision: {match_metrics['precision']:.4f}")
    print(f"    - Recall:    {match_metrics['recall']:.4f}")
    print(f"    - F1 Score:  {match_metrics['f1']:.4f}")

    # ========================================================================
    # EXPECTED GOALS MODEL
    # ========================================================================

    print("\n" + "-" * 70)
    print("PHASE 2: EXPECTED GOALS MODEL")
    print("-" * 70)

    print("\n[2a/4] Loading shot data...")
    shots = create_sample_shots_data()
    print(f"    [OK] Loaded {len(shots)} shots")
    print(f"    [OK] Goals: {shots['goal'].sum()}, No-goals: {(shots['goal']==0).sum()}")

    print("\n[2b/4] Engineering shot features...")
    shot_features = engineer_shot_features(shots)
    print(f"    [OK] Created {shot_features.shape[1]} features for {len(shot_features)} shots")

    # Save features
    shot_features.to_csv("data/processed/shots_features.csv", index=False)
    print(f"    [OK] Saved to data/processed/shots_features.csv")

    print("\n[2c/4] Training Expected Goals Model (Gradient Boosting)...")
    xg_model, xg_metrics = train_expected_goals_model(shot_features)

    print("\n    Expected Goals Model Results:")
    print(f"    - ROC-AUC:   {xg_metrics['roc_auc']:.4f}")
    print(f"    - Precision: {xg_metrics['precision']:.4f}")
    print(f"    - Recall:    {xg_metrics['recall']:.4f}")
    print(f"    - F1 Score:  {xg_metrics['f1']:.4f}")

    # Feature importance
    importance = xg_model.get_feature_importance()
    print("\n    Top 5 Important Features:")
    for idx, row in importance.head(5).iterrows():
        print(f"    - {row['feature']:30s} {row['importance']:.4f}")

    # ========================================================================
    # SUMMARY
    # ========================================================================

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE [OK]")
    print("=" * 70)

    print("\nModels saved:")
    print("  1. models/match_outcome_model.pkl")
    print("  2. models/expected_goals_model.pkl")

    print("\nNext steps:")
    print("  1. Run the dashboard: streamlit run dashboard/app.py")
    print("  2. Open http://localhost:8501 in your browser")
    print("  3. Make predictions for World Cup matches!")

    print("\nData files:")
    print("  - data/processed/matches_features.csv")
    print("  - data/processed/shots_features.csv")

    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] Error during setup: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
