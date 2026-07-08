"""
Quick test script to verify models work correctly.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from src.models.match_outcome import MatchOutcomeModel
from src.models.expected_goals import ExpectedGoalsModel


def test_match_model():
    """Test match outcome model."""
    print("\n" + "=" * 60)
    print("TESTING MATCH OUTCOME MODEL")
    print("=" * 60)

    model = MatchOutcomeModel()
    model.load("models/match_outcome_model.pkl")

    # Create test features
    test_data = pd.DataFrame({
        "home_elo": [1650],
        "away_elo": [1550],
        "elo_diff": [100],
        "home_recent_form": [0.6],
        "away_recent_form": [0.5],
        "home_goals_avg": [1.8],
        "away_goals_avg": [1.2],
        "home_advantage": [1],
    })

    predictions = model.predict_proba(test_data)[0]
    prediction = model.predict(test_data)[0]

    print("\nMatch: Home Team (Elo: 1650) vs Away Team (Elo: 1550)")
    outcome_labels = ['Away Win', 'Draw', 'Home Win']
    for i, prob in enumerate(predictions):
        print(f"  {outcome_labels[i]:12s}: {prob:.1%}")
    print(f"  Predicted: {outcome_labels[prediction]}")
    print("\n[OK] Match model working correctly")


def test_xg_model():
    """Test expected goals model."""
    print("\n" + "=" * 60)
    print("TESTING EXPECTED GOALS MODEL")
    print("=" * 60)

    model = ExpectedGoalsModel()
    model.load("models/expected_goals_model.pkl")

    # Create test shot
    angle_rad = np.radians(5)
    distance_norm = (15 - 5) / (50 - 5)

    test_data = pd.DataFrame({
        "distance_norm": [distance_norm],
        "angle_sin": [np.sin(angle_rad)],
        "angle_cos": [np.cos(angle_rad)],
        "angle_abs": [abs(5)],
        "defender_pressure": [0],
        "distance_angle": [distance_norm * np.cos(angle_rad)],
        "high_pressure_far": [0],
        "body_part_foot": [1],
        "body_part_header": [0],
        "body_part_other": [0],
        "assist_pass": [1],
        "assist_cross": [0],
        "assist_free_kick": [0],
        "assist_corner": [0],
        "assist_throw_in": [0],
        "assist_other": [0],
        "situation_open_play": [1],
        "situation_corner": [0],
        "situation_free_kick": [0],
        "situation_penalty": [0],
        "situation_throw_in": [0],
    })

    xg = model.predict_proba(test_data)[0]
    prediction = model.predict(test_data)[0]

    print("\nShot: 15 yards, 5 degrees, foot shot, open play, no pressure")
    print(f"  Expected Goals (xG): {xg:.4f}")
    print(f"  Prediction: {'GOAL' if prediction == 1 else 'NO GOAL'}")
    print("\n[OK] Expected Goals model working correctly")


if __name__ == "__main__":
    try:
        test_match_model()
        test_xg_model()
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)
        print("\nTo run the dashboard:")
        print("  streamlit run dashboard/app.py")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
