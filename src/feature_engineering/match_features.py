import pandas as pd
import numpy as np
from src.data_collection.elo_calculator import EloCalculator


def engineer_match_features(matches_df, window_size=5, lookback_matches=10):
    """
    Engineer features for match outcome prediction.

    Args:
        matches_df: DataFrame with columns [date, home_team, away_team, home_goals, away_goals, result]
        window_size: Number of recent matches to calculate form from
        lookback_matches: Number of recent matches to calculate average goals from

    Returns:
        DataFrame with engineered features
    """
    # Make a copy to avoid modifying original
    df = matches_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Calculate Elo ratings
    elo_calc = EloCalculator()
    df = elo_calc.process_matches(df)

    # Initialize feature columns
    df["home_recent_form"] = 0.0
    df["away_recent_form"] = 0.0
    df["home_goals_avg"] = 0.0
    df["away_goals_avg"] = 0.0
    df["home_advantage"] = 1

    # Calculate team statistics for each match
    team_stats = {team: {"wins": 0, "draws": 0, "losses": 0, "goals_for": 0, "goals_against": 0} for team in set(
        list(df["home_team"].unique()) + list(df["away_team"].unique())
    )}

    team_match_history = {team: [] for team in team_stats.keys()}

    for idx, row in df.iterrows():
        home_team = row["home_team"]
        away_team = row["away_team"]
        home_goals = row["home_goals"]
        away_goals = row["away_goals"]
        result = row["result"]  # 2=home win, 1=draw, 0=away win

        # Calculate recent form (win % in last N matches)
        home_history = team_match_history[home_team][-window_size:]
        away_history = team_match_history[away_team][-window_size:]

        if len(home_history) > 0:
            home_wins = sum(1 for r in home_history if r == 2)
            df.loc[idx, "home_recent_form"] = home_wins / len(home_history)
        else:
            df.loc[idx, "home_recent_form"] = 0.5  # Default to 0.5 if no history

        if len(away_history) > 0:
            away_wins = sum(1 for r in away_history if r == 0)
            df.loc[idx, "away_recent_form"] = away_wins / len(away_history)
        else:
            df.loc[idx, "away_recent_form"] = 0.5

        # Calculate average goals scored (last N matches)
        home_goals_history = team_match_history[home_team][-lookback_matches:]
        away_goals_history = team_match_history[away_team][-lookback_matches:]

        if len(home_goals_history) > 0:
            df.loc[idx, "home_goals_avg"] = np.mean(home_goals_history)
        else:
            df.loc[idx, "home_goals_avg"] = 0.0

        if len(away_goals_history) > 0:
            df.loc[idx, "away_goals_avg"] = np.mean(away_goals_history)
        else:
            df.loc[idx, "away_goals_avg"] = 0.0

        # Update team history AFTER calculating features
        team_match_history[home_team].append(result)
        team_match_history[away_team].append(3 - result)  # Invert result for away team

    # Calculate Elo difference
    df["elo_diff"] = df["home_elo"] - df["away_elo"]

    # Select final features
    feature_cols = [
        "date",
        "home_team",
        "away_team",
        "home_elo",
        "away_elo",
        "elo_diff",
        "home_recent_form",
        "away_recent_form",
        "home_goals_avg",
        "away_goals_avg",
        "home_advantage",
        "result",
    ]

    df = df[[col for col in feature_cols if col in df.columns]]

    return df


def prepare_training_data(features_df, test_size=0.2):
    """
    Prepare training and test sets.

    Args:
        features_df: DataFrame with engineered features
        test_size: Proportion of data for testing

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split

    # Select feature columns (exclude date, team names, and target)
    feature_cols = [
        "home_elo",
        "away_elo",
        "elo_diff",
        "home_recent_form",
        "away_recent_form",
        "home_goals_avg",
        "away_goals_avg",
        "home_advantage",
    ]

    X = features_df[feature_cols]
    y = features_df["result"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Example usage
    from src.data_collection.fetch_wcup_data import load_or_create_sample_matches

    matches = load_or_create_sample_matches()
    features = engineer_match_features(matches)
    print("Engineered features:")
    print(features.head())
    print("\nFeature statistics:")
    print(features.describe())

    X_train, X_test, y_train, y_test = prepare_training_data(features)
    print(f"\nTraining set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
