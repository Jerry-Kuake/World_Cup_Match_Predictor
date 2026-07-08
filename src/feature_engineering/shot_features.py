import pandas as pd
import numpy as np


def engineer_shot_features(shots_df):
    """
    Engineer features for expected goals (xG) prediction.

    Args:
        shots_df: DataFrame with columns [distance, angle, body_part, assist_type,
                  defender_pressure, game_situation, goal]

    Returns:
        DataFrame with engineered features
    """
    df = shots_df.copy()

    # Distance normalization (convert to 0-1 range)
    df["distance_norm"] = (df["distance"] - df["distance"].min()) / (
        df["distance"].max() - df["distance"].min()
    )

    # Angle features (convert to sin/cos for circularity)
    df["angle_rad"] = np.radians(df["angle"])
    df["angle_sin"] = np.sin(df["angle_rad"])
    df["angle_cos"] = np.cos(df["angle_rad"])
    df["angle_abs"] = np.abs(df["angle"])  # Distance from center

    # One-hot encode body part
    body_part_dummies = pd.get_dummies(df["body_part"], prefix="body_part")
    df = pd.concat([df, body_part_dummies], axis=1)
    df = df.drop("body_part", axis=1)

    # One-hot encode assist type
    assist_dummies = pd.get_dummies(df["assist_type"], prefix="assist")
    df = pd.concat([df, assist_dummies], axis=1)
    df = df.drop("assist_type", axis=1)

    # One-hot encode game situation
    situation_dummies = pd.get_dummies(df["game_situation"], prefix="situation")
    df = pd.concat([df, situation_dummies], axis=1)
    df = df.drop("game_situation", axis=1)

    # Defender pressure (already binary, but ensure it is)
    df["defender_pressure"] = df["defender_pressure"].astype(int)

    # Interaction features
    df["distance_angle"] = df["distance_norm"] * df["angle_cos"]  # Closer + central = more likely
    df["high_pressure_far"] = df["defender_pressure"] * df["distance_norm"]

    # Select final features for modeling
    base_features = [
        "distance_norm",
        "angle_sin",
        "angle_cos",
        "angle_abs",
        "defender_pressure",
        "distance_angle",
        "high_pressure_far",
    ]

    # Get all one-hot encoded columns
    onehot_cols = [col for col in df.columns if col.startswith(("body_part_", "assist_", "situation_"))]

    feature_cols = base_features + onehot_cols

    # Ensure all features exist
    feature_cols = [col for col in feature_cols if col in df.columns]

    # Add target
    df_features = df[feature_cols + ["goal"]].copy()

    # Handle missing values
    df_features = df_features.fillna(0)

    return df_features


def prepare_shot_training_data(features_df, test_size=0.2):
    """
    Prepare training and test sets for xG model.

    Args:
        features_df: DataFrame with engineered shot features
        test_size: Proportion of data for testing

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split

    # Select all columns except target
    feature_cols = [col for col in features_df.columns if col != "goal"]

    X = features_df[feature_cols]
    y = features_df["goal"]

    # Train/test split (stratified to maintain goal/no-goal ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Example usage
    from src.data_collection.fetch_shots_data import create_sample_shots_data

    shots = create_sample_shots_data()
    features = engineer_shot_features(shots)

    print("Engineered shot features:")
    print(features.head())
    print(f"\nShape: {features.shape}")
    print("\nFeature columns:")
    print(features.columns.tolist())
    print("\nGoal distribution:")
    print(features["goal"].value_counts())

    X_train, X_test, y_train, y_test = prepare_shot_training_data(features)
    print(f"\nTraining set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Feature count: {X_train.shape[1]}")
