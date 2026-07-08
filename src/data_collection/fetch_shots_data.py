import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fetch_shots_from_fbref():
    """
    Fetch shot data from fbref using soccer-data package.

    This would require: pip install soccer-data

    Returns a DataFrame with shot-level data from 2018 and 2022 World Cups.
    """
    try:
        import soccerdata as sd

        logger.info("Fetching shot data from fbref...")

        # Initialize fbref
        fbref = sd.FBRef(leagues="WC", seasons=[2018, 2022])

        # Get shots data
        shots = fbref.read_team_season_stats(stat_type="shooting")
        logger.info(f"Fetched {len(shots)} shot records")

        return shots
    except ImportError:
        logger.warning("soccer-data not installed. Using sample data instead.")
        return None
    except Exception as e:
        logger.error(f"Failed to fetch shots data: {e}")
        return None


def create_sample_shots_data():
    """
    Create sample shot-level data for testing.

    Features:
    - distance: Distance from goal (yards)
    - angle: Angle to goal (degrees)
    - body_part: foot, header, other
    - assist_type: pass, cross, free_kick, corner, throw_in, other
    - defender_pressure: boolean
    - game_situation: open_play, corner, free_kick, penalty, throw_in
    - goal: binary target (1=goal, 0=no goal)
    """
    np.random.seed(42)

    n_shots = 500

    # Create realistic shot distributions
    distances = np.random.gamma(shape=2, scale=8, size=n_shots)  # Mostly closer shots
    distances = np.clip(distances, 5, 50)  # Realistic range (yards)

    angles = np.random.uniform(-45, 45, n_shots)  # Center favored

    body_parts = np.random.choice(
        ["foot", "header", "other"], size=n_shots, p=[0.7, 0.25, 0.05]
    )

    assist_types = np.random.choice(
        ["pass", "cross", "free_kick", "corner", "throw_in", "other"],
        size=n_shots,
        p=[0.4, 0.25, 0.1, 0.15, 0.05, 0.05],
    )

    defender_pressure = np.random.choice([0, 1], size=n_shots, p=[0.4, 0.6])

    game_situations = np.random.choice(
        ["open_play", "corner", "free_kick", "penalty", "throw_in"],
        size=n_shots,
        p=[0.6, 0.15, 0.1, 0.05, 0.1],
    )

    # Goal likelihood depends on distance and angle
    # Closer shots and center shots are more likely to be goals
    goal_probs = 0.05 / (1 + 0.1 * distances) * (1 + 0.5 * np.cos(np.radians(angles)))
    goals = np.random.binomial(1, goal_probs)

    df = pd.DataFrame(
        {
            "distance": distances,
            "angle": angles,
            "body_part": body_parts,
            "assist_type": assist_types,
            "defender_pressure": defender_pressure,
            "game_situation": game_situations,
            "goal": goals,
        }
    )

    return df


def fetch_shots_data(save_dir="data/raw"):
    """
    Main function to fetch and save shots data.

    Tries real fbref first, falls back to sample data.
    """
    import os

    os.makedirs(save_dir, exist_ok=True)

    # Try real data first
    shots = fetch_shots_from_fbref()

    if shots is None:
        logger.info("Creating sample shots data for demonstration...")
        shots = create_sample_shots_data()

    shots.to_csv(f"{save_dir}/shots_data.csv", index=False)
    logger.info(f"Saved {len(shots)} shot records to {save_dir}/shots_data.csv")

    return shots


if __name__ == "__main__":
    shots = fetch_shots_data()
    print(f"\nShots data shape: {shots.shape}")
    print("\nFirst few rows:")
    print(shots.head())
    print("\nData types:")
    print(shots.dtypes)
    print("\nGoal distribution:")
    print(shots["goal"].value_counts())
