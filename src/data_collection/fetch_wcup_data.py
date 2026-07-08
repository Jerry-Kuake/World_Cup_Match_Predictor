import pandas as pd
import requests
import os
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fetch_worldcup_data(save_dir="data/raw"):
    """
    Fetch World Cup 2018 and 2022 match data.

    This function fetches historical World Cup data from the worldfootballR project.
    Data includes: date, teams, scores, goals, competition stage
    """
    os.makedirs(save_dir, exist_ok=True)

    # Source: football-data.co.uk provides free historical data
    # For 2022 World Cup
    url_2022 = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2022/2022-11-29/wcmatches.csv"

    try:
        logger.info("Fetching 2022 World Cup data...")
        wcup_2022 = pd.read_csv(url_2022)
        # Filter 2022 World Cup only
        wcup_2022 = wcup_2022[wcup_2022["year"] == 2022].copy()
        wcup_2022.to_csv(f"{save_dir}/wcup_2022_matches.csv", index=False)
        logger.info(f"Saved {len(wcup_2022)} matches from 2022 World Cup")
    except Exception as e:
        logger.error(f"Failed to fetch 2022 data: {e}")

    # For historical data (2012-2022), we'll use football-data.co.uk
    # This is a common source for football match data
    # Note: You may need to manually download from https://www.football-data.co.uk
    # and place in data/raw/

    logger.info(
        "Note: For complete historical data, download from "
        "https://www.football-data.co.uk or Kaggle FIFA World Cup dataset"
    )


def load_or_create_sample_matches():
    """
    Create sample historical matches data for demo purposes.

    In production, this would be replaced with actual downloaded data.
    """
    # Sample data structure for testing
    sample_data = {
        "date": pd.date_range(start="2022-11-01", periods=64),
        "home_team": [
            "Qatar",
            "Netherlands",
            "Senegal",
            "England",
            "Argentina",
            "Saudi Arabia",
            "Mexico",
            "Poland",
        ]
        * 8,
        "away_team": [
            "Ecuador",
            "Senegal",
            "Netherlands",
            "Iran",
            "Mexico",
            "Argentina",
            "Poland",
            "Saudi Arabia",
        ]
        * 8,
        "home_goals": [0, 2, 0, 6, 1, 1, 0, 2] * 8,
        "away_goals": [3, 0, 2, 2, 2, 2, 3, 0] * 8,
    }

    df = pd.DataFrame(sample_data)
    df["date"] = pd.to_datetime(df["date"])

    # Calculate result (W/D/L for home team)
    df["result"] = df.apply(
        lambda row: (
            2 if row["home_goals"] > row["away_goals"]
            else (1 if row["home_goals"] == row["away_goals"] else 0)
        ),
        axis=1,
    )

    return df


if __name__ == "__main__":
    # Try to fetch real data
    try:
        fetch_worldcup_data()
    except Exception as e:
        logger.error(f"Could not fetch data: {e}")

    # Load or create sample data
    matches = load_or_create_sample_matches()
    print(f"Loaded {len(matches)} matches")
    print(matches.head())
