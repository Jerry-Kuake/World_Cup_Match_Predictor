import pandas as pd
import numpy as np
from datetime import datetime


class EloCalculator:
    """Calculate Elo ratings for football teams."""

    def __init__(self, k_factor=32, initial_elo=1600):
        """
        Args:
            k_factor: K-value for Elo calculation (32 for standard football)
            initial_elo: Starting Elo rating for new teams
        """
        self.k_factor = k_factor
        self.initial_elo = initial_elo
        self.team_elos = {}

    def expected_score(self, elo1, elo2):
        """Calculate expected score for team 1 given both Elos."""
        return 1 / (1 + 10 ** ((elo2 - elo1) / 400))

    def update_elo(self, elo1, elo2, score1, score2):
        """
        Update Elo ratings after a match.

        Args:
            elo1, elo2: Current Elos
            score1, score2: Goals scored by each team
        Returns:
            Tuple of new (elo1, elo2)
        """
        # Determine actual result (0.5 for draw, 1 for win, 0 for loss)
        if score1 > score2:
            actual_score1 = 1.0
        elif score1 < score2:
            actual_score1 = 0.0
        else:
            actual_score1 = 0.5

        expected1 = self.expected_score(elo1, elo2)
        expected2 = self.expected_score(elo2, elo1)

        new_elo1 = elo1 + self.k_factor * (actual_score1 - expected1)
        new_elo2 = elo2 + self.k_factor * ((1 - actual_score1) - expected2)

        return new_elo1, new_elo2

    def get_elo(self, team):
        """Get current Elo for a team."""
        if team not in self.team_elos:
            self.team_elos[team] = self.initial_elo
        return self.team_elos[team]

    def process_matches(self, matches_df):
        """
        Process matches chronologically and update Elo ratings.

        Args:
            matches_df: DataFrame with columns [date, home_team, away_team, home_goals, away_goals]
        Returns:
            DataFrame with added home_elo, away_elo columns
        """
        matches_df = matches_df.sort_values("date").reset_index(drop=True)
        home_elos = []
        away_elos = []

        for _, row in matches_df.iterrows():
            home_team = row["home_team"]
            away_team = row["away_team"]
            home_goals = row["home_goals"]
            away_goals = row["away_goals"]

            home_elo = self.get_elo(home_team)
            away_elo = self.get_elo(away_team)

            home_elos.append(home_elo)
            away_elos.append(away_elo)

            # Update Elo after match
            new_home_elo, new_away_elo = self.update_elo(
                home_elo, away_elo, home_goals, away_goals
            )
            self.team_elos[home_team] = new_home_elo
            self.team_elos[away_team] = new_away_elo

        matches_df["home_elo"] = home_elos
        matches_df["away_elo"] = away_elos

        return matches_df

    def get_team_elos_at_date(self, date):
        """Get all team Elos at a specific date (after processing up to that date)."""
        return self.team_elos.copy()
