"""Utility functions for the project."""

import os
import numpy as np
import pandas as pd


def ensure_directories():
    """Ensure all required directories exist."""
    dirs = [
        "data/raw",
        "data/processed",
        "models",
        "models/model_training",
        "dashboard",
        "notebooks",
        "tests",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def get_all_world_cup_teams():
    """Get list of teams that typically participate in World Cup."""
    return [
        "Argentina",
        "Australia",
        "Belgium",
        "Brazil",
        "Canada",
        "Croatia",
        "Denmark",
        "Ecuador",
        "England",
        "France",
        "Germany",
        "Ghana",
        "Iran",
        "Japan",
        "Mexico",
        "Morocco",
        "Netherlands",
        "New Zealand",
        "Poland",
        "Portugal",
        "Qatar",
        "Saudi Arabia",
        "Senegal",
        "South Korea",
        "Spain",
        "Switzerland",
        "Tunisia",
        "USA",
        "Uruguay",
        "Wales",
    ]


def standardize_team_name(name):
    """Standardize team name for consistency."""
    # Common name variations
    replacements = {
        "US": "USA",
        "United States": "USA",
        "South Korea": "Korea Republic",
        "North Korea": "Korea DPR",
    }
    return replacements.get(name, name)


def load_model(model_path):
    """Load a trained model from disk."""
    import joblib

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    return joblib.load(model_path)


def calculate_elo_difference(home_elo, away_elo):
    """Calculate Elo difference for display."""
    return home_elo - away_elo


def format_probability(prob):
    """Format probability for display."""
    return f"{prob*100:.1f}%"


def create_field_heatmap_data(distances, angles, probabilities):
    """
    Create heatmap data for field visualization.

    Args:
        distances: Array of shot distances
        angles: Array of shot angles
        probabilities: Array of goal probabilities

    Returns:
        Grid data for heatmap visualization
    """
    # Create grid (simplified field representation)
    # Distance ranges from 5-50 yards, angle from -45 to 45 degrees

    grid_distance = np.linspace(5, 50, 15)
    grid_angle = np.linspace(-45, 45, 15)
    grid_heatmap = np.zeros((len(grid_angle), len(grid_distance)))

    # Bin shots into grid and average probabilities
    for i, (d, a, p) in enumerate(zip(distances, angles, probabilities)):
        d_idx = np.argmin(np.abs(grid_distance - d))
        a_idx = np.argmin(np.abs(grid_angle - a))
        grid_heatmap[a_idx, d_idx] += p

    # Normalize
    grid_heatmap = grid_heatmap / np.maximum(grid_heatmap.max(), 1)

    return grid_heatmap, grid_distance, grid_angle
