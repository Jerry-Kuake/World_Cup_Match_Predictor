"""
Streamlit dashboard for World Cup Match Outcome and Expected Goals prediction.
Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    get_all_world_cup_teams,
    load_model,
    format_probability,
    create_field_heatmap_data,
)
from src.models.match_outcome import MatchOutcomeModel
from src.models.expected_goals import ExpectedGoalsModel
import matplotlib.pyplot as plt
import seaborn as sns


# Configure page
st.set_page_config(page_title="World Cup Predictor", layout="wide", initial_sidebar_state="expanded")

# Title
st.title("🏟️ World Cup Match Outcome Predictor")
st.markdown("*Powered by Machine Learning*")

# Sidebar
st.sidebar.markdown("## Navigation")
page = st.sidebar.radio("Select Page:", ["Match Outcome", "Expected Goals", "Model Performance"])

# Load models once (cached)
@st.cache_resource
def load_models():
    try:
        match_model = MatchOutcomeModel()
        match_model.load("models/match_outcome_model.pkl")
    except Exception as e:
        match_model = None
        st.warning(f"Could not load match outcome model: {e}")

    try:
        xg_model = ExpectedGoalsModel()
        xg_model.load("models/expected_goals_model.pkl")
    except Exception as e:
        xg_model = None
        st.warning(f"Could not load expected goals model: {e}")

    return match_model, xg_model


match_model, xg_model = load_models()

# ============================================================================
# PAGE 1: MATCH OUTCOME PREDICTION
# ============================================================================

if page == "Match Outcome":
    st.header("Match Outcome Prediction")
    st.markdown("Predict the outcome of a World Cup match")

    if match_model is None:
        st.error("Match outcome model not found. Please train the model first.")
        st.markdown(
            "Run: `python models/model_training/train_match_outcome.py` from project root"
        )
    else:
        col1, col2 = st.columns(2)

        teams = get_all_world_cup_teams()

        with col1:
            st.subheader("Home Team")
            home_team = st.selectbox("Select home team:", teams, key="home_team")

        with col2:
            st.subheader("Away Team")
            away_team = st.selectbox(
                "Select away team:", [t for t in teams if t != home_team], key="away_team"
            )

        # Make prediction
        if st.button("🔮 Predict Match Outcome", type="primary"):
            # Create feature vector (dummy values for demo)
            # In production, use actual Elo ratings
            home_elo = 1600 + np.random.randint(-200, 200)
            away_elo = 1600 + np.random.randint(-200, 200)

            features = pd.DataFrame(
                {
                    "home_elo": [home_elo],
                    "away_elo": [away_elo],
                    "elo_diff": [home_elo - away_elo],
                    "home_recent_form": [0.5],
                    "away_recent_form": [0.5],
                    "home_goals_avg": [1.5],
                    "away_goals_avg": [1.3],
                    "home_advantage": [1],
                }
            )

            # Predict
            predictions = match_model.predict_proba(features)[0]

            # Display results
            st.markdown("### Prediction Results")

            col1, col2, col3 = st.columns(3)

            outcome_labels = ["Away Win", "Draw", "Home Win"]
            colors = ["#FF6B6B", "#4ECDC4", "#45B7D1"]

            for i, (col, label, color) in enumerate(zip([col1, col2, col3], outcome_labels, colors)):
                with col:
                    prob = predictions[i]
                    st.metric(label, format_probability(prob))

            # Visualization
            fig, ax = plt.subplots(figsize=(10, 4))
            bars = ax.bar(outcome_labels, predictions, color=colors, alpha=0.7, edgecolor="black")
            ax.set_ylabel("Probability")
            ax.set_title(f"{home_team} vs {away_team}")
            ax.set_ylim([0, max(predictions) * 1.2])

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    format_probability(height),
                    ha="center",
                    va="bottom",
                )

            st.pyplot(fig)

            # Match details
            st.markdown("### Match Details")
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"**Home Team**: {home_team}\n**Elo Rating**: {home_elo:.0f}")
            with col2:
                st.info(f"**Away Team**: {away_team}\n**Elo Rating**: {away_elo:.0f}")


# ============================================================================
# PAGE 2: EXPECTED GOALS (xG)
# ============================================================================

elif page == "Expected Goals":
    st.header("Expected Goals (xG) Analysis")
    st.markdown("Predict shot conversion probability and visualize goal scoring zones")

    if xg_model is None:
        st.error("Expected Goals model not found. Please train the model first.")
        st.markdown("Run: `python models/model_training/train_expected_goals.py` from project root")
    else:
        st.markdown("### Shot Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            distance = st.slider("Distance from goal (yards):", min_value=5, max_value=50, value=15)

        with col2:
            angle = st.slider("Angle to goal (degrees):", min_value=-45, max_value=45, value=0)

        with col3:
            body_part = st.selectbox("Body part:", ["foot", "header", "other"])

        col1, col2, col3 = st.columns(3)

        with col1:
            assist_type = st.selectbox(
                "Assist type:", ["pass", "cross", "free_kick", "corner", "throw_in", "other"]
            )

        with col2:
            defender_pressure = st.checkbox("Defender pressure", value=False)

        with col3:
            game_situation = st.selectbox(
                "Game situation:",
                ["open_play", "corner", "free_kick", "penalty", "throw_in"],
            )

        # Make prediction
        if st.button("📊 Predict xG", type="primary"):
            # Create feature vector
            angle_rad = np.radians(angle)
            distance_norm = (distance - 5) / (50 - 5)

            # Build feature dictionary (order matters!)
            feature_dict = {
                "distance": distance,
                "distance_norm": distance_norm,
                "angle": angle,
                "angle_sin": np.sin(angle_rad),
                "angle_cos": np.cos(angle_rad),
                "angle_abs": np.abs(angle),
                "defender_pressure": int(defender_pressure),
                "distance_angle": distance_norm * np.cos(angle_rad),
                "high_pressure_far": int(defender_pressure) * distance_norm,
            }

            # Add one-hot encoded features
            for bp in ["foot", "header", "other"]:
                feature_dict[f"body_part_{bp}"] = 1 if body_part == bp else 0

            for at in ["pass", "cross", "free_kick", "corner", "throw_in", "other"]:
                feature_dict[f"assist_{at}"] = 1 if assist_type == at else 0

            for gs in ["open_play", "corner", "free_kick", "penalty", "throw_in"]:
                feature_dict[f"situation_{gs}"] = 1 if game_situation == gs else 0

            # Create DataFrame with correct feature order
            features = pd.DataFrame([feature_dict])

            # Predict
            xg_prob = xg_model.predict_proba(features)[0]

            # Display result
            st.markdown("### Prediction Result")
            col1, col2 = st.columns([1, 2])

            with col1:
                st.metric("Expected Goals (xG)", f"{xg_prob:.4f}")
                goal_prediction = "⚽ GOAL" if xg_prob > 0.5 else "❌ NO GOAL"
                st.metric("Prediction", goal_prediction)

            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                outcomes = ["No Goal", "Goal"]
                probs = [1 - xg_prob, xg_prob]
                colors = ["#FF6B6B", "#45B7D1"]
                bars = ax.bar(outcomes, probs, color=colors, alpha=0.7, edgecolor="black")
                ax.set_ylabel("Probability")
                ax.set_ylim([0, 1])

                for bar in bars:
                    height = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0, height, f"{height:.1%}", ha="center", va="bottom"
                    )

                st.pyplot(fig)

        # Field heatmap visualization
        st.markdown("### Goal Scoring Zones")

        # Generate heatmap based on multiple shot scenarios
        distances_range = np.linspace(5, 50, 20)
        angles_range = np.linspace(-45, 45, 20)
        xg_grid = np.zeros((len(angles_range), len(distances_range)))

        for i, d in enumerate(distances_range):
            for j, a in enumerate(angles_range):
                angle_rad = np.radians(a)
                distance_norm = (d - 5) / (50 - 5)

                feature_dict = {
                    "distance": d,
                    "distance_norm": distance_norm,
                    "angle": a,
                    "angle_sin": np.sin(angle_rad),
                    "angle_cos": np.cos(angle_rad),
                    "angle_abs": np.abs(a),
                    "defender_pressure": 0,
                    "distance_angle": distance_norm * np.cos(angle_rad),
                    "high_pressure_far": 0,
                }

                # Add default one-hot features
                for bp in ["foot", "header", "other"]:
                    feature_dict[f"body_part_{bp}"] = 1 if bp == "foot" else 0

                for at in ["pass", "cross", "free_kick", "corner", "throw_in", "other"]:
                    feature_dict[f"assist_{at}"] = 1 if at == "pass" else 0

                for gs in ["open_play", "corner", "free_kick", "penalty", "throw_in"]:
                    feature_dict[f"situation_{gs}"] = 1 if gs == "open_play" else 0

                features = pd.DataFrame([feature_dict])
                xg_grid[j, i] = xg_model.predict_proba(features)[0]

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(xg_grid, cmap="RdYlGn", aspect="auto", origin="lower")
        ax.set_xlabel("Distance from Goal (yards)")
        ax.set_ylabel("Angle (degrees)")
        ax.set_title("Expected Goals (xG) Heatmap - Goal Scoring Probability")
        ax.set_xticks(np.arange(0, len(distances_range), 5))
        ax.set_xticklabels([f"{int(d)}" for d in distances_range[::5]])
        ax.set_yticks(np.arange(0, len(angles_range), 5))
        ax.set_yticklabels([f"{int(a)}" for a in angles_range[::5]])

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Goal Probability")

        st.pyplot(fig)


# ============================================================================
# PAGE 3: MODEL PERFORMANCE
# ============================================================================

elif page == "Model Performance":
    st.header("Model Performance Metrics")

    # Match Outcome Model Performance
    st.subheader("Match Outcome Model (Logistic Regression)")

    if match_model is not None:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Algorithm", "Logistic Regression")

        with col2:
            st.metric("Classes", "3 (W/D/L)")

        with col3:
            st.metric("Features", "8")

        with col4:
            st.metric("Status", "✅ Trained")

        st.info(
            """
            **Features Used:**
            - Home Team Elo Rating
            - Away Team Elo Rating
            - Elo Difference
            - Home Team Recent Form (last 5 matches)
            - Away Team Recent Form (last 5 matches)
            - Home Team Average Goals (last 10 matches)
            - Away Team Average Goals (last 10 matches)
            - Home Advantage Factor
            """
        )
    else:
        st.warning("Match Outcome Model not available")

    st.divider()

    # Expected Goals Model Performance
    st.subheader("Expected Goals Model (Gradient Boosting)")

    if xg_model is not None:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Algorithm", "XGBoost")

        with col2:
            st.metric("Task", "Binary Classification")

        with col3:
            st.metric("Features", "~30")

        with col4:
            st.metric("Status", "✅ Trained")

        st.info(
            """
            **Features Used:**
            - Distance from goal
            - Angle to goal (sin/cos)
            - Body part (one-hot)
            - Assist type (one-hot)
            - Defender pressure
            - Game situation (one-hot)
            - Interaction features
            """
        )
    else:
        st.warning("Expected Goals Model not available")

    # Development Info
    st.divider()
    st.markdown("### Development Information")
    st.markdown(
        f"""
        **Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

        **Project:** World Cup Match Outcome Predictor

        **Models:**
        - Match Outcome: Logistic Regression (10 years training data)
        - Expected Goals: Gradient Boosting (World Cup 2018 & 2022 shots)
        """
    )
