# World Cup Match Outcome Predictor

A machine learning project for predicting World Cup match outcomes and shot conversion probabilities using Elo ratings, team statistics, and advanced analytics.

## Project Overview

This project consists of two main predictive models:

### 1. **Match Outcome Model** (Logistic Regression)
Predicts the outcome of a World Cup match (Home Win, Draw, or Away Win)

**Features:**
- Elo Ratings (team strength)
- Recent Form (last 5 matches)
- Goals Scored (last 10 matches)
- Home Advantage

**Training Data:** 10 years of historical match data

### 2. **Expected Goals (xG) Model** (Gradient Boosting - XGBoost)
Predicts whether a shot will result in a goal based on shot characteristics

**Features:**
- Distance from goal
- Angle to goal
- Body part used
- Assist type
- Defender pressure
- Game situation

**Training Data:** World Cup 2018 & 2022 shot-level data

## Project Structure

```
match-outcome-predictor/
├── data/
│   ├── raw/                    # Raw downloaded data
│   └── processed/              # Feature-engineered data
├── models/
│   ├── match_outcome_model.pkl # Trained match outcome model
│   ├── expected_goals_model.pkl# Trained xG model
│   └── model_training/         # Training scripts
├── src/
│   ├── data_collection/        # Data fetching & preprocessing
│   ├── feature_engineering/    # Feature creation
│   ├── models/                 # Model definitions & training
│   └── utils.py                # Utility functions
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

### 1. Clone or extract the project
```bash
cd World\ Cup\ match\ Prediction
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## Quick Start

### Step 1: Train the Match Outcome Model

```bash
python models/model_training/train_match_outcome.py
```

This will:
- Load World Cup match data (2018 & 2022)
- Engineer features (Elo, form, goals, etc.)
- Train a logistic regression model
- Save the model to `models/match_outcome_model.pkl`

### Step 2: Train the Expected Goals Model

```bash
python models/model_training/train_expected_goals.py
```

This will:
- Load shot-level data from World Cup matches
- Engineer shot features (distance, angle, pressure, etc.)
- Train an XGBoost gradient boosting model
- Save the model to `models/expected_goals_model.pkl`

### Step 3: Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Then open http://localhost:8501 in your browser

## Dashboard Features

### 1. **Match Outcome Predictor**
- Select two teams (home and away)
- Get predicted probabilities for all three outcomes
- View team Elo ratings and comparison

### 2. **Expected Goals (xG) Analysis**
- Input shot parameters (distance, angle, body part, etc.)
- Get predicted goal probability (xG value)
- Visualize goal scoring zones on the field
- See which positions are most dangerous for scoring

### 3. **Model Performance**
- View model architectures and features
- Check training metrics and statistics
- System status information

## Data Sources

### Match Data
- **Kaggle:** FIFA World Cup datasets (1930-2022)
- **Alternative:** football-data.co.uk
- **Source:** TidyTuesday FIFA data repository

### Shot Data
- **Source:** fbref.com (StatsBomb data)
- **Package:** soccer-data (Python)
- **Coverage:** 2017-2022 World Cup seasons

## Model Details

### Match Outcome Model
- **Algorithm:** Logistic Regression (multinomial)
- **Classes:** 3 (Home Win, Draw, Away Win)
- **Features:** 8 (Elo, form, goals, home advantage)
- **Training:** 80/20 split, 10 years of data
- **Validation:** Cross-validation, accuracy metrics

### Expected Goals Model
- **Algorithm:** XGBoost (gradient boosting)
- **Task:** Binary classification (goal/no-goal)
- **Features:** ~30 (distance, angle, pressure, one-hot encoded)
- **Training:** 80/20 split, stratified by class
- **Validation:** ROC-AUC, Precision-Recall, Calibration

## Usage Examples

### Predicting a Match
```python
from src.models.match_outcome import MatchOutcomeModel
import pandas as pd

# Load model
model = MatchOutcomeModel()
model.load("models/match_outcome_model.pkl")

# Create features
features = pd.DataFrame({
    "home_elo": [1650],
    "away_elo": [1550],
    "elo_diff": [100],
    "home_recent_form": [0.6],
    "away_recent_form": [0.5],
    "home_goals_avg": [1.8],
    "away_goals_avg": [1.2],
    "home_advantage": [1]
})

# Predict
predictions = model.predict_proba(features)[0]
print(f"Home Win: {predictions[2]:.1%}")
print(f"Draw: {predictions[1]:.1%}")
print(f"Away Win: {predictions[0]:.1%}")
```

### Predicting Shot Conversion
```python
from src.models.expected_goals import ExpectedGoalsModel
import pandas as pd
import numpy as np

# Load model
model = ExpectedGoalsModel()
model.load("models/expected_goals_model.pkl")

# Create shot features
features = pd.DataFrame({
    "distance": [12],
    "angle": [5],
    "distance_norm": [0.3],
    "angle_sin": [np.sin(np.radians(5))],
    "angle_cos": [np.cos(np.radians(5))],
    # ... other features
})

# Predict
xg = model.predict_proba(features)[0]
print(f"Expected Goals (xG): {xg:.4f}")
```

## Feature Engineering Details

### Match Features
- **Elo Ratings:** Dynamically calculated from match history (K=32)
- **Recent Form:** Win percentage in last 5 matches
- **Goals Scored:** Average goals in last 10 matches
- **Home Advantage:** Binary flag + Elo adjustment

### Shot Features
- **Distance:** 0-1 normalized (5-50 yards)
- **Angle:** sin/cos transformation for circular nature
- **Body Part:** One-hot (foot, header, other)
- **Assist Type:** One-hot (pass, cross, free kick, corner, etc.)
- **Defender Pressure:** Binary (0/1)
- **Game Situation:** One-hot (open play, corner, free kick, etc.)
- **Interaction Terms:** Distance × Angle, Pressure × Distance

## Future Improvements

- [ ] Integrate live World Cup 2026 data
- [ ] Ensemble predictions (combine both models)
- [ ] Player-level shot prediction (shooter statistics)
- [ ] Team formations and lineup impact
- [ ] Weather and pitch conditions
- [ ] Historical head-to-head records
- [ ] Hyperparameter optimization (Bayesian search)
- [ ] Model interpretability (SHAP values)
- [ ] Real-time predictions during matches

## Performance Notes

- Models trained on sample data for demonstration
- For production, use complete historical datasets
- Elo ratings should be updated regularly
- Consider time-decay for recent form features
- Validate on independent test set from recent tournaments

## Requirements

- Python 3.9+
- pandas, numpy: Data manipulation
- scikit-learn: Machine learning basics
- xgboost: Gradient boosting
- streamlit: Dashboard
- matplotlib, seaborn, plotly: Visualization
- joblib: Model serialization

See `requirements.txt` for full list and versions.

## License

This project is for educational and research purposes.

## Contributing

Suggestions for improvements are welcome!

---

**Last Updated:** June 2026
