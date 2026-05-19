"""
Prediction Helper
=================
Load a trained model and generate predictions on new data.
Used by both the backtester and the live trading loop.
"""

import numpy as np
import pandas as pd
from config import load_settings
from features.feature_builder import get_feature_columns
from models.trainer import create_predictor


def load_model(model_type: str = None, save_dir: str = None):
    """Load a previously trained model from disk."""
    settings = load_settings()
    model_type = model_type or settings["model"]["type"]
    save_dir = save_dir or settings["model"]["save_dir"]

    predictor = create_predictor(model_type)
    predictor.load(save_dir)
    print(f"Model loaded: {model_type} from {save_dir}")
    return predictor


def predict_direction(predictor, df: pd.DataFrame, settings: dict = None):
    """
    Generate direction predictions for each row in df.

    Returns the DataFrame with added columns:
        - prob_up:   P(price goes up)
        - prob_down: P(price goes down)
        - signal:    1 (long), -1 (short), or 0 (hold)
    """
    if settings is None:
        settings = load_settings()

    feature_cols = get_feature_columns(settings)
    X = df[feature_cols].values

    probs = predictor.predict_proba(X)
    df = df.copy()
    df["prob_down"] = probs[:, 0]
    df["prob_up"] = probs[:, 1]

    threshold_long = settings["strategy"]["threshold_long"]
    threshold_short = settings["strategy"]["threshold_short"]

    # Generate signals
    df["signal"] = 0
    df.loc[df["prob_up"] > threshold_long, "signal"] = 1     # Go long
    df.loc[df["prob_down"] > threshold_short, "signal"] = -1  # Go short

    return df
