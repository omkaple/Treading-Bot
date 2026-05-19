"""
Model Trainer
=============
Trains ML models for 10-minute direction prediction (UP vs DOWN).

Supports:
    - Logistic Regression (sklearn)
    - LightGBM Classifier

Design:
    Uses a BasePredictor interface so you can easily add new model types
    (e.g., LSTM) by subclassing and overriding train() / predict().
"""

import os
import numpy as np
import pandas as pd
import joblib
from abc import ABC, abstractmethod
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
import lightgbm as lgb
from config import load_settings
from features.feature_builder import get_feature_columns


# ==================================================================
# Base class — extend this to add new model types
# ==================================================================
class BasePredictor(ABC):
    """Abstract base for all predictors."""

    @abstractmethod
    def train(self, X_train, y_train, X_val, y_val):
        """Train the model."""
        pass

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        """Return predicted probabilities [P(down), P(up)]."""
        pass

    @abstractmethod
    def save(self, path: str):
        """Serialize the model to disk."""
        pass

    @abstractmethod
    def load(self, path: str):
        """Load a previously saved model."""
        pass


# ==================================================================
# Logistic Regression
# ==================================================================
class LogisticPredictor(BasePredictor):
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=1000, random_state=42)

    def train(self, X_train, y_train, X_val, y_val):
        X_train_s = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_s, y_train)
        # Evaluate on validation
        X_val_s = self.scaler.transform(X_val)
        preds = self.model.predict(X_val_s)
        print("\n=== Logistic Regression — Validation ===")
        print(classification_report(y_val, preds, target_names=["DOWN", "UP"]))

    def predict_proba(self, X):
        X_s = self.scaler.transform(X)
        return self.model.predict_proba(X_s)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model, os.path.join(path, "logistic_model.joblib"))
        joblib.dump(self.scaler, os.path.join(path, "logistic_scaler.joblib"))
        print(f"Logistic model saved to {path}")

    def load(self, path):
        self.model = joblib.load(os.path.join(path, "logistic_model.joblib"))
        self.scaler = joblib.load(os.path.join(path, "logistic_scaler.joblib"))


# ==================================================================
# LightGBM
# ==================================================================
class LightGBMPredictor(BasePredictor):
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()  # Optional for LGBM but keeps pipeline uniform

    def train(self, X_train, y_train, X_val, y_val):
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s = self.scaler.transform(X_val)

        train_data = lgb.Dataset(X_train_s, label=y_train)
        val_data = lgb.Dataset(X_val_s, label=y_val, reference=train_data)

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "seed": 42,
        }

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
        )

        # Evaluate
        preds_prob = self.model.predict(X_val_s)
        preds = (preds_prob > 0.5).astype(int)
        print("\n=== LightGBM — Validation ===")
        print(classification_report(y_val, preds, target_names=["DOWN", "UP"]))

    def predict_proba(self, X):
        X_s = self.scaler.transform(X)
        prob_up = self.model.predict(X_s)
        prob_down = 1 - prob_up
        return np.column_stack([prob_down, prob_up])

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.model.save_model(os.path.join(path, "lgbm_model.txt"))
        joblib.dump(self.scaler, os.path.join(path, "lgbm_scaler.joblib"))
        print(f"LightGBM model saved to {path}")

    def load(self, path):
        self.model = lgb.Booster(model_file=os.path.join(path, "lgbm_model.txt"))
        self.scaler = joblib.load(os.path.join(path, "lgbm_scaler.joblib"))


# ==================================================================
# Factory function
# ==================================================================
def create_predictor(model_type: str = None) -> BasePredictor:
    """Create a predictor instance based on config or explicit type."""
    if model_type is None:
        settings = load_settings()
        model_type = settings["model"]["type"]

    if model_type == "logistic":
        return LogisticPredictor()
    elif model_type == "lightgbm":
        return LightGBMPredictor()
    elif model_type == "ensemble":
        from models.ensemble import EnsemblePredictor
        return EnsemblePredictor()
    elif model_type == "lstm":
        from models.timeseries_model import TimeSeriesPredictor
        return TimeSeriesPredictor(use_gru=False, use_attention=True)
    elif model_type == "gru":
        from models.timeseries_model import TimeSeriesPredictor
        return TimeSeriesPredictor(use_gru=True, use_attention=True)
    elif model_type == "hybrid_ts":
        from models.hybrid_ensemble import HybridTimeSeriesPredictor
        return HybridTimeSeriesPredictor()
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ==================================================================
# Time-series train/val/test split
# ==================================================================
def time_series_split(df: pd.DataFrame, settings: dict = None):
    """
    Split data chronologically into train, validation, and test sets.
    NO random shuffling — preserves temporal order.

    Returns
    -------
    (train_df, val_df, test_df)
    """
    if settings is None:
        settings = load_settings()

    n = len(df)
    train_end = int(n * settings["model"]["train_ratio"])
    val_end = train_end + int(n * settings["model"]["val_ratio"])

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    print(f"Split — Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test


# ==================================================================
# Full training pipeline
# ==================================================================
def train_and_evaluate(df: pd.DataFrame, settings: dict = None):
    """
    End-to-end: split -> train -> evaluate -> save best model.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame with 'label' column.

    Returns
    -------
    predictor : BasePredictor
        The trained model.
    metrics : dict
        Evaluation metrics on the test set.
    """
    if settings is None:
        settings = load_settings()

    feature_cols = get_feature_columns(settings)
    save_dir = settings["model"]["save_dir"]

    # Split
    train_df, val_df, test_df = time_series_split(df, settings)

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    # Create and train
    predictor = create_predictor(settings["model"]["type"])
    predictor.train(X_train, y_train, X_val, y_val)

    # Evaluate on test set
    probs = predictor.predict_proba(X_test)
    preds = (probs[:, 1] > 0.5).astype(int)

    # Handle sequence models that return fewer predictions (LSTM offset)
    if len(preds) < len(y_test):
        offset = len(y_test) - len(preds)
        y_test = y_test[offset:]
        test_df = test_df.iloc[offset:].copy()
        print(f"  (Aligned test set: trimmed first {offset} samples for sequence warmup)")
    else:
        test_df = test_df.copy()

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)

    # Directional hit rate (same as accuracy for binary)
    hit_rate = acc

    # Simple PnL metric: sum of future_return where prediction was correct
    test_df["pred"] = preds
    correct = test_df["pred"] == test_df["label"]
    pnl = test_df.loc[correct, "future_return"].sum()

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "directional_hit_rate": hit_rate,
        "simulated_pnl": pnl,
        "n_test": len(y_test),
    }

    print("\n=== Test Set Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save
    predictor.save(save_dir)

    return predictor, metrics


# ==================================================================
# Incremental training — retrain with old + new data
# ==================================================================
def incremental_train_and_evaluate(
    old_features_df: pd.DataFrame,
    new_features_df: pd.DataFrame,
    settings: dict = None,
    save_dir: str = None,
):
    """
    Retrain a model by combining old training data with new unseen data.

    The new data is appended to the old data, and the model is retrained
    from scratch on the combined dataset. The old model is backed up.

    Parameters
    ----------
    old_features_df : pd.DataFrame
        Previously used training data (with features + labels).
    new_features_df : pd.DataFrame
        New unseen data (with features + labels).
    settings : dict
        Loaded settings.
    save_dir : str
        Where to save the retrained model.

    Returns
    -------
    predictor : BasePredictor
        The retrained model.
    metrics : dict
        Evaluation metrics on the test set (from new data).
    combined_df : pd.DataFrame
        The combined dataset (old + new).
    """
    import shutil

    if settings is None:
        settings = load_settings()

    save_dir = save_dir or settings["model"]["save_dir"]

    # Backup old model
    backup_dir = save_dir + "_backup"
    if os.path.exists(save_dir):
        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir)
        shutil.copytree(save_dir, backup_dir)
        print(f"[Backup] Old model backed up to {backup_dir}")

    # Combine old + new data
    combined_df = pd.concat([old_features_df, new_features_df], ignore_index=True)
    combined_df = combined_df.sort_values("timestamp").reset_index(drop=True)
    combined_df = combined_df.drop_duplicates(subset="timestamp").reset_index(drop=True)

    print(f"\n  Old data:      {len(old_features_df)} samples")
    print(f"  New data:      {len(new_features_df)} samples")
    print(f"  Combined data: {len(combined_df)} samples")

    # Retrain on combined data
    predictor, metrics = train_and_evaluate(combined_df, settings)

    return predictor, metrics, combined_df

