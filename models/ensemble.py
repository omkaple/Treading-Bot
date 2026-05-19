"""
Ensemble Model (Voting + Feature Importance)
=============================================
Combines multiple models for higher accuracy:
    - LightGBM (gradient boosting)
    - XGBoost (gradient boosting, different algorithm)
    - Random Forest (bagging)

Uses soft voting (average probabilities) instead of stacking
for robustness with time-series data.

Also performs feature importance analysis to identify
the most predictive patterns.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import lightgbm as lgb

# Try importing XGBoost (optional)
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("XGBoost not installed. Ensemble will use LightGBM + RandomForest.")

from models.trainer import BasePredictor


class EnsemblePredictor(BasePredictor):
    """
    Soft voting ensemble of multiple classifiers.

    Each model predicts probabilities independently.
    Final prediction = weighted average of all model probabilities.

    Models:
        - LightGBM (weight=2, strongest on tabular data)
        - XGBoost (weight=2)
        - Random Forest (weight=1)
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.feature_importances_ = None
        self._build_model()

    def _build_model(self):
        """Construct the voting ensemble."""
        estimators = [
            ("lgbm", lgb.LGBMClassifier(
                n_estimators=500,
                learning_rate=0.03,
                num_leaves=31,
                feature_fraction=0.7,
                bagging_fraction=0.7,
                bagging_freq=5,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                verbosity=-1,
            )),
            ("rf", RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=10,
                min_samples_split=20,
                random_state=42,
                n_jobs=-1,
            )),
        ]
        weights = [2, 1]

        if HAS_XGBOOST:
            estimators.append(("xgb", XGBClassifier(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=6,
                subsample=0.7,
                colsample_bytree=0.7,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
            )))
            weights.append(2)

        self.model = VotingClassifier(
            estimators=estimators,
            voting="soft",
            weights=weights,
            n_jobs=-1,
        )

    def train(self, X_train, y_train, X_val, y_val):
        """Train the ensemble and show individual model performance."""
        print(f"\nTraining ensemble with {len(self.model.estimators)} base models...")
        model_names = [name for name, _ in self.model.estimators]
        print(f"  Models: {model_names}")
        print(f"  Training samples: {len(X_train)}")

        # Scale features
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s = self.scaler.transform(X_val)

        # Train ensemble
        self.model.fit(X_train_s, y_train)

        # Evaluate each model individually
        print("\n--- Individual Model Performance (Validation) ---")
        for name, estimator in self.model.named_estimators_.items():
            preds = estimator.predict(X_val_s)
            acc = accuracy_score(y_val, preds)
            print(f"  {name:6s}: accuracy = {acc:.4f}")

        # Evaluate ensemble
        ensemble_preds = self.model.predict(X_val_s)
        ensemble_acc = accuracy_score(y_val, ensemble_preds)
        print(f"\n  ENSEMBLE: accuracy = {ensemble_acc:.4f}")

        print("\n=== Ensemble -- Validation ===")
        print(classification_report(y_val, ensemble_preds, target_names=["DOWN", "UP"]))

        # Extract feature importances from LightGBM
        lgbm_model = self.model.named_estimators_["lgbm"]
        self.feature_importances_ = lgbm_model.feature_importances_

    def predict_proba(self, X):
        X_s = self.scaler.transform(X)
        return self.model.predict_proba(X_s)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model, os.path.join(path, "ensemble_model.joblib"))
        joblib.dump(self.scaler, os.path.join(path, "ensemble_scaler.joblib"))
        if self.feature_importances_ is not None:
            joblib.dump(self.feature_importances_,
                       os.path.join(path, "feature_importances.joblib"))
        print(f"Ensemble model saved to {path}")

    def load(self, path):
        self.model = joblib.load(os.path.join(path, "ensemble_model.joblib"))
        self.scaler = joblib.load(os.path.join(path, "ensemble_scaler.joblib"))
        imp_path = os.path.join(path, "feature_importances.joblib")
        if os.path.exists(imp_path):
            self.feature_importances_ = joblib.load(imp_path)
