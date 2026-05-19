"""
Meta-Labeling Framework (Lopez de Prado)
==========================================
Two-stage prediction system to achieve 70%+ accuracy:

    Stage 1 (Primary Model):  Predicts direction (UP/DOWN)
    Stage 2 (Meta-Model):     Predicts if Stage 1 will be CORRECT

By only trading when the Meta-Model says "high confidence",
we filter out the ~50% of trades where the primary model
is essentially guessing, leaving only the strongest setups.

The key insight: it's easier to predict WHEN your model is
right than to predict the market itself.

Meta-features used by the Meta-Model:
    - Primary model's confidence (probability)
    - Entropy (market predictability)
    - VPIN (informed trading activity)
    - Spread proxy (liquidity)
    - Regime indicators (trending vs ranging)
    - Recent model performance (rolling accuracy)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class MetaLabeler:
    """
    Meta-Labeling system that filters primary model signals.

    Training:
        1. Primary model predicts on training data
        2. Create meta-labels: 1 if primary was correct, 0 if wrong
        3. Train meta-model on: [primary_confidence + market_features] -> meta-label
        4. Meta-model learns WHEN the primary model is reliable

    Inference:
        1. Primary model generates signal + confidence
        2. Meta-model predicts: "Should we trust this signal?"
        3. Only trade if meta-model says YES with high confidence
    """

    def __init__(self, meta_threshold: float = 0.60):
        """
        Parameters
        ----------
        meta_threshold : float
            Minimum meta-model confidence to execute a trade.
            Higher = fewer trades but higher accuracy.
        """
        self.meta_threshold = meta_threshold
        self.meta_model = None
        self.meta_scaler = StandardScaler()
        self.meta_feature_names = None
        self.fitted = False

    def _build_meta_features(self, primary_probs, X_features, meta_feature_cols):
        """
        Build the feature matrix for the meta-model.

        Combines:
            - Primary model confidence
            - Market regime features (entropy, VPIN, spread, etc.)
            - Primary model "behavior" features
        """
        prob_up = primary_probs[:, 1]
        prob_down = primary_probs[:, 0]

        meta_X = []

        # 1. Primary model confidence features
        meta_X.append(prob_up.reshape(-1, 1))
        meta_X.append(np.abs(prob_up - 0.5).reshape(-1, 1))  # Distance from 50%
        meta_X.append((np.maximum(prob_up, prob_down)).reshape(-1, 1))  # Max confidence

        names = ["primary_prob_up", "primary_confidence", "primary_max_prob"]

        # 2. Market regime features from the feature matrix
        if meta_feature_cols and X_features is not None:
            for col_idx, col_name in enumerate(meta_feature_cols):
                meta_X.append(X_features[:, col_idx].reshape(-1, 1))
                names.append(col_name)

        # 3. Rolling primary model behavior
        # How "decisive" has the model been recently?
        window = min(20, len(prob_up) - 1)
        if window > 2:
            roll_conf = pd.Series(np.abs(prob_up - 0.5)).rolling(window, min_periods=1).mean().values
            roll_std = pd.Series(prob_up).rolling(window, min_periods=1).std().fillna(0).values
            meta_X.append(roll_conf.reshape(-1, 1))
            meta_X.append(roll_std.reshape(-1, 1))
            names.extend(["rolling_confidence", "rolling_prob_std"])

        self.meta_feature_names = names
        return np.hstack(meta_X)

    def fit(self, primary_probs, y_true, X_features=None, meta_feature_cols=None):
        """
        Train the meta-model.

        Parameters
        ----------
        primary_probs : np.ndarray, shape (N, 2)
            Primary model's [P(down), P(up)] predictions.
        y_true : np.ndarray, shape (N,)
            True labels (0=DOWN, 1=UP).
        X_features : np.ndarray, optional
            Meta-feature columns (entropy, VPIN, etc.).
        meta_feature_cols : list, optional
            Names of meta-feature columns.
        """
        # Create meta-labels: 1 if primary model was CORRECT, 0 if WRONG
        primary_preds = (primary_probs[:, 1] > 0.5).astype(int)
        meta_labels = (primary_preds == y_true).astype(int)

        n_correct = meta_labels.sum()
        n_wrong = len(meta_labels) - n_correct
        print(f"\n  Meta-Labels: {n_correct} correct ({n_correct/len(meta_labels):.1%}), "
              f"{n_wrong} wrong ({n_wrong/len(meta_labels):.1%})")

        # Build meta-features
        meta_X = self._build_meta_features(primary_probs, X_features, meta_feature_cols)
        meta_X = np.nan_to_num(meta_X, nan=0.0, posinf=0.0, neginf=0.0)

        # Scale
        meta_X_scaled = self.meta_scaler.fit_transform(meta_X)

        # Train meta-model (Gradient Boosting works best for meta-labeling)
        if HAS_XGB:
            self.meta_model = XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=1.0,
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
            )
        else:
            self.meta_model = GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                random_state=42,
            )

        self.meta_model.fit(meta_X_scaled, meta_labels)
        self.fitted = True

        # Training accuracy
        meta_preds = self.meta_model.predict(meta_X_scaled)
        meta_acc = accuracy_score(meta_labels, meta_preds)
        print(f"  Meta-Model Training Accuracy: {meta_acc:.2%}")

        return self

    def predict_filter(self, primary_probs, X_features=None, meta_feature_cols=None):
        """
        Predict which trades to take.

        Returns
        -------
        trade_mask : np.ndarray of bool
            True = trade this signal, False = skip
        meta_confidence : np.ndarray
            Meta-model's confidence for each signal
        """
        if not self.fitted:
            # If not fitted, pass through all trades
            return np.ones(len(primary_probs), dtype=bool), np.ones(len(primary_probs))

        meta_X = self._build_meta_features(primary_probs, X_features, meta_feature_cols)
        meta_X = np.nan_to_num(meta_X, nan=0.0, posinf=0.0, neginf=0.0)
        meta_X_scaled = self.meta_scaler.transform(meta_X)

        meta_probs = self.meta_model.predict_proba(meta_X_scaled)[:, 1]
        trade_mask = meta_probs >= self.meta_threshold

        return trade_mask, meta_probs

    def evaluate(self, primary_probs, y_true, X_features=None, meta_feature_cols=None):
        """
        Evaluate the meta-labeling system on test data.

        Returns comprehensive metrics comparing:
            - All trades (no filtering)
            - Filtered trades (meta-model approved only)
        """
        # Without meta-filtering
        primary_preds_all = (primary_probs[:, 1] > 0.5).astype(int)
        acc_all = accuracy_score(y_true, primary_preds_all)

        # With meta-filtering
        trade_mask, meta_conf = self.predict_filter(
            primary_probs, X_features, meta_feature_cols)

        n_filtered = trade_mask.sum()

        if n_filtered > 0:
            acc_filtered = accuracy_score(y_true[trade_mask], primary_preds_all[trade_mask])
            f1_filtered = f1_score(y_true[trade_mask], primary_preds_all[trade_mask], zero_division=0)
        else:
            acc_filtered = 0.0
            f1_filtered = 0.0

        results = {
            "total_signals": len(y_true),
            "filtered_signals": int(n_filtered),
            "filter_rate": n_filtered / len(y_true) if len(y_true) > 0 else 0,
            "accuracy_all": acc_all,
            "accuracy_filtered": acc_filtered,
            "accuracy_gain": acc_filtered - acc_all,
            "f1_filtered": f1_filtered,
            "avg_meta_confidence": float(meta_conf.mean()),
        }

        print(f"\n  === META-LABELING RESULTS ===")
        print(f"  Total signals:     {results['total_signals']:>8}")
        print(f"  Filtered signals:  {results['filtered_signals']:>8} "
              f"({results['filter_rate']:.1%} pass rate)")
        print(f"  Accuracy (all):    {results['accuracy_all']:>8.2%}")
        print(f"  Accuracy (filter): {results['accuracy_filtered']:>8.2%}")
        print(f"  Accuracy gain:     {results['accuracy_gain']:>+8.2%}")
        print(f"  F1 (filtered):     {results['f1_filtered']:>8.2%}")

        return results

    def save(self, path):
        """Save meta-model to disk."""
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.meta_model, os.path.join(path, "meta_model.joblib"))
        joblib.dump(self.meta_scaler, os.path.join(path, "meta_scaler.joblib"))
        joblib.dump({
            "meta_threshold": self.meta_threshold,
            "meta_feature_names": self.meta_feature_names,
            "fitted": self.fitted,
        }, os.path.join(path, "meta_config.joblib"))
        print(f"  Meta-model saved to {path}")

    def load(self, path):
        """Load meta-model from disk."""
        self.meta_model = joblib.load(os.path.join(path, "meta_model.joblib"))
        self.meta_scaler = joblib.load(os.path.join(path, "meta_scaler.joblib"))
        config = joblib.load(os.path.join(path, "meta_config.joblib"))
        self.meta_threshold = config["meta_threshold"]
        self.meta_feature_names = config["meta_feature_names"]
        self.fitted = config["fitted"]
