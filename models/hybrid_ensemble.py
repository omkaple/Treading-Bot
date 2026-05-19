"""
Hybrid Ensemble -- Combines Time-Series DL + Gradient Boosting
================================================================
The best of both worlds:

    1. LSTM/GRU + Attention: Captures sequential patterns, regime changes,
       and temporal dependencies that tree-based models miss.

    2. LightGBM/XGBoost: Excels at learning from tabular features like
       RSI, MACD, candlestick patterns, and volume indicators.

    3. Walk-Forward Training: Both sub-models are trained with proper
       time-series methodology (no look-ahead bias).

Architecture:
    Features -> [LSTM Branch]     -> P(up)_lstm
             -> [LightGBM Branch] -> P(up)_lgbm
             -> Weighted Average  -> Final P(up)

The LSTM weight is dynamically adjusted based on validation performance.

This hybrid approach is specifically designed for financial markets where:
    - Short-term patterns are sequential (LSTM captures these)
    - Feature interactions are complex (boosting captures these)
    - Markets are non-stationary (walk-forward handles this)
"""

import os
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import lightgbm as lgb

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from models.trainer import BasePredictor


class HybridTimeSeriesPredictor(BasePredictor):
    """
    Hybrid predictor combining:
        1. LSTM/GRU + Attention (sequential patterns)
        2. LightGBM (feature interactions)
        3. Optional XGBoost (additional diversity)

    The models vote with weights proportional to their validation accuracy.
    """

    def __init__(self, seq_length: int = 60, lstm_weight: float = 0.4):
        self.seq_length = seq_length
        self.lstm_weight = lstm_weight  # Initial weight, adjusted after training
        self.ts_model = None
        self.lgbm_model = None
        self.lgbm_scaler = StandardScaler()
        self.xgb_model = None
        self.xgb_scaler = StandardScaler()
        self.weights = None  # Learned weights

    def train(self, X_train, y_train, X_val, y_val):
        """
        Train all sub-models and learn optimal weights.
        """
        print("\n" + "=" * 60)
        print("  HYBRID TIME-SERIES ENSEMBLE")
        print("=" * 60)

        val_accuracies = {}

        # ============================================
        # 1. LSTM/GRU + Attention
        # ============================================
        try:
            from models.timeseries_model import TimeSeriesPredictor

            self.ts_model = TimeSeriesPredictor(
                seq_length=self.seq_length,
                hidden_size=128,
                num_layers=2,
                dropout=0.3,
                learning_rate=0.001,
                epochs=80,
                batch_size=256,
                patience=12,
                use_attention=True,
                use_gru=False,
            )
            self.ts_model.train(X_train, y_train, X_val, y_val)

            # Evaluate LSTM on validation
            ts_probs = self.ts_model.predict_proba(X_val)
            ts_preds = (ts_probs[:, 1] > 0.5).astype(int)
            # Align with sequence offset
            y_val_aligned = y_val[self.seq_length:]
            ts_acc = accuracy_score(y_val_aligned, ts_preds)
            val_accuracies["lstm"] = ts_acc
            print(f"\n  LSTM Val Accuracy: {ts_acc:.4f}")

        except Exception as e:
            print(f"\n  LSTM training failed: {e}")
            print("  Continuing with gradient boosting only.")
            self.ts_model = None

        # ============================================
        # 2. LightGBM (with lag features)
        # ============================================
        print("\n--- Training LightGBM ---")
        X_train_lgbm = self.lgbm_scaler.fit_transform(X_train)
        X_val_lgbm = self.lgbm_scaler.transform(X_val)

        # Replace NaN/Inf
        X_train_lgbm = np.nan_to_num(X_train_lgbm, nan=0.0, posinf=0.0, neginf=0.0)
        X_val_lgbm = np.nan_to_num(X_val_lgbm, nan=0.0, posinf=0.0, neginf=0.0)

        train_data = lgb.Dataset(X_train_lgbm, label=y_train)
        val_data = lgb.Dataset(X_val_lgbm, label=y_val, reference=train_data)

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "num_leaves": 63,
            "learning_rate": 0.02,
            "feature_fraction": 0.6,
            "bagging_fraction": 0.6,
            "bagging_freq": 3,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "max_depth": 8,
            "seed": 42,
        }

        self.lgbm_model = lgb.train(
            params, train_data,
            num_boost_round=800,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(200)],
        )

        lgbm_probs = self.lgbm_model.predict(X_val_lgbm)
        lgbm_preds = (lgbm_probs > 0.5).astype(int)
        lgbm_acc = accuracy_score(y_val, lgbm_preds)
        val_accuracies["lgbm"] = lgbm_acc
        print(f"  LightGBM Val Accuracy: {lgbm_acc:.4f}")

        # ============================================
        # 3. XGBoost (if available)
        # ============================================
        if HAS_XGBOOST:
            print("\n--- Training XGBoost ---")
            X_train_xgb = self.xgb_scaler.fit_transform(X_train)
            X_val_xgb = self.xgb_scaler.transform(X_val)
            X_train_xgb = np.nan_to_num(X_train_xgb, nan=0.0, posinf=0.0, neginf=0.0)
            X_val_xgb = np.nan_to_num(X_val_xgb, nan=0.0, posinf=0.0, neginf=0.0)

            self.xgb_model = XGBClassifier(
                n_estimators=800,
                learning_rate=0.02,
                max_depth=8,
                subsample=0.6,
                colsample_bytree=0.6,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                eval_metric="logloss",
                verbosity=0,
            )
            self.xgb_model.fit(X_train_xgb, y_train)

            xgb_preds = self.xgb_model.predict(X_val_xgb)
            xgb_acc = accuracy_score(y_val, xgb_preds)
            val_accuracies["xgb"] = xgb_acc
            print(f"  XGBoost Val Accuracy: {xgb_acc:.4f}")

        # ============================================
        # 4. Learn optimal weights from validation
        # ============================================
        print("\n--- Learning Optimal Weights ---")
        total_acc = sum(val_accuracies.values())
        self.weights = {k: v / total_acc for k, v in val_accuracies.items()}

        for name, weight in self.weights.items():
            print(f"  {name:8s}: weight = {weight:.4f} (val acc = {val_accuracies[name]:.4f})")

        # ============================================
        # 5. Ensemble validation
        # ============================================
        print("\n--- Ensemble Performance ---")
        # Use validation data aligned to shortest model output
        if self.ts_model is not None:
            # LSTM predictions are shorter (by seq_length)
            n_lstm = len(ts_preds)
            offset = len(y_val) - n_lstm

            # Get boosting predictions for the same range
            lgbm_probs_aligned = lgbm_probs[offset:]
            y_val_aligned = y_val[offset:]

            # Weighted average
            ensemble_probs = self.weights.get("lstm", 0) * ts_probs[:, 1]
            ensemble_probs += self.weights.get("lgbm", 0) * lgbm_probs_aligned

            if HAS_XGBOOST and self.xgb_model is not None:
                xgb_probs_aligned = self.xgb_model.predict_proba(
                    self.xgb_scaler.transform(X_val)[offset:]
                )[:, 1]
                ensemble_probs += self.weights.get("xgb", 0) * xgb_probs_aligned
        else:
            # No LSTM, just boosting
            ensemble_probs = self.weights.get("lgbm", 0.5) * lgbm_probs
            y_val_aligned = y_val

            if HAS_XGBOOST and self.xgb_model is not None:
                xgb_probs_full = self.xgb_model.predict_proba(
                    self.xgb_scaler.transform(X_val)
                )[:, 1]
                ensemble_probs += self.weights.get("xgb", 0.5) * xgb_probs_full

            # Normalize
            total_w = sum(v for k, v in self.weights.items() if k != "lstm")
            if total_w > 0:
                ensemble_probs /= total_w

        ensemble_preds = (ensemble_probs > 0.5).astype(int)
        ensemble_acc = accuracy_score(y_val_aligned, ensemble_preds)

        print(f"\n  HYBRID ENSEMBLE Val Accuracy: {ensemble_acc:.4f}")
        print(classification_report(y_val_aligned, ensemble_preds, target_names=["DOWN", "UP"]))

    def predict_proba(self, X):
        """
        Generate ensemble predictions.

        Returns array of shape (N, 2) with [P(down), P(up)].
        Note: if LSTM is active, output length = N - seq_length.
        """
        predictions = {}

        # LightGBM predictions
        X_lgbm = self.lgbm_scaler.transform(X)
        X_lgbm = np.nan_to_num(X_lgbm, nan=0.0, posinf=0.0, neginf=0.0)
        lgbm_probs = self.lgbm_model.predict(X_lgbm)
        predictions["lgbm"] = lgbm_probs

        # XGBoost predictions
        if HAS_XGBOOST and self.xgb_model is not None:
            X_xgb = self.xgb_scaler.transform(X)
            X_xgb = np.nan_to_num(X_xgb, nan=0.0, posinf=0.0, neginf=0.0)
            xgb_probs = self.xgb_model.predict_proba(X_xgb)[:, 1]
            predictions["xgb"] = xgb_probs

        # LSTM predictions
        if self.ts_model is not None:
            ts_probs = self.ts_model.predict_proba(X)
            n_lstm = len(ts_probs)
            offset = len(X) - n_lstm

            # Align all predictions to LSTM length
            for key in list(predictions.keys()):
                predictions[key] = predictions[key][offset:]

            predictions["lstm"] = ts_probs[:, 1]

        # Weighted average
        prob_up = np.zeros(len(next(iter(predictions.values()))))
        total_weight = 0.0
        for key, probs in predictions.items():
            w = self.weights.get(key, 0.0)
            prob_up += w * probs
            total_weight += w

        if total_weight > 0:
            prob_up /= total_weight

        prob_down = 1 - prob_up
        return np.column_stack([prob_down, prob_up])

    def save(self, path):
        """Save all sub-models and weights."""
        os.makedirs(path, exist_ok=True)

        # Save LSTM
        if self.ts_model is not None:
            ts_path = os.path.join(path, "ts_submodel")
            self.ts_model.save(ts_path)

        # Save LightGBM
        self.lgbm_model.save_model(os.path.join(path, "hybrid_lgbm.txt"))
        joblib.dump(self.lgbm_scaler, os.path.join(path, "hybrid_lgbm_scaler.joblib"))

        # Save XGBoost
        if HAS_XGBOOST and self.xgb_model is not None:
            joblib.dump(self.xgb_model, os.path.join(path, "hybrid_xgb.joblib"))
            joblib.dump(self.xgb_scaler, os.path.join(path, "hybrid_xgb_scaler.joblib"))

        # Save weights and config
        config = {
            "weights": self.weights,
            "seq_length": self.seq_length,
            "has_lstm": self.ts_model is not None,
            "has_xgb": self.xgb_model is not None,
        }
        joblib.dump(config, os.path.join(path, "hybrid_config.joblib"))
        print(f"Hybrid model saved to {path}")

    def load(self, path):
        """Load all sub-models and weights."""
        # Load config
        config = joblib.load(os.path.join(path, "hybrid_config.joblib"))
        self.weights = config["weights"]
        self.seq_length = config["seq_length"]

        # Load LSTM
        if config.get("has_lstm", False):
            from models.timeseries_model import TimeSeriesPredictor
            self.ts_model = TimeSeriesPredictor(seq_length=self.seq_length)
            self.ts_model.load(os.path.join(path, "ts_submodel"))

        # Load LightGBM
        self.lgbm_model = lgb.Booster(model_file=os.path.join(path, "hybrid_lgbm.txt"))
        self.lgbm_scaler = joblib.load(os.path.join(path, "hybrid_lgbm_scaler.joblib"))

        # Load XGBoost
        if config.get("has_xgb", False) and HAS_XGBOOST:
            self.xgb_model = joblib.load(os.path.join(path, "hybrid_xgb.joblib"))
            self.xgb_scaler = joblib.load(os.path.join(path, "hybrid_xgb_scaler.joblib"))

        print(f"Hybrid model loaded from {path}")
        print(f"  Weights: {self.weights}")
