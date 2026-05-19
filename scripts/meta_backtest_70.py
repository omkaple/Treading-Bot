"""
Meta-Labeling Backtest — Target 70% Accuracy
==============================================
Implements the full Meta-Labeling + Denoising pipeline:

    1. Download Delta Exchange BTCUSD 15m data (2024 → now)
    2. Build features + meta-features (entropy, VPIN, spread)
    3. Denoise features (Marchenko-Pastur spectral filtering)
    4. Train primary model (Ensemble: LightGBM + XGBoost + RF)
    5. Train meta-model (predicts WHEN primary is correct)
    6. Backtest with meta-filtering (only high-confidence trades)
    7. Compare accuracy: filtered vs unfiltered

Usage:
    python scripts/meta_backtest_70.py
"""

import sys, os, warnings, time, json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    matthews_corrcoef,
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_settings, load_secrets
from data_pipeline.downloader import fetch_candles_bulk
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from features.meta_features import add_all_meta_features, get_meta_feature_columns
from models.trainer import create_predictor, time_series_split
from models.denoiser import FeatureDenoiser
from models.meta_labeler import MetaLabeler
from backtest.engine import run_backtest
from backtest.strategy import Strategy
from backtest.risk import RiskManager


def print_header(text):
    print("\n" + "=" * 65)
    print(f"  {text}")
    print("=" * 65)


# ============================================================
#  STEP 1: Download Data
# ============================================================
def download_data(settings):
    symbol = settings["instrument"]["symbol"]
    from_date = "2024-01-01"
    to_date = datetime.now().strftime("%Y-%m-%d")

    print_header(f"STEP 1: Downloading {symbol} 15m data from Delta Exchange")
    print(f"  Period: {from_date} -> {to_date}")

    df = fetch_candles_bulk(symbol=symbol, resolution="15m",
                            from_date=from_date, to_date=to_date)
    if df.empty:
        from_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
        df = fetch_candles_bulk(symbol=symbol, resolution="15m",
                                from_date=from_date, to_date=to_date)
    if df.empty:
        print("  FAILED: No data. Check API keys.")
        sys.exit(1)

    print(f"  OK: {len(df):,} candles | "
          f"{df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
    return df


# ============================================================
#  STEP 2: Feature Engineering + Meta Features
# ============================================================
def build_all_features(df, settings):
    print_header("STEP 2: Feature Engineering + Meta-Features")

    # Standard features
    df_feat = build_features(df, settings)

    # Meta-features (entropy, VPIN, spread, regime)
    df_feat = add_all_meta_features(df_feat)

    # Labels
    df_labeled = add_labels(df_feat, settings)

    # Get column lists
    feature_cols = get_feature_columns(settings)
    meta_cols = get_meta_feature_columns()

    available_features = [c for c in feature_cols if c in df_labeled.columns]
    available_meta = [c for c in meta_cols if c in df_labeled.columns]

    print(f"  Standard features: {len(available_features)}")
    print(f"  Meta-features:     {len(available_meta)}")
    print(f"  Total samples:     {len(df_labeled):,}")

    # Drop any remaining NaN from meta-features
    initial = len(df_labeled)
    df_labeled = df_labeled.dropna(subset=available_features + available_meta).reset_index(drop=True)
    print(f"  After NaN cleanup: {len(df_labeled):,} (dropped {initial - len(df_labeled)})")

    return df_labeled, available_features, available_meta


# ============================================================
#  STEP 3: Split + Denoise
# ============================================================
def split_and_denoise(df, feature_cols, settings):
    print_header("STEP 3: Time-Series Split + Marchenko-Pastur Denoising")

    train_df, val_df, test_df = time_series_split(df, settings)

    X_train = train_df[feature_cols].values
    X_val = val_df[feature_cols].values
    X_test = test_df[feature_cols].values

    # Denoise
    denoiser = FeatureDenoiser(method="constant_residual")
    X_train_d = denoiser.fit_transform(X_train)
    X_val_d = denoiser.transform(X_val)
    X_test_d = denoiser.transform(X_test)

    print(f"  Train: {len(train_df):,} ({train_df['timestamp'].min().date()} -> "
          f"{train_df['timestamp'].max().date()})")
    print(f"  Val:   {len(val_df):,}")
    print(f"  Test:  {len(test_df):,} ({test_df['timestamp'].min().date()} -> "
          f"{test_df['timestamp'].max().date()})")

    return (train_df, val_df, test_df,
            X_train_d, X_val_d, X_test_d, denoiser)


# ============================================================
#  STEP 4: Train Primary Model
# ============================================================
def train_primary(X_train, y_train, X_val, y_val):
    print_header("STEP 4: Training Primary Model (Ensemble)")

    predictor = create_predictor("ensemble")
    t0 = time.time()
    predictor.train(X_train, y_train, X_val, y_val)
    print(f"\n  Training time: {time.time() - t0:.1f}s")

    return predictor


# ============================================================
#  STEP 5: Train Meta-Model (Purged Out-of-Sample)
# ============================================================
def train_meta_model(predictor, X_train, y_train, train_df,
                     X_val, y_val, val_df, meta_cols, meta_threshold,
                     feature_cols, settings):
    print_header("STEP 5: Training Meta-Model (Purged Out-of-Sample)")
    print(f"  Meta-threshold: {meta_threshold:.0%}")
    print(f"  Using walk-forward OOS predictions from training data")

    # Generate OUT-OF-SAMPLE predictions via walk-forward on training data
    # This is critical: we train sub-models on early data and predict later data
    n_train = len(X_train)
    n_folds = 5
    fold_size = n_train // n_folds
    purge_gap = 50  # Gap between train/predict to avoid leakage

    oos_probs = np.zeros((n_train, 2))
    oos_mask = np.zeros(n_train, dtype=bool)

    for fold in range(1, n_folds):
        train_end = fold * fold_size
        pred_start = train_end + purge_gap
        pred_end = min((fold + 1) * fold_size, n_train)

        if pred_start >= pred_end:
            continue

        # Train a quick sub-model on earlier data
        sub_predictor = create_predictor("lightgbm")
        # Use 85/15 split of the sub-training data for train/val
        sub_val_start = int(train_end * 0.85)
        sub_predictor.train(
            X_train[:sub_val_start], y_train[:sub_val_start],
            X_train[sub_val_start:train_end], y_train[sub_val_start:train_end],
        )

        # Predict on the OOS fold
        fold_probs = sub_predictor.predict_proba(X_train[pred_start:pred_end])
        oos_probs[pred_start:pred_end] = fold_probs
        oos_mask[pred_start:pred_end] = True

    # Use only the OOS predictions to train meta-model
    oos_probs_valid = oos_probs[oos_mask]
    oos_y_valid = y_train[oos_mask]
    oos_meta_feat = train_df.iloc[np.where(oos_mask)[0]][meta_cols].values if meta_cols else None
    oos_meta_feat = np.nan_to_num(oos_meta_feat, nan=0.0) if oos_meta_feat is not None else None

    print(f"  OOS samples for meta-training: {len(oos_y_valid):,}")

    # Train meta-model on OOS predictions
    meta = MetaLabeler(meta_threshold=meta_threshold)
    meta.fit(oos_probs_valid, oos_y_valid, oos_meta_feat, meta_cols)

    # Validate meta on HELD-OUT validation set
    val_probs = predictor.predict_proba(X_val)
    meta_features_val = val_df[meta_cols].values if meta_cols else None
    meta_features_val = np.nan_to_num(meta_features_val, nan=0.0) if meta_features_val is not None else None

    print(f"\n  -- Meta-Model on Validation Set --")
    meta.evaluate(val_probs, y_val, meta_features_val, meta_cols)

    return meta


# ============================================================
#  STEP 6: Evaluate with Meta-Filtering
# ============================================================
def evaluate_with_meta(predictor, meta, X_test, y_test, test_df,
                       meta_cols, settings, label="TEST"):
    print_header(f"STEP 6: Evaluation — {label}")

    test_probs = predictor.predict_proba(X_test)
    test_preds = (test_probs[:, 1] > 0.5).astype(int)

    # Without meta-filtering
    acc_all = accuracy_score(y_test, test_preds)
    prec_all = precision_score(y_test, test_preds, zero_division=0)
    f1_all = f1_score(y_test, test_preds, zero_division=0)

    print(f"\n  -- WITHOUT Meta-Filtering --")
    print(f"  Signals:   {len(y_test):>8}")
    print(f"  Accuracy:  {acc_all:>8.2%}")
    print(f"  Precision: {prec_all:>8.2%}")
    print(f"  F1:        {f1_all:>8.2%}")

    # With meta-filtering
    meta_features = test_df[meta_cols].values if meta_cols else None
    meta_features = np.nan_to_num(meta_features, nan=0.0) if meta_features is not None else None

    meta_results = meta.evaluate(test_probs, y_test, meta_features, meta_cols)

    return {
        "acc_all": acc_all,
        "acc_filtered": meta_results["accuracy_filtered"],
        "n_all": len(y_test),
        "n_filtered": meta_results["filtered_signals"],
        "filter_rate": meta_results["filter_rate"],
        "accuracy_gain": meta_results["accuracy_gain"],
        "f1_filtered": meta_results["f1_filtered"],
        "probs": test_probs,
        "meta_results": meta_results,
    }


# ============================================================
#  STEP 7: Backtest with Meta-Filtering
# ============================================================
def backtest_with_meta(predictor, meta, test_df, feature_cols, meta_cols, settings):
    print_header("STEP 7: Backtesting with Meta-Filtered Signals")

    X_test = test_df[feature_cols].values
    probs = predictor.predict_proba(X_test)

    # Get meta-filter mask
    meta_features = test_df[meta_cols].values if meta_cols else None
    meta_features = np.nan_to_num(meta_features, nan=0.0) if meta_features is not None else None
    trade_mask, meta_conf = meta.predict_filter(probs, meta_features, meta_cols)

    # Create a modified predictor that zeros out filtered signals
    class MetaFilteredPredictor:
        def __init__(self, base_probs, mask):
            self.base_probs = base_probs
            self.mask = mask

        def predict_proba(self, X):
            filtered = self.base_probs.copy()
            # Set filtered-out signals to 50/50 (no trade)
            filtered[~self.mask, 0] = 0.5
            filtered[~self.mask, 1] = 0.5
            return filtered

    filtered_predictor = MetaFilteredPredictor(probs, trade_mask)

    # Run backtest
    results = run_backtest(test_df, filtered_predictor, settings)

    return results


# ============================================================
#  STEP 8: Sweep meta-thresholds
# ============================================================
def sweep_thresholds(predictor, X_val, y_val, val_df, meta_cols):
    print_header("STEP 8: Meta-Threshold Sweep (Finding Optimal)")

    val_probs = predictor.predict_proba(X_val)
    val_preds = (val_probs[:, 1] > 0.5).astype(int)

    print(f"\n  {'Threshold':>10} | {'Signals':>8} | {'Accuracy':>9} | {'F1':>7} | {'Pass%':>6}")
    print(f"  {'-'*10} | {'-'*8} | {'-'*9} | {'-'*7} | {'-'*6}")

    best_threshold = 0.50
    best_score = 0.0
    results = []

    for threshold in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        meta = MetaLabeler(meta_threshold=threshold)

        meta_features = val_df[meta_cols].values if meta_cols else None
        meta_features = np.nan_to_num(meta_features, nan=0.0) if meta_features is not None else None

        meta.fit(val_probs, y_val, meta_features, meta_cols)
        mask, conf = meta.predict_filter(val_probs, meta_features, meta_cols)

        n_pass = mask.sum()
        if n_pass > 10:
            acc = accuracy_score(y_val[mask], val_preds[mask])
            f1 = f1_score(y_val[mask], val_preds[mask], zero_division=0)
            pass_rate = n_pass / len(y_val)

            # Score: balance accuracy and trade count
            score = acc * np.sqrt(pass_rate)

            print(f"  {threshold:>10.0%} | {n_pass:>8} | {acc:>9.2%} | {f1:>7.2%} | {pass_rate:>6.1%}")

            results.append({
                "threshold": threshold, "n_pass": n_pass,
                "accuracy": acc, "f1": f1, "score": score
            })

            if score > best_score:
                best_score = score
                best_threshold = threshold

    print(f"\n  >> Best threshold: {best_threshold:.0%} (score: {best_score:.4f})")
    return best_threshold


# ============================================================
#  MAIN
# ============================================================
def main():
    print("\n" + "#" * 65)
    print("  META-LABELING BACKTEST -- TARGET 70% ACCURACY")
    print("  BTCUSD 15m | Delta Exchange India | 2024 -> Present")
    print("#" * 65)

    settings = load_settings()
    secrets = load_secrets()
    print(f"\n  API: {secrets['delta']['base_url']}")

    # Step 1: Download
    raw_df = download_data(settings)

    # Step 2: Features + Meta-features
    df_labeled, feature_cols, meta_cols = build_all_features(raw_df, settings)

    # Step 3: Split + Denoise
    (train_df, val_df, test_df,
     X_train_d, X_val_d, X_test_d, denoiser) = split_and_denoise(
        df_labeled, feature_cols, settings)

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    # Step 4: Train primary model (on denoised features)
    predictor = train_primary(X_train_d, y_train, X_val_d, y_val)

    # Step 5: Find optimal meta-threshold via sweep
    best_threshold = sweep_thresholds(
        predictor, X_val_d, y_val, val_df, meta_cols)

    # Step 6: Train final meta-model with best threshold (using purged OOS)
    meta = train_meta_model(
        predictor, X_train_d, y_train, train_df,
        X_val_d, y_val, val_df, meta_cols, best_threshold,
        feature_cols, settings)

    # Step 7: Evaluate on TEST set
    eval_results = evaluate_with_meta(
        predictor, meta, X_test_d, y_test, test_df, meta_cols, settings)

    # Step 8: Backtest with meta-filtering
    # Need to use denoised test features in backtest
    # Create a wrapper that denoises on-the-fly
    class DenoisedPredictor:
        def __init__(self, base_predictor, denoiser, meta_labeler,
                     test_df, feature_cols, meta_cols):
            self.base = base_predictor
            self.denoiser = denoiser
            self.meta = meta_labeler
            self.test_df = test_df
            self.feature_cols = feature_cols
            self.meta_cols = meta_cols
            self._probs_cache = None

        def predict_proba(self, X):
            if self._probs_cache is not None:
                return self._probs_cache

            X_d = self.denoiser.transform(X)
            probs = self.base.predict_proba(X_d)

            # Apply meta-filter
            meta_feat = self.test_df[self.meta_cols].values[:len(probs)]
            meta_feat = np.nan_to_num(meta_feat, nan=0.0)
            mask, conf = self.meta.predict_filter(probs, meta_feat, self.meta_cols)

            # Zero out filtered signals
            filtered_probs = probs.copy()
            filtered_probs[~mask, 0] = 0.5
            filtered_probs[~mask, 1] = 0.5
            self._probs_cache = filtered_probs
            return filtered_probs

    denoised_pred = DenoisedPredictor(
        predictor, denoiser, meta, test_df, feature_cols, meta_cols)

    bt_results = run_backtest(test_df, denoised_pred, settings)

    # Also run unfiltered backtest for comparison
    print_header("Comparison: Unfiltered Backtest")

    class UnfilteredDenoisedPredictor:
        def __init__(self, base, denoiser):
            self.base = base
            self.denoiser = denoiser
        def predict_proba(self, X):
            return self.base.predict_proba(self.denoiser.transform(X))

    unfiltered_pred = UnfilteredDenoisedPredictor(predictor, denoiser)
    bt_unfiltered = run_backtest(test_df, unfiltered_pred, settings)

    # ============================================================
    #  FINAL REPORT
    # ============================================================
    print("\n")
    print("#" * 65)
    print("#" + " " * 63 + "#")
    print("#   FINAL REPORT: META-LABELING vs BASELINE                    #")
    print("#" + " " * 63 + "#")
    print("#" * 65)

    print(f"""
  +-----------------------------+------------+------------+
  |         METRIC              |  BASELINE  | META-LABEL |
  +-----------------------------+------------+------------+
  | Model Accuracy              | {eval_results['acc_all']:>9.2%}  | {eval_results['acc_filtered']:>9.2%}  |
  | Total Signals               | {eval_results['n_all']:>9,}  | {eval_results['n_filtered']:>9,}  |
  | Filter Pass Rate            |    100.0%  | {eval_results['filter_rate']:>9.1%}  |
  | Accuracy Gain               |       --   | {eval_results['accuracy_gain']:>+9.2%}  |
  +-----------------------------+------------+------------+
  | Backtest Total Return       | {bt_unfiltered['total_return']:>9.2%}  | {bt_results['total_return']:>9.2%}  |
  | Backtest Total Trades       | {bt_unfiltered['n_trades']:>9}  | {bt_results['n_trades']:>9}  |
  | Backtest Win Rate           | {bt_unfiltered['win_rate']:>9.1%}  | {bt_results['win_rate']:>9.1%}  |
  | Backtest Profit Factor      | {bt_unfiltered['profit_factor']:>9.2f}  | {bt_results['profit_factor']:>9.2f}  |
  | Backtest Sharpe Ratio       | {bt_unfiltered['sharpe_ratio']:>9.2f}  | {bt_results['sharpe_ratio']:>9.2f}  |
  | Backtest Max Drawdown       | {bt_unfiltered['max_drawdown']:>9.2%}  | {bt_results['max_drawdown']:>9.2%}  |
  | Avg Win                     |  Rs{bt_unfiltered['avg_win']:>7.2f}  |  Rs{bt_results['avg_win']:>7.2f}  |
  | Avg Loss                    |  Rs{bt_unfiltered['avg_loss']:>7.2f}  |  Rs{bt_results['avg_loss']:>7.2f}  |
  +-----------------------------+------------+------------+
""")

    # Save results
    save_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data")
    os.makedirs(save_dir, exist_ok=True)

    results_data = {
        "run_date": datetime.now().isoformat(),
        "meta_threshold": best_threshold,
        "baseline": {
            "accuracy": eval_results["acc_all"],
            "total_signals": eval_results["n_all"],
            "return": bt_unfiltered["total_return"],
            "trades": bt_unfiltered["n_trades"],
            "win_rate": bt_unfiltered["win_rate"],
            "profit_factor": bt_unfiltered["profit_factor"],
            "sharpe": bt_unfiltered["sharpe_ratio"],
        },
        "meta_labeled": {
            "accuracy": eval_results["acc_filtered"],
            "filtered_signals": eval_results["n_filtered"],
            "return": bt_results["total_return"],
            "trades": bt_results["n_trades"],
            "win_rate": bt_results["win_rate"],
            "profit_factor": bt_results["profit_factor"],
            "sharpe": bt_results["sharpe_ratio"],
        },
    }

    with open(os.path.join(save_dir, "meta_backtest_results.json"), "w") as f:
        json.dump(results_data, f, indent=2, default=str)

    # Save models
    predictor.save(settings["model"]["save_dir"])
    meta.save(os.path.join(settings["model"]["save_dir"], "meta"))

    print(f"  Results: data/meta_backtest_results.json")
    print(f"  Models:  {settings['model']['save_dir']}/")
    print(f"\n  DONE!\n")


if __name__ == "__main__":
    main()
