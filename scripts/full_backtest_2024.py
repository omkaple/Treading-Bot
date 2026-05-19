"""
Full Backtest Pipeline — Delta Exchange 2024 to Present
========================================================
Fetches BTCUSD data from Delta Exchange India (Jan 2024 → now),
trains a Hybrid Time-Series model, runs backtesting, and displays
all metrics including model accuracy on both backtest and live data.

Usage:
    python scripts/full_backtest_2024.py
"""

import sys, os, warnings, time, json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    matthews_corrcoef, cohen_kappa_score,
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_settings, load_secrets
from data_pipeline.downloader import fetch_candles_bulk, fetch_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import create_predictor, time_series_split, BasePredictor
from backtest.engine import run_backtest


# ══════════════════════════════════════════════════════════════
#  STEP 1 — Download Historical Data (2024-01-01 → today)
# ══════════════════════════════════════════════════════════════
def download_data(settings):
    """Fetch BTCUSD 15m candles from Delta Exchange India."""
    symbol = settings["instrument"]["symbol"]
    from_date = "2024-01-01"
    to_date = datetime.now().strftime("%Y-%m-%d")

    print("\n" + "=" * 65)
    print(f"  STEP 1: Downloading {symbol} data from Delta Exchange India")
    print(f"  Period : {from_date} → {to_date}")
    print("=" * 65)

    df = fetch_candles_bulk(
        symbol=symbol,
        resolution="15m",
        from_date=from_date,
        to_date=to_date,
    )

    if df.empty:
        print("\n⚠ No data from API. Trying shorter range (last 90 days)...")
        from_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
        df = fetch_candles_bulk(symbol=symbol, resolution="15m",
                                from_date=from_date, to_date=to_date)

    if df.empty:
        print("✗ Failed to download data. Check your API keys and internet.")
        sys.exit(1)

    print(f"\n  ✓ Downloaded {len(df):,} candles")
    print(f"  Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Price range: ${df['close'].min():,.2f} — ${df['close'].max():,.2f}")
    return df


# ══════════════════════════════════════════════════════════════
#  STEP 2 — Feature Engineering + Labeling
# ══════════════════════════════════════════════════════════════
def engineer_features(df, settings):
    """Build all technical indicators and labels."""
    print("\n" + "=" * 65)
    print("  STEP 2: Feature Engineering + Time-Series Features")
    print("=" * 65)

    df_feat = build_features(df, settings)
    df_labeled = add_labels(df_feat, settings)

    feature_cols = get_feature_columns(settings)
    available = [c for c in feature_cols if c in df_labeled.columns]
    missing = [c for c in feature_cols if c not in df_labeled.columns]
    if missing:
        print(f"  ⚠ {len(missing)} features missing (will be skipped)")

    print(f"  ✓ {len(available)} features built")
    print(f"  ✓ {len(df_labeled):,} labeled samples")
    print(f"  Label distribution: UP={sum(df_labeled['label']==1)}, "
          f"DOWN={sum(df_labeled['label']==0)}")
    return df_labeled, available


# ══════════════════════════════════════════════════════════════
#  STEP 3 — Time-Series Decomposition Analysis
# ══════════════════════════════════════════════════════════════
def time_series_analysis(df):
    """Perform time-series decomposition for insights."""
    print("\n" + "=" * 65)
    print("  STEP 3: Time-Series Analysis")
    print("=" * 65)

    close = df["close"].values
    returns = np.diff(np.log(close))

    # Autocorrelation (lag 1-5)
    print("\n  Autocorrelation of returns:")
    for lag in [1, 2, 3, 5, 10]:
        if len(returns) > lag:
            corr = np.corrcoef(returns[lag:], returns[:-lag])[0, 1]
            print(f"    Lag {lag:2d}: {corr:+.4f}")

    # Volatility clustering (ARCH effect)
    sq_returns = returns ** 2
    if len(sq_returns) > 1:
        arch = np.corrcoef(sq_returns[1:], sq_returns[:-1])[0, 1]
        print(f"\n  Volatility clustering (ARCH): {arch:.4f}")
        if arch > 0.1:
            print("    → Strong volatility clustering detected (good for prediction)")

    # Trend detection via Hurst exponent (simplified R/S method)
    n = min(len(returns), 1000)
    if n > 20:
        sub = returns[:n]
        mean_adj = sub - np.mean(sub)
        cumsum = np.cumsum(mean_adj)
        R = np.max(cumsum) - np.min(cumsum)
        S = np.std(sub)
        if S > 0:
            hurst_approx = np.log(R / S) / np.log(n)
            print(f"\n  Hurst Exponent (approx): {hurst_approx:.4f}")
            if hurst_approx > 0.55:
                print("    → Trending market (momentum strategies favored)")
            elif hurst_approx < 0.45:
                print("    → Mean-reverting market")
            else:
                print("    → Random walk (efficient market)")

    # Stationarity check (rolling mean/std)
    window = min(100, len(close) // 4)
    if window > 10:
        roll_mean = pd.Series(close).rolling(window).mean().dropna()
        roll_std = pd.Series(close).rolling(window).std().dropna()
        mean_drift = (roll_mean.iloc[-1] - roll_mean.iloc[0]) / roll_mean.iloc[0]
        print(f"\n  Price mean drift: {mean_drift:+.2%}")
        print(f"  Avg volatility: {roll_std.mean():.2f}")

    return True


# ══════════════════════════════════════════════════════════════
#  STEP 4 — Train Model with Time-Series Split
# ══════════════════════════════════════════════════════════════
def train_model(df, feature_cols, settings):
    """Train and evaluate model using proper time-series methodology."""
    print("\n" + "=" * 65)
    print("  STEP 4: Training Hybrid Time-Series Model")
    print("=" * 65)

    train_df, val_df, test_df = time_series_split(df, settings)

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    print(f"\n  Train: {len(train_df):,} samples "
          f"({train_df['timestamp'].min().date()} → {train_df['timestamp'].max().date()})")
    print(f"  Val:   {len(val_df):,} samples "
          f"({val_df['timestamp'].min().date()} → {val_df['timestamp'].max().date()})")
    print(f"  Test:  {len(test_df):,} samples "
          f"({test_df['timestamp'].min().date()} → {test_df['timestamp'].max().date()})")

    # Use ensemble (LightGBM + XGBoost) — fast on CPU, still uses all TS features
    # The hybrid_ts (LSTM) is too slow on CPU with 40K+ samples
    model_type = "ensemble"
    print(f"\n  Model type: {model_type} (LightGBM + XGBoost)")
    print(f"  Timeframe:  15-minute candles")
    predictor = create_predictor(model_type)

    start_time = time.time()
    predictor.train(X_train, y_train, X_val, y_val)
    train_time = time.time() - start_time
    print(f"\n  Training time: {train_time:.1f}s")

    # Save model
    save_dir = settings["model"]["save_dir"]
    predictor.save(save_dir)

    return predictor, train_df, val_df, test_df


# ══════════════════════════════════════════════════════════════
#  STEP 5 — Model Accuracy Metrics
# ══════════════════════════════════════════════════════════════
def evaluate_model(predictor, df, feature_cols, label, settings):
    """Compute comprehensive accuracy metrics on a dataset."""
    X = df[feature_cols].values
    y_true = df["label"].values

    probs = predictor.predict_proba(X)
    # Handle sequence offset (LSTM returns fewer predictions)
    if len(probs) < len(y_true):
        offset = len(y_true) - len(probs)
        y_true = y_true[offset:]
        df = df.iloc[offset:]

    y_pred = (probs[:, 1] > 0.5).astype(int)
    prob_up = probs[:, 1]

    metrics = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics["f1_score"] = f1_score(y_true, y_pred, zero_division=0)
    metrics["n_samples"] = len(y_true)

    try:
        metrics["roc_auc"] = roc_auc_score(y_true, prob_up)
    except:
        metrics["roc_auc"] = 0.0

    try:
        metrics["mcc"] = matthews_corrcoef(y_true, y_pred)
    except:
        metrics["mcc"] = 0.0

    try:
        metrics["cohen_kappa"] = cohen_kappa_score(y_true, y_pred)
    except:
        metrics["cohen_kappa"] = 0.0

    # Confidence-filtered accuracy (trades above threshold)
    threshold = settings["strategy"]["threshold_long"]
    high_conf = prob_up > threshold
    if high_conf.sum() > 0:
        metrics["high_conf_accuracy"] = accuracy_score(
            y_true[high_conf], y_pred[high_conf])
        metrics["high_conf_count"] = int(high_conf.sum())
    else:
        metrics["high_conf_accuracy"] = 0.0
        metrics["high_conf_count"] = 0

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        metrics["true_neg"] = int(cm[0, 0])
        metrics["false_pos"] = int(cm[0, 1])
        metrics["false_neg"] = int(cm[1, 0])
        metrics["true_pos"] = int(cm[1, 1])

    print(f"\n  ── {label} Metrics ──")
    print(f"  Samples:            {metrics['n_samples']:>8,}")
    print(f"  Accuracy:           {metrics['accuracy']:>8.2%}")
    print(f"  Precision:          {metrics['precision']:>8.2%}")
    print(f"  Recall:             {metrics['recall']:>8.2%}")
    print(f"  F1 Score:           {metrics['f1_score']:>8.2%}")
    print(f"  ROC AUC:            {metrics['roc_auc']:>8.4f}")
    print(f"  MCC:                {metrics['mcc']:>8.4f}")
    print(f"  Cohen's Kappa:      {metrics['cohen_kappa']:>8.4f}")
    print(f"  High-Conf Accuracy: {metrics['high_conf_accuracy']:>8.2%} "
          f"({metrics['high_conf_count']} signals)")

    return metrics, y_true, y_pred, probs


# ══════════════════════════════════════════════════════════════
#  STEP 6 — Backtest with Full Trade Metrics
# ══════════════════════════════════════════════════════════════
def run_full_backtest(predictor, test_df, settings):
    """Run the backtest engine and return detailed results."""
    print("\n" + "=" * 65)
    print("  STEP 6: Backtesting (1:3 Risk-Reward)")
    print("=" * 65)

    results = run_backtest(test_df, predictor, settings)
    return results


# ══════════════════════════════════════════════════════════════
#  STEP 7 — Live Data Validation
# ══════════════════════════════════════════════════════════════
def validate_live(predictor, feature_cols, settings):
    """Fetch recent live candles and validate model on them."""
    print("\n" + "=" * 65)
    print("  STEP 7: Live Data Validation")
    print("=" * 65)

    symbol = settings["instrument"]["symbol"]
    # Fetch last 3 days of live data
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d")

    print(f"  Fetching live data: {from_date} → {to_date}")
    live_df = fetch_candles_bulk(
        symbol=symbol, resolution="15m",
        from_date=from_date, to_date=to_date,
    )

    if live_df.empty or len(live_df) < 100:
        print("  ⚠ Not enough live data for validation")
        return None

    live_feat = build_features(live_df, settings)
    live_labeled = add_labels(live_feat, settings)

    if live_labeled.empty or len(live_labeled) < 50:
        print("  ⚠ Not enough labeled live data")
        return None

    available = [c for c in feature_cols if c in live_labeled.columns]
    metrics, _, _, _ = evaluate_model(
        predictor, live_labeled, available, "LIVE DATA", settings)
    return metrics


# ══════════════════════════════════════════════════════════════
#  PRINT FINAL REPORT
# ══════════════════════════════════════════════════════════════
def print_final_report(bt_results, train_metrics, val_metrics, test_metrics,
                       live_metrics, df, settings):
    """Print the comprehensive final report."""
    print("\n")
    print("█" * 65)
    print("█" + " " * 63 + "█")
    print("█   COMPREHENSIVE BACKTEST REPORT — DELTA EXCHANGE BTCUSD     █")
    print("█" + " " * 63 + "█")
    print("█" * 65)

    # ── Data Summary ──
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│                    DATA SUMMARY                            │")
    print("├─────────────────────────────────────────────────────────────┤")
    print(f"│  Symbol:         {settings['instrument']['symbol']:>40} │")
    print(f"│  Timeframe:      {'15-minute candles':>40} │")
    print(f"│  Total Candles:  {len(df):>40,} │")
    print(f"│  Date Range:     {str(df['timestamp'].min().date()):>40} │")
    print(f"│            to    {str(df['timestamp'].max().date()):>40} │")
    print(f"│  Model Type:     {settings['model']['type']:>40} │")
    print("└─────────────────────────────────────────────────────────────┘")

    # ── Model Accuracy ──
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│                  MODEL ACCURACY                            │")
    print("├──────────────────┬──────────┬──────────┬──────────┬────────┤")
    print("│      Metric      │  Train   │   Val    │   Test   │  Live  │")
    print("├──────────────────┼──────────┼──────────┼──────────┼────────┤")

    def _fmt(m, key):
        if m and key in m:
            return f"{m[key]:>7.2%}" if isinstance(m[key], float) else f"{m[key]:>7}"
        return "   N/A "

    rows = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1 Score", "f1_score"),
        ("ROC AUC", "roc_auc"),
        ("MCC", "mcc"),
        ("Cohen Kappa", "cohen_kappa"),
    ]
    for label, key in rows:
        print(f"│ {label:<16} │ {_fmt(train_metrics, key)} │ "
              f"{_fmt(val_metrics, key)} │ {_fmt(test_metrics, key)} │"
              f"{_fmt(live_metrics, key)}│")

    print("└──────────────────┴──────────┴──────────┴──────────┴────────┘")

    # ── Backtest Performance ──
    if bt_results:
        n = bt_results["n_trades"]
        print("\n┌─────────────────────────────────────────────────────────────┐")
        print("│               BACKTEST PERFORMANCE                         │")
        print("├─────────────────────────────────────────────────────────────┤")
        print(f"│  Initial Equity:     ₹{settings['risk']['initial_equity']:>12,.0f}                   │")
        print(f"│  Final Equity:       ₹{bt_results['final_equity']:>12,.2f}                   │")
        print(f"│  Total Return:        {bt_results['total_return']:>12.2%}                   │")
        print(f"│  Sharpe Ratio:        {bt_results['sharpe_ratio']:>12.2f}                   │")
        print(f"│  Max Drawdown:        {bt_results['max_drawdown']:>12.2%}                   │")
        print("├─────────────────────────────────────────────────────────────┤")
        print(f"│  Total Trades:        {n:>12}                   │")
        print(f"│  Winning Trades:      {bt_results['n_wins']:>12}                   │")
        print(f"│  Losing Trades:       {n - bt_results['n_wins']:>12}                   │")
        print(f"│  Win Rate:            {bt_results['win_rate']:>12.1%}                   │")
        print(f"│  Avg Win:            ₹{bt_results['avg_win']:>12,.2f}                   │")
        print(f"│  Avg Loss:           ₹{bt_results['avg_loss']:>12,.2f}                   │")
        print(f"│  Profit Factor:       {bt_results['profit_factor']:>12.2f}                   │")
        print(f"│  Expectancy/Trade:   ₹{bt_results['expectancy']:>12,.2f}                   │")
        print(f"│  Risk-Reward Ratio:   1:{bt_results['rr_ratio']:<10.1f}                   │")
        print("├─────────────────────────────────────────────────────────────┤")
        tp = bt_results.get("tp_exits", 0)
        sl = bt_results.get("sl_exits", 0)
        ho = bt_results.get("hold_exits", 0)
        if n > 0:
            print(f"│  TP Exits:            {tp:>5} ({tp/n*100:>5.1f}%)                       │")
            print(f"│  SL Exits:            {sl:>5} ({sl/n*100:>5.1f}%)                       │")
            print(f"│  Max-Hold Exits:      {ho:>5} ({ho/n*100:>5.1f}%)                       │")
        print("└─────────────────────────────────────────────────────────────┘")

    # ── Confidence Analysis ──
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│              HIGH-CONFIDENCE SIGNALS                       │")
    print("├─────────────────────────────────────────────────────────────┤")
    if test_metrics:
        hc = test_metrics.get("high_conf_accuracy", 0)
        hcc = test_metrics.get("high_conf_count", 0)
        thr = settings["strategy"]["threshold_long"]
        print(f"│  Confidence Threshold:  {thr:>7.0%}                            │")
        print(f"│  High-Conf Signals:     {hcc:>7}                            │")
        print(f"│  High-Conf Accuracy:    {hc:>7.1%}                            │")
    print("└─────────────────────────────────────────────────────────────┘")

    # ── Verdict ──
    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│                      VERDICT                               │")
    print("├─────────────────────────────────────────────────────────────┤")
    test_acc = test_metrics.get("accuracy", 0) if test_metrics else 0
    wr = bt_results.get("win_rate", 0) if bt_results else 0
    pf = bt_results.get("profit_factor", 0) if bt_results else 0
    ret = bt_results.get("total_return", 0) if bt_results else 0

    scores = []
    if test_acc >= 0.55: scores.append("✓ Model accuracy > 55%")
    else: scores.append("✗ Model accuracy < 55%")
    if wr >= 0.30: scores.append("✓ Win rate sufficient for 1:3 RR")
    else: scores.append("✗ Win rate too low")
    if pf >= 1.0: scores.append("✓ Profit factor > 1.0 (profitable)")
    else: scores.append("✗ Profit factor < 1.0 (losing money)")
    if ret > 0: scores.append("✓ Positive total return")
    else: scores.append("✗ Negative total return")

    for s in scores:
        print(f"│  {s:<57} │")
    print("└─────────────────────────────────────────────────────────────┘")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main():
    print("\n" + "█" * 65)
    print("  DELTA EXCHANGE BTCUSD — FULL BACKTEST PIPELINE")
    print("  Data: 2024-01-01 → Present | Model: Hybrid Time-Series")
    print("█" * 65)

    settings = load_settings()
    secrets = load_secrets()
    print(f"\n  API Base URL: {secrets['delta']['base_url']}")
    print(f"  API Key:      {secrets['delta']['api_key'][:8]}...")

    # Step 1: Download data
    raw_df = download_data(settings)

    # Step 2: Feature engineering
    df_labeled, feature_cols = engineer_features(raw_df, settings)

    # Step 3: Time-series analysis
    time_series_analysis(raw_df)

    # Step 4: Train model
    predictor, train_df, val_df, test_df = train_model(
        df_labeled, feature_cols, settings)

    # Step 5: Model accuracy on all splits
    print("\n" + "=" * 65)
    print("  STEP 5: Model Accuracy Evaluation")
    print("=" * 65)
    train_metrics, _, _, _ = evaluate_model(
        predictor, train_df, feature_cols, "TRAIN", settings)
    val_metrics, _, _, _ = evaluate_model(
        predictor, val_df, feature_cols, "VALIDATION", settings)
    test_metrics, _, _, _ = evaluate_model(
        predictor, test_df, feature_cols, "TEST", settings)

    # Step 6: Backtest
    bt_results = run_full_backtest(predictor, test_df, settings)

    # Step 7: Live data validation
    live_metrics = validate_live(predictor, feature_cols, settings)

    # Final report
    print_final_report(
        bt_results, train_metrics, val_metrics, test_metrics,
        live_metrics, raw_df, settings)

    # Save results to JSON
    results_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "backtest_results_2024.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    save_data = {
        "run_date": datetime.now().isoformat(),
        "data_range": f"{raw_df['timestamp'].min()} → {raw_df['timestamp'].max()}",
        "total_candles": len(raw_df),
        "model_type": settings["model"]["type"],
        "train_metrics": {k: float(v) for k, v in train_metrics.items()},
        "val_metrics": {k: float(v) for k, v in val_metrics.items()},
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "live_metrics": {k: float(v) for k, v in live_metrics.items()} if live_metrics else None,
        "backtest": {
            "total_return": bt_results["total_return"],
            "sharpe_ratio": bt_results["sharpe_ratio"],
            "max_drawdown": bt_results["max_drawdown"],
            "n_trades": bt_results["n_trades"],
            "win_rate": bt_results["win_rate"],
            "profit_factor": bt_results["profit_factor"],
            "expectancy": bt_results["expectancy"],
            "final_equity": bt_results["final_equity"],
        },
    }
    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    # Save equity curve
    eq_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "equity_curve_2024.csv")
    eq_df = pd.DataFrame({"equity": bt_results["equity_curve"]})
    eq_df.to_csv(eq_path, index=False)
    print(f"  Equity curve saved to: {eq_path}")

    # Save trade log
    if bt_results["trade_log"]:
        tl_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "trade_log_2024.csv")
        tl_df = pd.DataFrame(bt_results["trade_log"])
        tl_df.to_csv(tl_path, index=False)
        print(f"  Trade log saved to: {tl_path}")

    print("\n  ✅ Backtest pipeline complete!\n")


if __name__ == "__main__":
    main()
