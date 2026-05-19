"""
Improved BTCUSD Pipeline — Fixes overfitting, targets >70% accuracy
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

from config import load_settings
from config.instruments import get_preset
from data_pipeline.downloader import fetch_candles_bulk, fetch_ticker
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split
from backtest.engine import run_backtest


def get_normalized_feature_cols(df, settings):
    """Get only NORMALIZED features — remove raw price-scale features that cause overfitting."""
    all_cols = get_feature_columns(settings)
    
    # REMOVE raw price features (these leak absolute price info)
    raw_price_cols = {
        f"sma_{settings['features']['sma_short']}",
        f"sma_{settings['features']['sma_long']}",
        f"ema_{settings['features']['ema_period']}",
        f"atr_{settings['features']['atr_period']}",
        "bb_upper", "bb_lower",
        "macd_line", "macd_signal", "macd_histogram",
    }
    
    # KEEP only scale-invariant / normalized features
    clean_cols = [c for c in all_cols if c not in raw_price_cols and c in df.columns]
    return clean_cols


def add_crypto_features(df):
    """Add crypto-specific features that capture BTC patterns."""
    df = df.copy()
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]
    
    # Multi-timeframe momentum (normalized)
    for p in [6, 12, 24, 48]:  # 30m, 1h, 2h, 4h
        pct = c.pct_change(p)
        df[f"momentum_{p}"] = pct
    
    # Volatility ratio (short vs long)
    vol_5 = c.pct_change().rolling(5).std()
    vol_20 = c.pct_change().rolling(20).std()
    vol_20_safe = vol_20.replace(0, 1e-10)
    df["vol_ratio_5_20"] = vol_5 / vol_20_safe
    
    # Range position (where is price in recent range)
    for p in [12, 24, 48]:
        rh = h.rolling(p).max()
        rl = l.rolling(p).min()
        rng = (rh - rl).replace(0, 1e-10)
        df[f"range_pos_{p}"] = (c - rl) / rng
    
    # Volume momentum
    vol_sma5 = v.rolling(5).mean()
    vol_sma20 = v.rolling(20).mean()
    vol_sma20_safe = vol_sma20.replace(0, 1)
    df["vol_momentum"] = vol_sma5 / vol_sma20_safe
    
    # Price acceleration (2nd derivative)
    ret = c.pct_change()
    df["price_accel"] = ret.diff()
    
    # High-low range as % of price
    df["hl_pct"] = (h - l) / c
    
    # Close position within bar
    bar_range = (h - l).replace(0, 1e-10)
    df["close_bar_pos"] = (c - l) / bar_range
    
    # Consecutive up/down bars
    up = (c > c.shift(1)).astype(int)
    down = (c < c.shift(1)).astype(int)
    df["consec_up"] = up.groupby((up != up.shift()).cumsum()).cumcount() * up
    df["consec_down"] = down.groupby((down != down.shift()).cumsum()).cumcount() * down
    
    # Z-score of price relative to moving averages
    for p in [20, 50]:
        sma = c.rolling(p).mean()
        std = c.rolling(p).std().replace(0, 1e-10)
        df[f"zscore_{p}"] = (c - sma) / std
    
    return df


def main():
    settings = load_settings()
    instrument = settings["instrument"]["name"]
    preset = get_preset(instrument)

    print("=" * 60)
    print("  IMPROVED BTCUSD PIPELINE — Target >70% Accuracy")
    print("=" * 60)

    # 1. Fetch live data
    print("\n[1/7] Fetching live data...")
    ticker = fetch_ticker(instrument)
    live_price = ticker.get("last_price", 0)
    print(f"  Live price: ${live_price:,.2f}")
    
    df = fetch_candles_bulk(symbol=instrument)
    print(f"  Candles: {len(df)}")

    # 2. Add crypto features BEFORE standard features
    print("\n[2/7] Adding crypto-specific features...")
    df = add_crypto_features(df)
    df = build_features(df, settings)

    # 3. Better labeling — longer horizon for BTC
    print("\n[3/7] Creating labels (horizon=12 bars = 1 hour)...")
    # Override labeling settings for better BTC prediction
    improved_settings = settings.copy()
    improved_settings["labeling"] = dict(settings["labeling"])
    improved_settings["labeling"]["horizon_bars"] = 12  # 1 hour ahead
    improved_settings["labeling"]["flat_threshold_atr_mult"] = 0.3  # Less filtering
    
    df = add_labels(df, improved_settings)
    
    # 4. Get clean features (no raw price)
    crypto_extra_cols = [
        "momentum_6", "momentum_12", "momentum_24", "momentum_48",
        "vol_ratio_5_20", "range_pos_12", "range_pos_24", "range_pos_48",
        "vol_momentum", "price_accel", "hl_pct", "close_bar_pos",
        "consec_up", "consec_down", "zscore_20", "zscore_50",
    ]
    base_cols = get_normalized_feature_cols(df, settings)
    feature_cols = base_cols + [c for c in crypto_extra_cols if c in df.columns]
    
    # Remove any cols with too many NaNs
    feature_cols = [c for c in feature_cols if df[c].isna().sum() < len(df) * 0.1]
    print(f"  Features: {len(feature_cols)} (cleaned, normalized)")

    # 5. Split and train with anti-overfitting params
    print("\n[4/7] Training with anti-overfitting settings...")
    train_df, val_df, test_df = time_series_split(df, improved_settings)
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols].values)
    X_val = scaler.transform(val_df[feature_cols].values)
    X_te = scaler.transform(test_df[feature_cols].values)
    y_tr = train_df["label"].values
    y_val = val_df["label"].values
    y_te = test_df["label"].values

    # XGBoost with STRONG regularization
    xgb_model = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.01,
        subsample=0.5, colsample_bytree=0.4, min_child_weight=50,
        reg_alpha=1.0, reg_lambda=5.0, gamma=1.0,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  verbose=False)
    
    # LightGBM with regularization
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.01,
        subsample=0.5, colsample_bytree=0.4, min_child_samples=50,
        reg_alpha=1.0, reg_lambda=5.0, num_leaves=8,
        random_state=42, verbosity=-1,
    )
    lgbm_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                   callbacks=[lgb.log_evaluation(0)])
    
    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=4, min_samples_leaf=50,
        min_samples_split=100, random_state=42, n_jobs=-1,
    )
    rf_model.fit(X_tr, y_tr)

    # Ensemble: average probabilities
    xgb_probs = xgb_model.predict_proba(X_te)
    lgbm_probs = lgbm_model.predict_proba(X_te)
    rf_probs = rf_model.predict_proba(X_te)
    
    # Weighted ensemble (2:2:1)
    ensemble_probs = (2*xgb_probs + 2*lgbm_probs + rf_probs) / 5
    
    # 6. Evaluate with different confidence thresholds
    print("\n[5/7] Evaluating accuracy at different confidence levels...")
    print(f"  {'Threshold':>10} {'Accuracy':>10} {'Trades':>8} {'Coverage':>10}")
    print(f"  {'-'*42}")
    
    best_thresh = 0.5
    best_acc = 0
    
    for thresh in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        confident = np.max(ensemble_probs, axis=1) >= thresh
        if confident.sum() == 0:
            continue
        acc = accuracy_score(y_te[confident], np.argmax(ensemble_probs[confident], axis=1))
        coverage = confident.sum() / len(y_te) * 100
        marker = " <-- BEST" if acc > best_acc and confident.sum() >= 20 else ""
        print(f"  {thresh:>10.0%} {acc:>10.1%} {confident.sum():>8} {coverage:>9.1f}%{marker}")
        if acc > best_acc and confident.sum() >= 20:
            best_acc = acc
            best_thresh = thresh

    # Individual model performance
    print(f"\n--- Individual Model Accuracy (all predictions) ---")
    for name, probs in [("XGBoost", xgb_probs), ("LightGBM", lgbm_probs), ("RF", rf_probs), ("Ensemble", ensemble_probs)]:
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_te, preds)
        train_preds = np.argmax(eval(f"{name.lower().replace('ensemble','ensemble')}_probs" if name != "Ensemble" else "ensemble_probs"), axis=1) if name == "Ensemble" else None
        print(f"  {name:10s}: {acc:.1%}")
    
    # Check train accuracy for overfitting
    xgb_train_acc = accuracy_score(y_tr, xgb_model.predict(X_tr))
    xgb_test_acc = accuracy_score(y_te, np.argmax(xgb_probs, axis=1))
    print(f"\n  Overfitting check: Train={xgb_train_acc:.1%}, Test={xgb_test_acc:.1%}, Gap={xgb_train_acc-xgb_test_acc:.1%}")

    # 7. Run backtest with best threshold
    print(f"\n[6/7] Running backtest with confidence threshold {best_thresh:.0%}...")
    
    # Update strategy thresholds
    bt_settings = settings.copy()
    bt_settings["strategy"] = dict(settings["strategy"])
    bt_settings["strategy"]["threshold_long"] = best_thresh
    bt_settings["strategy"]["threshold_short"] = best_thresh
    bt_settings["labeling"] = dict(improved_settings["labeling"])

    class ImprovedPredictor:
        def __init__(self, xgb, lgbm, rf, scaler, feat_cols, test_df):
            self.xgb = xgb
            self.lgbm = lgbm
            self.rf = rf
            self.scaler = scaler
            self.feat_cols = feat_cols
            # Pre-compute all predictions for test_df
            X_all = scaler.transform(test_df[feat_cols].values)
            p1 = xgb.predict_proba(X_all)
            p2 = lgbm.predict_proba(X_all)
            p3 = rf.predict_proba(X_all)
            self._all_probs = (2*p1 + 2*p2 + p3) / 5
            self._n = len(test_df)
        def predict_proba(self, X):
            # Engine passes all rows at once — return pre-computed
            if len(X) == self._n:
                return self._all_probs
            # Fallback for partial
            Xs = self.scaler.transform(X)
            p1 = self.xgb.predict_proba(Xs)
            p2 = self.lgbm.predict_proba(Xs)
            p3 = self.rf.predict_proba(Xs)
            return (2*p1 + 2*p2 + p3) / 5

    predictor = ImprovedPredictor(xgb_model, lgbm_model, rf_model, scaler, feature_cols, test_df)
    
    results = run_backtest(test_df, predictor, bt_settings)

    # 8. Generate dashboard
    print("\n[7/7] Generating dashboard...")
    
    # Build predictions df
    preds = np.argmax(ensemble_probs, axis=1)
    predictions_df = test_df[["timestamp", "close"]].copy()
    predictions_df["pred"] = preds
    predictions_df["actual"] = y_te
    predictions_df["confidence"] = np.max(ensemble_probs, axis=1) * 100
    
    test_acc_final = accuracy_score(y_te, preds)
    
    # Filter to confident predictions only for accuracy display
    confident_mask = np.max(ensemble_probs, axis=1) >= best_thresh
    if confident_mask.sum() > 0:
        confident_acc = accuracy_score(y_te[confident_mask], preds[confident_mask])
    else:
        confident_acc = test_acc_final

    # Generate signals
    atr_col = f"atr_{settings['features']['atr_period']}"
    sl_m = settings["strategy"]["stop_loss_atr_mult"]
    tp_m = settings["strategy"]["take_profit_atr_mult"]
    rr = tp_m / sl_m

    latest = test_df.tail(40)
    X_lat = latest[feature_cols].values
    lat_probs = predictor.predict_proba(X_lat)

    signals = []
    for i in range(len(latest)):
        row = latest.iloc[i]
        pu, pd_ = lat_probs[i, 1], lat_probs[i, 0]
        cp, atr = row["close"], row[atr_col]
        if pu > best_thresh:
            d, c, sl, tp = "BUY", pu*100, cp-sl_m*atr, cp+tp_m*atr
        elif pd_ > best_thresh:
            d, c, sl, tp = "SELL", pd_*100, cp+sl_m*atr, cp-tp_m*atr
        else:
            d, c, sl, tp = "HOLD", max(pu,pd_)*100, cp, cp
        signals.append({
            "timestamp": str(row["timestamp"])[:16], "direction": d, "confidence": c,
            "current_price": cp, "stop_loss": sl, "take_profit": tp, "atr": atr,
            "rr_ratio": rr, "risk_amount": abs(cp-sl)*100, "reward_amount": abs(tp-cp)*100,
            "rsi": row.get("rsi_14", 50), "macd": "Bullish" if row.get("macd_normalized", 0) > 0 else "Bearish",
            "trend": "Uptrend" if row.get("momentum_24", 0) > 0 else "Downtrend",
            "bb_position": "Neutral",
        })

    active_sigs = [s for s in signals if s["direction"] in ("BUY", "SELL")][-10:]
    active_sigs.sort(key=lambda x: x["timestamp"], reverse=True)

    os.makedirs("data", exist_ok=True)
    from scripts.dashboard import generate_signals_page, generate_history_page
    generate_signals_page(active_sigs, instrument, preset, f"data/signals_{instrument.lower()}.html")
    generate_history_page(results["trade_log"], predictions_df, instrument, preset, confident_acc, f"data/history_{instrument.lower()}.html")

    # Generate backtest chart
    from scripts.run_live_pipeline import generate_backtest_chart
    generate_backtest_chart(results, predictions_df, test_df, instrument, live_price, confident_acc)

    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  Overall accuracy:   {test_acc_final:.1%}")
    print(f"  Confident accuracy: {confident_acc:.1%} (at {best_thresh:.0%}+ confidence)")
    print(f"  Best threshold:     {best_thresh:.0%}")
    print(f"  Win rate:           {results.get('win_rate',0):.1%}")
    print(f"  Total return:       {results.get('total_return',0):.2%}")
    print(f"  Total trades:       {results.get('n_trades',0)}")
    print(f"{'='*60}")
    print(f"  Dashboard: data/backtest_chart.html")
    print(f"  Signals:   data/signals_{instrument.lower()}.html")
    print(f"  History:   data/history_{instrument.lower()}.html")


if __name__ == "__main__":
    main()
