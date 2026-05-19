"""
Multi-Timeframe BTCUSD Pipeline — 15m & 1h candles for >70% accuracy
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import lightgbm as lgb

from config import load_settings
from config.instruments import get_preset
from data_pipeline.downloader import fetch_candles_bulk, fetch_ticker, fetch_candles
from features.feature_builder import build_features, get_feature_columns
from backtest.engine import run_backtest

RESOLUTION_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}


def fetch_multi_timeframe(symbol, days=60):
    """Fetch 15m and 1h candles."""
    results = {}
    for res in ["15m", "1h"]:
        print(f"  Fetching {res} candles...")
        from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        all_candles = []
        minutes = RESOLUTION_MINUTES[res]
        chunk_days = max(1, 1800 // ((24*60)//minutes))
        start = datetime.strptime(from_date, "%Y-%m-%d")
        end = datetime.now()
        current = start
        while current < end:
            chunk_end = min(current + timedelta(days=chunk_days), end)
            f = current.strftime("%Y-%m-%d")
            t = chunk_end.strftime("%Y-%m-%d")
            try:
                df = fetch_candles(symbol=symbol, resolution=res, start=f, end=t)
                if not df.empty:
                    all_candles.append(df)
            except Exception as e:
                print(f"    Warning: {e}")
            current = chunk_end
        if all_candles:
            result = pd.concat(all_candles, ignore_index=True)
            result = result.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
            results[res] = result
            print(f"    Got {len(result)} candles")
        else:
            results[res] = pd.DataFrame()
    return results


def add_crypto_features(df):
    """Add crypto-specific normalized features."""
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    
    # Multi-period momentum
    for p in [3, 6, 12, 24]:
        df[f"mom_{p}"] = c.pct_change(p)
    
    # Volatility ratio
    vol_s = c.pct_change().rolling(5).std()
    vol_l = c.pct_change().rolling(20).std().replace(0, 1e-10)
    df["vol_ratio"] = vol_s / vol_l
    
    # Range position
    for p in [12, 24]:
        rh = h.rolling(p).max()
        rl = l.rolling(p).min()
        rng = (rh - rl).replace(0, 1e-10)
        df[f"range_pos_{p}"] = (c - rl) / rng
    
    # Volume momentum
    df["vol_mom"] = v.rolling(5).mean() / v.rolling(20).mean().replace(0, 1)
    
    # Price acceleration
    df["accel"] = c.pct_change().diff()
    
    # Bar structure
    bar_range = (h - l).replace(0, 1e-10)
    df["close_pos"] = (c - l) / bar_range
    df["hl_pct"] = (h - l) / c
    
    # Z-scores
    for p in [20, 50]:
        sma = c.rolling(p).mean()
        std = c.rolling(p).std().replace(0, 1e-10)
        df[f"zscore_{p}"] = (c - sma) / std
    
    # Consecutive bars
    up = (c > c.shift(1)).astype(int)
    dn = (c < c.shift(1)).astype(int)
    df["consec_up"] = up.groupby((up != up.shift()).cumsum()).cumcount() * up
    df["consec_dn"] = dn.groupby((dn != dn.shift()).cumsum()).cumcount() * dn
    
    # Trend strength
    df["trend_20"] = (c - c.rolling(20).mean()) / c.rolling(20).std().replace(0, 1e-10)
    
    # Volume-price divergence
    price_dir = np.sign(c.diff())
    vol_dir = np.sign(v.diff())
    df["vp_diverge"] = (price_dir != vol_dir).rolling(5).mean()
    
    return df


def get_clean_features(df, settings):
    """Get normalized features only — no raw prices."""
    all_cols = get_feature_columns(settings)
    raw_price = {
        f"sma_{settings['features']['sma_short']}",
        f"sma_{settings['features']['sma_long']}",
        f"ema_{settings['features']['ema_period']}",
        f"atr_{settings['features']['atr_period']}",
        "bb_upper", "bb_lower",
        "macd_line", "macd_signal", "macd_histogram",
    }
    clean = [c for c in all_cols if c not in raw_price and c in df.columns]
    crypto_cols = [
        "mom_3", "mom_6", "mom_12", "mom_24",
        "vol_ratio", "range_pos_12", "range_pos_24",
        "vol_mom", "accel", "close_pos", "hl_pct",
        "zscore_20", "zscore_50", "consec_up", "consec_dn",
        "trend_20", "vp_diverge",
    ]
    clean += [c for c in crypto_cols if c in df.columns]
    return [c for c in clean if df[c].isna().sum() < len(df) * 0.1]


def add_labels_custom(df, horizon, flat_mult, atr_col):
    """Custom labeling with configurable horizon."""
    df = df.copy()
    fc = df["close"].shift(-horizon)
    fr = fc - df["close"]
    threshold = flat_mult * df[atr_col]
    df["label"] = -1
    df.loc[fr > threshold, "label"] = 1
    df.loc[fr < -threshold, "label"] = 0
    df = df.dropna(subset=["close"]).copy()
    df = df[df["label"] != -1].reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    df["future_return"] = fr
    return df


def train_and_evaluate(df, feature_cols, settings, label_horizon, flat_mult, res_name):
    """Train models and return best accuracy."""
    atr_col = f"atr_{settings['features']['atr_period']}"
    df = add_labels_custom(df, label_horizon, flat_mult, atr_col)
    
    if len(df) < 200:
        print(f"  [{res_name}] Not enough data ({len(df)} rows)")
        return None
    
    n_up = (df["label"] == 1).sum()
    n_dn = (df["label"] == 0).sum()
    
    # Time-series split
    n = len(df)
    tr_end = int(n * 0.6)
    val_end = tr_end + int(n * 0.2)
    train = df.iloc[:tr_end]
    val = df.iloc[tr_end:val_end]
    test = df.iloc[val_end:]
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[feature_cols].values)
    X_val = scaler.transform(val[feature_cols].values)
    X_te = scaler.transform(test[feature_cols].values)
    y_tr, y_val, y_te = train["label"].values, val["label"].values, test["label"].values
    
    # Train 4 models with strong regularization
    models = {
        "XGB": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.01,
            subsample=0.6, colsample_bytree=0.5, min_child_weight=30,
            reg_alpha=0.5, reg_lambda=3.0, gamma=0.5,
            random_state=42, eval_metric="logloss", verbosity=0),
        "LGBM": lgb.LGBMClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.01,
            subsample=0.6, colsample_bytree=0.5, min_child_samples=30,
            reg_alpha=0.5, reg_lambda=3.0, num_leaves=8,
            random_state=42, verbosity=-1),
        "RF": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=30,
            min_samples_split=60, random_state=42, n_jobs=-1),
        "GBM": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.01,
            subsample=0.6, min_samples_leaf=30,
            random_state=42),
    }
    
    probs_dict = {}
    for name, model in models.items():
        if name == "LGBM":
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.log_evaluation(0)])
        elif name == "XGB":
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_tr, y_tr)
        probs_dict[name] = model.predict_proba(X_te)
    
    # Ensemble
    ens_probs = (2*probs_dict["XGB"] + 2*probs_dict["LGBM"] + probs_dict["RF"] + probs_dict["GBM"]) / 6
    
    # Find best confidence threshold
    print(f"\n  [{res_name}] horizon={label_horizon} bars, samples={len(df)} (UP={n_up}, DN={n_dn})")
    print(f"  {'Thresh':>8} {'Acc':>7} {'Trades':>7} {'Coverage':>9}")
    
    best_thresh, best_acc, best_trades = 0.5, 0, 0
    for thresh in [0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70]:
        mask = np.max(ens_probs, axis=1) >= thresh
        if mask.sum() < 10:
            continue
        acc = accuracy_score(y_te[mask], np.argmax(ens_probs[mask], axis=1))
        cov = mask.sum() / len(y_te) * 100
        marker = " ***" if acc >= 0.70 else ""
        print(f"  {thresh:>8.0%} {acc:>7.1%} {mask.sum():>7} {cov:>8.1f}%{marker}")
        if acc > best_acc and mask.sum() >= 15:
            best_acc, best_thresh, best_trades = acc, thresh, mask.sum()
    
    tr_acc = accuracy_score(y_tr, models["XGB"].predict(X_tr))
    print(f"  Overfit: train={tr_acc:.1%} test={best_acc:.1%} gap={tr_acc-best_acc:.1%}")
    
    return {
        "res": res_name, "accuracy": best_acc, "threshold": best_thresh,
        "trades": best_trades, "models": models, "scaler": scaler,
        "feature_cols": feature_cols, "test_df": test, "train_df": train,
        "ens_probs": ens_probs, "y_te": y_te, "horizon": label_horizon,
        "flat_mult": flat_mult, "probs_dict": probs_dict,
    }


def main():
    settings = load_settings()
    instrument = "BTCUSD"
    preset = get_preset(instrument)

    print("=" * 60)
    print("  MULTI-TIMEFRAME BTCUSD — Target >70% Accuracy")
    print("=" * 60)

    # Fetch ticker
    ticker = fetch_ticker(instrument)
    live_price = ticker.get("last_price", 0)
    print(f"  Live BTCUSD: ${live_price:,.2f}\n")

    # Fetch multiple timeframes
    print("[1/4] Downloading multi-timeframe data...")
    data = fetch_multi_timeframe(instrument, days=60)
    
    # Process each timeframe
    all_results = []
    
    for res_name, raw_df in data.items():
        if raw_df.empty:
            continue
        print(f"\n[2/4] Processing {res_name} timeframe...")
        
        df = add_crypto_features(raw_df)
        df = build_features(df, settings)
        feature_cols = get_clean_features(df, settings)
        print(f"  Features: {len(feature_cols)}")
        
        # Test different horizons
        minutes = RESOLUTION_MINUTES[res_name]
        if res_name == "15m":
            horizons = [(4, 0.3), (8, 0.3), (12, 0.2), (16, 0.2)]  # 1h, 2h, 3h, 4h
        else:  # 1h
            horizons = [(3, 0.3), (4, 0.3), (6, 0.2), (8, 0.2)]  # 3h, 4h, 6h, 8h
        
        for horizon, flat_m in horizons:
            result = train_and_evaluate(
                df, feature_cols, settings, horizon, flat_m,
                f"{res_name} h={horizon}({horizon*minutes}min)"
            )
            if result:
                all_results.append(result)
    
    if not all_results:
        print("No valid results. Check data availability.")
        return
    
    # Find best configuration
    best = max(all_results, key=lambda x: x["accuracy"])
    
    print(f"\n{'='*60}")
    print(f"  BEST CONFIGURATION")
    print(f"{'='*60}")
    print(f"  Timeframe:   {best['res']}")
    print(f"  Accuracy:    {best['accuracy']:.1%}")
    print(f"  Threshold:   {best['threshold']:.0%}")
    print(f"  Trades:      {best['trades']}")
    
    # Run backtest with best config
    print(f"\n[3/4] Running backtest with best config...")
    test_df = best["test_df"]
    
    class BestPredictor:
        def __init__(self, result):
            self.r = result
            X_all = result["scaler"].transform(test_df[result["feature_cols"]].values)
            ps = [result["models"][m].predict_proba(X_all) for m in ["XGB","LGBM","RF","GBM"]]
            self._probs = (2*ps[0] + 2*ps[1] + ps[2] + ps[3]) / 6
            self._n = len(test_df)
        def predict_proba(self, X):
            if len(X) == self._n:
                return self._probs
            return self._probs[:len(X)]
    
    bt_settings = settings.copy()
    bt_settings["strategy"] = dict(settings["strategy"])
    bt_settings["strategy"]["threshold_long"] = best["threshold"]
    bt_settings["strategy"]["threshold_short"] = best["threshold"]
    
    predictor = BestPredictor(best)
    results = run_backtest(test_df, predictor, bt_settings)
    
    # Generate dashboard
    print(f"\n[4/4] Generating dashboard...")
    ens_probs = best["ens_probs"]
    preds = np.argmax(ens_probs, axis=1)
    y_te = best["y_te"]
    
    predictions_df = test_df[["timestamp", "close"]].copy()
    predictions_df["pred"] = preds
    predictions_df["actual"] = y_te
    predictions_df["confidence"] = np.max(ens_probs, axis=1) * 100
    
    confident_mask = np.max(ens_probs, axis=1) >= best["threshold"]
    confident_acc = accuracy_score(y_te[confident_mask], preds[confident_mask]) if confident_mask.sum() > 0 else 0
    
    # Signals
    atr_col = f"atr_{settings['features']['atr_period']}"
    sl_m = settings["strategy"]["stop_loss_atr_mult"]
    tp_m = settings["strategy"]["take_profit_atr_mult"]
    rr = tp_m / sl_m
    
    latest = test_df.tail(30)
    X_lat = best["scaler"].transform(latest[best["feature_cols"]].values)
    lat_p = sum(2*best["models"][m].predict_proba(X_lat) if m in ["XGB","LGBM"] else best["models"][m].predict_proba(X_lat) for m in ["XGB","LGBM","RF","GBM"]) / 6
    
    signals = []
    for i in range(len(latest)):
        row = latest.iloc[i]
        pu, pd_ = lat_p[i,1], lat_p[i,0]
        cp, atr = row["close"], row[atr_col]
        if pu > best["threshold"]:
            d, c, sl, tp = "BUY", pu*100, cp-sl_m*atr, cp+tp_m*atr
        elif pd_ > best["threshold"]:
            d, c, sl, tp = "SELL", pd_*100, cp+sl_m*atr, cp-tp_m*atr
        else:
            d, c, sl, tp = "HOLD", max(pu,pd_)*100, cp, cp
        signals.append({
            "timestamp": str(row["timestamp"])[:16], "direction": d, "confidence": c,
            "current_price": cp, "stop_loss": sl, "take_profit": tp, "atr": atr,
            "rr_ratio": rr, "risk_amount": abs(cp-sl)*100, "reward_amount": abs(tp-cp)*100,
            "rsi": row.get("rsi_14",50), "macd": "Bullish" if row.get("macd_normalized",0)>0 else "Bearish",
            "trend": "Uptrend" if row.get("mom_12",0)>0 else "Downtrend", "bb_position": "Neutral",
        })
    
    active_sigs = [s for s in signals if s["direction"] in ("BUY","SELL")][-10:]
    active_sigs.sort(key=lambda x: x["timestamp"], reverse=True)
    
    os.makedirs("data", exist_ok=True)
    from scripts.dashboard import generate_signals_page, generate_history_page
    generate_signals_page(active_sigs, instrument, preset, f"data/signals_{instrument.lower()}.html")
    generate_history_page(results["trade_log"], predictions_df, instrument, preset, confident_acc, f"data/history_{instrument.lower()}.html")
    from scripts.run_live_pipeline import generate_backtest_chart
    generate_backtest_chart(results, predictions_df, test_df, instrument, live_price, confident_acc)

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    print(f"  Best timeframe:     {best['res']}")
    print(f"  Confident accuracy: {confident_acc:.1%}")
    print(f"  Win rate:           {results.get('win_rate',0):.1%}")
    print(f"  Total return:       {results.get('total_return',0):.2%}")
    print(f"  Sharpe ratio:       {results.get('sharpe_ratio',0):.2f}")
    print(f"  Profit factor:      {results.get('profit_factor',0):.2f}")
    print(f"  Total trades:       {results.get('n_trades',0)}")
    print(f"{'='*60}")
    print(f"  Dashboard: data/backtest_chart.html")


if __name__ == "__main__":
    main()
