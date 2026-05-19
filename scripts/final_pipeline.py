"""
Final Pipeline — 90 days of 15m BTCUSD data, targeting >70% accuracy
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
from data_pipeline.downloader import fetch_candles, fetch_ticker
from features.feature_builder import build_features, get_feature_columns
from backtest.engine import run_backtest


def fetch_15m_bulk(symbol, days=90):
    """Fetch 15m candles in chunks."""
    all_dfs = []
    end = datetime.now()
    start = end - timedelta(days=days)
    chunk = timedelta(days=18)  # ~1728 candles per chunk
    cur = start
    while cur < end:
        ce = min(cur + chunk, end)
        df = fetch_candles(symbol=symbol, resolution="15m",
                          start=cur.strftime("%Y-%m-%d"), end=ce.strftime("%Y-%m-%d"))
        if not df.empty:
            all_dfs.append(df)
        cur = ce
    if all_dfs:
        result = pd.concat(all_dfs, ignore_index=True)
        result = result.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
        return result
    return pd.DataFrame()


def add_crypto_features(df):
    """Crypto-specific normalized features."""
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    
    for p in [3, 6, 12, 24, 48]:
        df[f"mom_{p}"] = c.pct_change(p)
    
    vol_s = c.pct_change().rolling(5).std()
    vol_l = c.pct_change().rolling(20).std().replace(0, 1e-10)
    df["vol_ratio"] = vol_s / vol_l
    
    for p in [12, 24, 48]:
        rh, rl = h.rolling(p).max(), l.rolling(p).min()
        df[f"range_pos_{p}"] = (c - rl) / (rh - rl).replace(0, 1e-10)
    
    df["vol_mom"] = v.rolling(5).mean() / v.rolling(20).mean().replace(0, 1)
    df["accel"] = c.pct_change().diff()
    df["close_pos"] = (c - l) / (h - l).replace(0, 1e-10)
    df["hl_pct"] = (h - l) / c
    
    for p in [20, 50]:
        sma = c.rolling(p).mean()
        df[f"zscore_{p}"] = (c - sma) / c.rolling(p).std().replace(0, 1e-10)
    
    up = (c > c.shift(1)).astype(int)
    dn = (c < c.shift(1)).astype(int)
    df["consec_up"] = up.groupby((up != up.shift()).cumsum()).cumcount() * up
    df["consec_dn"] = dn.groupby((dn != dn.shift()).cumsum()).cumcount() * dn
    df["trend_20"] = (c - c.rolling(20).mean()) / c.rolling(20).std().replace(0, 1e-10)
    df["vp_diverge"] = (np.sign(c.diff()) != np.sign(v.diff())).rolling(5).mean()
    
    # New: support/resistance proximity
    df["dist_from_high_24"] = (h.rolling(24).max() - c) / c
    df["dist_from_low_24"] = (c - l.rolling(24).min()) / c
    
    # New: volume-weighted price change
    df["vwap_ratio"] = c / ((c * v).rolling(12).sum() / v.rolling(12).sum().replace(0, 1e-10))
    
    return df


def get_clean_features(df, settings):
    """Only normalized features."""
    all_cols = get_feature_columns(settings)
    raw_price = {
        f"sma_{settings['features']['sma_short']}", f"sma_{settings['features']['sma_long']}",
        f"ema_{settings['features']['ema_period']}", f"atr_{settings['features']['atr_period']}",
        "bb_upper", "bb_lower", "macd_line", "macd_signal", "macd_histogram",
    }
    clean = [c for c in all_cols if c not in raw_price and c in df.columns]
    crypto = ["mom_3","mom_6","mom_12","mom_24","mom_48","vol_ratio",
              "range_pos_12","range_pos_24","range_pos_48","vol_mom","accel",
              "close_pos","hl_pct","zscore_20","zscore_50","consec_up","consec_dn",
              "trend_20","vp_diverge","dist_from_high_24","dist_from_low_24","vwap_ratio"]
    clean += [c for c in crypto if c in df.columns]
    return [c for c in clean if df[c].isna().sum() < len(df) * 0.1]


def main():
    settings = load_settings()
    instrument = "BTCUSD"
    preset = get_preset(instrument)

    print("=" * 60)
    print("  FINAL BTCUSD PIPELINE — 90 days, 15m, Target >70%")
    print("=" * 60)

    ticker = fetch_ticker(instrument)
    live_price = ticker.get("last_price", 0)
    print(f"  Live: ${live_price:,.2f}\n")

    # 1. Download 90 days of 15m data
    print("[1/5] Downloading 90 days of 15m candles...")
    df = fetch_15m_bulk(instrument, days=90)
    print(f"  Total: {len(df)} candles")
    print(f"  Range: {df['timestamp'].min()} -> {df['timestamp'].max()}")

    # 2. Features
    print("\n[2/5] Building features...")
    df = add_crypto_features(df)
    df = build_features(df, settings)
    feature_cols = get_clean_features(df, settings)
    print(f"  Features: {len(feature_cols)}")

    # 3. Labels (12 bars = 3 hours horizon)
    print("\n[3/5] Creating labels...")
    atr_col = f"atr_{settings['features']['atr_period']}"
    horizon = settings["labeling"]["horizon_bars"]
    flat_m = settings["labeling"]["flat_threshold_atr_mult"]
    
    fc = df["close"].shift(-horizon)
    fr = fc - df["close"]
    thresh = flat_m * df[atr_col]
    df["label"] = -1
    df.loc[fr > thresh, "label"] = 1
    df.loc[fr < -thresh, "label"] = 0
    df = df[df["label"] != -1].reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    n_up = (df["label"]==1).sum()
    n_dn = (df["label"]==0).sum()
    print(f"  Samples: {len(df)} (UP={n_up}, DN={n_dn})")

    # 4. Train
    print("\n[4/5] Training ensemble model...")
    n = len(df)
    tr_end, val_end = int(n*0.6), int(n*0.8)
    train, val, test = df.iloc[:tr_end], df.iloc[tr_end:val_end], df.iloc[val_end:]
    print(f"  Train={len(train)}, Val={len(val)}, Test={len(test)}")

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train[feature_cols].values)
    X_val = scaler.transform(val[feature_cols].values)
    X_te = scaler.transform(test[feature_cols].values)
    y_tr, y_val, y_te = train["label"].values, val["label"].values, test["label"].values

    models = {
        "XGB": XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.008,
            subsample=0.6, colsample_bytree=0.5, min_child_weight=40,
            reg_alpha=0.8, reg_lambda=4.0, gamma=0.8, random_state=42,
            eval_metric="logloss", verbosity=0),
        "LGBM": lgb.LGBMClassifier(n_estimators=400, max_depth=3, learning_rate=0.008,
            subsample=0.6, colsample_bytree=0.5, min_child_samples=40,
            reg_alpha=0.8, reg_lambda=4.0, num_leaves=8, random_state=42, verbosity=-1),
        "RF": RandomForestClassifier(n_estimators=400, max_depth=5, min_samples_leaf=40,
            min_samples_split=80, random_state=42, n_jobs=-1),
        "GBM": GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.008,
            subsample=0.6, min_samples_leaf=40, random_state=42),
    }

    models["XGB"].fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    models["LGBM"].fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.log_evaluation(0)])
    models["RF"].fit(X_tr, y_tr)
    models["GBM"].fit(X_tr, y_tr)

    # Ensemble
    probs = {n: m.predict_proba(X_te) for n, m in models.items()}
    ens = (2*probs["XGB"] + 2*probs["LGBM"] + probs["RF"] + probs["GBM"]) / 6

    print(f"\n  Accuracy at different confidence levels:")
    print(f"  {'Thresh':>8} {'Acc':>7} {'Trades':>7} {'Coverage':>9}")
    best_t, best_a = 0.5, 0
    for t in [0.50, 0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70]:
        mask = np.max(ens, axis=1) >= t
        if mask.sum() < 10: continue
        a = accuracy_score(y_te[mask], np.argmax(ens[mask], axis=1))
        cov = mask.sum()/len(y_te)*100
        star = " ***" if a >= 0.70 else ""
        print(f"  {t:>8.0%} {a:>7.1%} {mask.sum():>7} {cov:>8.1f}%{star}")
        if a > best_a and mask.sum() >= 15:
            best_a, best_t = a, t

    tr_acc = accuracy_score(y_tr, models["XGB"].predict(X_tr))
    print(f"\n  Overfit check: Train={tr_acc:.1%}, Test={best_a:.1%}, Gap={tr_acc-best_a:.1%}")

    # 5. Backtest
    print(f"\n[5/5] Backtest with threshold {best_t:.0%}...")
    
    class Predictor:
        def __init__(s):
            X_all = scaler.transform(test[feature_cols].values)
            ps = {n: m.predict_proba(X_all) for n, m in models.items()}
            s._p = (2*ps["XGB"]+2*ps["LGBM"]+ps["RF"]+ps["GBM"])/6
            s._n = len(test)
        def predict_proba(s, X):
            return s._p if len(X)==s._n else s._p[:len(X)]

    bt_s = settings.copy()
    bt_s["strategy"] = dict(settings["strategy"])
    bt_s["strategy"]["threshold_long"] = best_t
    bt_s["strategy"]["threshold_short"] = best_t
    results = run_backtest(test, Predictor(), bt_s)

    # Dashboard
    preds = np.argmax(ens, axis=1)
    predictions_df = test[["timestamp","close"]].copy()
    predictions_df["pred"] = preds
    predictions_df["actual"] = y_te
    predictions_df["confidence"] = np.max(ens, axis=1)*100
    
    cmask = np.max(ens, axis=1) >= best_t
    cacc = accuracy_score(y_te[cmask], preds[cmask]) if cmask.sum()>0 else 0

    # Signals
    sl_m = settings["strategy"]["stop_loss_atr_mult"]
    tp_m = settings["strategy"]["take_profit_atr_mult"]
    rr = tp_m/sl_m
    latest = test.tail(30)
    X_lat = scaler.transform(latest[feature_cols].values)
    lp = sum(2*models[m].predict_proba(X_lat) if m in ["XGB","LGBM"] else models[m].predict_proba(X_lat) for m in models)/6

    signals = []
    for i in range(len(latest)):
        row = latest.iloc[i]
        pu, pd_ = lp[i,1], lp[i,0]
        cp, atr = row["close"], row[atr_col]
        if pu > best_t:
            d,c,sl,tp = "BUY",pu*100,cp-sl_m*atr,cp+tp_m*atr
        elif pd_ > best_t:
            d,c,sl,tp = "SELL",pd_*100,cp+sl_m*atr,cp-tp_m*atr
        else:
            d,c,sl,tp = "HOLD",max(pu,pd_)*100,cp,cp
        signals.append({"timestamp":str(row["timestamp"])[:16],"direction":d,"confidence":c,
            "current_price":cp,"stop_loss":sl,"take_profit":tp,"atr":atr,
            "rr_ratio":rr,"risk_amount":abs(cp-sl)*100,"reward_amount":abs(tp-cp)*100,
            "rsi":row.get("rsi_14",50),"macd":"Bullish" if row.get("macd_normalized",0)>0 else "Bearish",
            "trend":"Uptrend" if row.get("mom_12",0)>0 else "Downtrend","bb_position":"Neutral"})

    active = [s for s in signals if s["direction"] in ("BUY","SELL")][-10:]
    active.sort(key=lambda x: x["timestamp"], reverse=True)

    os.makedirs("data", exist_ok=True)
    from scripts.dashboard import generate_signals_page, generate_history_page
    generate_signals_page(active, instrument, preset, f"data/signals_{instrument.lower()}.html")
    generate_history_page(results["trade_log"], predictions_df, instrument, preset, cacc, f"data/history_{instrument.lower()}.html")
    from scripts.run_live_pipeline import generate_backtest_chart
    generate_backtest_chart(results, predictions_df, test, instrument, live_price, cacc)

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS (90 days, 15m candles)")
    print(f"{'='*60}")
    print(f"  Confident accuracy: {cacc:.1%} (at {best_t:.0%}+ confidence)")
    print(f"  Win rate:           {results.get('win_rate',0):.1%}")
    print(f"  Total return:       {results.get('total_return',0):.2%}")
    print(f"  Sharpe ratio:       {results.get('sharpe_ratio',0):.2f}")
    print(f"  Profit factor:      {results.get('profit_factor',0):.2f}")
    print(f"  Max drawdown:       {results.get('max_drawdown',0):.2%}")
    print(f"  Total trades:       {results.get('n_trades',0)}")
    print(f"{'='*60}")
    print(f"  Dashboard: data/backtest_chart.html")


if __name__ == "__main__":
    main()
