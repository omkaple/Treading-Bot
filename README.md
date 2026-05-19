# 🤖 Forex Algo Trading Bot

A complete Python-based algorithmic trading system for forex markets.  
Predicts 10-minute price direction using ML and executes trades with strict risk management.

---

## 📁 Project Structure

```
Trading Bot/
├── config/               # Settings & API credentials
│   ├── __init__.py       # Config loader (load_settings, load_secrets)
│   ├── settings.yaml     # All tunable parameters
│   └── secrets.yaml.example  # Template for API keys
├── data_pipeline/        # Download & store forex candles
│   ├── downloader.py     # OANDA v20 REST API client
│   └── storage.py        # SQLite save/load
├── features/             # Feature engineering & labeling
│   ├── indicators.py     # Technical indicators (SMA, RSI, ATR, BB…)
│   ├── feature_builder.py  # Combine all indicators
│   └── labeler.py        # 10-minute direction labels
├── models/               # ML model training & prediction
│   ├── trainer.py        # Train/evaluate (Logistic, LightGBM)
│   ├── predict.py        # Load model & generate signals
│   └── saved/            # Serialized models
├── backtest/             # Backtesting engine
│   ├── engine.py         # Walk-through backtester
│   ├── strategy.py       # Entry/exit rules
│   └── risk.py           # Position sizing & loss limits
├── live_trading/         # Real-time trading service
│   ├── broker_api.py     # OANDA order placement
│   ├── runner.py         # Main trading loop
│   └── risk_guard.py     # Hard safety checks
├── monitoring/           # Logging & analytics
│   ├── logger.py         # Trade log (SQLite)
│   └── analysis.py       # Plots & performance reports
├── scripts/              # CLI entry points (run in order)
│   ├── 01_download_data.py
│   ├── 02_build_features.py
│   ├── 03_train_model.py
│   ├── 04_run_backtest.py
│   └── 05_run_live.py
└── tests/                # Unit tests
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up OANDA credentials

1. Create a free demo account at [oanda.com/demo-account](https://www.oanda.com/demo-account/)
2. Generate an API token in your account settings → "Manage API Access"
3. Copy the secrets template and fill in your credentials:

```bash
cp config/secrets.yaml.example config/secrets.yaml
# Edit config/secrets.yaml with your account_id and api_token
```

### 3. Run the pipeline

Each script corresponds to one phase. Run them in order:

```bash
# Step 1: Download historical candles
python scripts/01_download_data.py

# Step 2: Build features & labels
python scripts/02_build_features.py

# Step 3: Train the ML model
python scripts/03_train_model.py

# Step 4: Backtest on unseen data
python scripts/04_run_backtest.py

# Step 5: Start live demo trading
python scripts/05_run_live.py
```

---

## 📊 How It Works

### Data Pipeline
- Downloads 5-minute EUR/USD candles from OANDA v20 REST API
- Stores in a local SQLite database (`data/candles.db`)

### Feature Engineering
Computes 16 features from raw candles:

| Feature | Description |
|---------|-------------|
| `log_return_1`, `log_return_5` | Price momentum (1-bar, 5-bar) |
| `sma_10`, `sma_50` | Short & long moving averages |
| `ema_10` | Exponential moving average |
| `rsi_14` | Relative Strength Index |
| `atr_14` | Average True Range (volatility) |
| `bb_upper`, `bb_lower`, `bb_width` | Bollinger Bands |
| `volatility_10` | Rolling std of returns |
| `hour_sin`, `hour_cos` | Cyclical time-of-day |
| `day_sin`, `day_cos` | Cyclical day-of-week |

### Labels
For each bar at time *t*, look ahead 10 minutes:
- **UP (1)**: future price > current + threshold
- **DOWN (0)**: future price < current - threshold
- **FLAT**: dropped (threshold = 0.5 × ATR)

### Models
- **Logistic Regression** — fast baseline
- **LightGBM** — gradient-boosted trees (default)
- Time-series split: 60% train / 20% val / 20% test (no shuffling)

### Strategy
- Go **long** when P(up) > 0.55
- Go **short** when P(down) > 0.55
- Auto-close after 10 minutes (2 bars)
- Stop-loss: 1.5 × ATR
- Take-profit: 2.0 × ATR

### Risk Management
- Risk 1% of equity per trade
- Daily max loss: 3%
- Max 1 concurrent trade
- Spread cost: 1.5 pips (configurable)

---

## ⚙️ Configuration

All parameters are in `config/settings.yaml`. Key sections:

```yaml
data:
  pair: "EUR_USD"
  granularity: "M5"

strategy:
  threshold_long: 0.55
  threshold_short: 0.55

risk:
  risk_per_trade_pct: 1.0
  max_daily_loss_pct: 3.0

live:
  live_mode: false          # MUST be true to place real orders
```

---

## ⚠️ Safety Notes

1. **Demo by default** — `live_mode: false` prevents real orders
2. **Risk guard** — every order passes through `RiskGuard` checks
3. **Daily loss limit** — bot stops trading if daily loss exceeds 3%
4. **No hardcoded secrets** — credentials live in `config/secrets.yaml` (gitignored)

---

## 🔧 Extending the Bot

### Add a new model (e.g., LSTM)
1. Create a class in `models/trainer.py` inheriting `BasePredictor`
2. Override `train()`, `predict_proba()`, `save()`, `load()`
3. Add it to the `create_predictor()` factory function
4. Set `model.type: "your_model"` in settings.yaml

### Add a new feature
1. Write a function in `features/indicators.py`
2. Call it from `features/feature_builder.py → build_features()`
3. Add the column name to `get_feature_columns()`

### Change the strategy
- Edit thresholds in `config/settings.yaml`
- Or modify `backtest/strategy.py` for custom entry/exit logic

---

## 📈 Output Files

After running the full pipeline:

| File | Description |
|------|-------------|
| `data/candles.db` | Raw candle data (SQLite) |
| `data/features.csv` | Feature-engineered dataset |
| `data/equity_curve.csv` | Backtest equity over time |
| `data/equity_curve.png` | Equity curve plot |
| `data/pnl_distribution.png` | Trade PnL histogram |
| `data/backtest_trades.csv` | Detailed trade log |
| `data/trade_log.db` | All trades (backtest + live) |
| `models/saved/` | Trained model files |

---

## 📜 License

For educational and personal use. Trading involves financial risk.
