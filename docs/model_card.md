# 🧠 AITrader – Model Card

_Last updated: 2025-10-12_

---

## 🎯 Project Objective

AITrader is an autonomous trading system designed for Binance Futures (DOGE/USDT), leveraging machine learning models trained on real historical operations and market data.

Key goals:

- Predict market movements with supervised ML (Random Forest v3).
- Use dynamic thresholding (rolling percentiles) for buy/sell decisions.
- Apply risk management (ATR-based TP/SL).
- Analyze performance through diagnostics and simulations.
- Provide transparency via structured logging and schema versioning.
- Deliver visual insights through an interactive Streamlit dashboard.

---

## 🧱 Repository Structure (Monorepo Layout)

```
ai-trader-monorepo/
├── bot/              # ML-enhanced bot with Binance integration
├── indicators/       # Technical indicators (RSI, MACD, Bollinger, etc.)
├── collector/        # Candle & indicator data collection
├── modeling/         # ML training, evaluation, feature generation
├── simulation/       # Near-miss simulations (15m delta analysis)
├── diagnostics/      # Analysis of PnL, blocks, model results
├── dashboard/        # Streamlit dashboard with tabs and metrics
├── docs/             # Technical documentation (Model Card, Architecture)
└── *.csv             # Logs, simulations, diagnostics, metrics
```

---

## 📈 Project Evolution

### ✅ Phase 1 – Basic Prototype
- Basic Binance API integration
- Static rule bot (`prob > 0.51`)
- Order execution confirmations

### ✅ Phase 2 – Advanced Dataset & Initial Model
- Feature engineering: RSI, MACD, Bollinger Bands, Donchian, etc.
- Hybrid dataset (real logs + historical indicators)
- Extended logs with full context
- Trained RandomForestClassifier v3 (~25 features)

### ✅ Phase 3 – Production & Diagnostics
- Live prediction via ML model
- Dynamic thresholds & logic overrides
- Signal filters: RSI, ATR, volatility, breakout checks
- Block logging with reasons + schema version control

### ✅ Phase 4 – Near-Miss Simulation
- Recorded unexecuted but close signals
- Post-event labeling after 15m
- Label: win / loss / neutral
- Diagnostic reports by blocking reason

### ✅ Phase 5 – Dashboard (Current)
- Streamlit dashboard with:
  - Executed trade logs and metrics
  - Win rate, PnL per trade
  - Blocking analysis
  - Near-miss simulations and decision gap reports

---

## 🔮 Planned Roadmap

### 🔁 Phase 6 – Auto-Retraining
- Model retraining pipeline with new logs
- CRON or Airflow pipeline
- Model version management

### 📊 Phase 7 – Extended Strategies
- Support for short positions
- Multi-pair compatibility (e.g., BTC, ETH)
- Position sizing based on model confidence

### 🧠 Phase 8 – Advanced Analysis
- SHAP values for feature attribution
- Market context classification
- Formal backtesting with vectorbt or Backtrader

---

## 📂 Inputs and Features

- Source: 1-minute DOGE/USDT candles
- Indicators: 25+ technical features per sample
- Logs: `log_operaciones.csv` (real), `simulated_trades.csv` (synthetic)
- Diagnostics: `diagnostico_dinamicos.csv`, `diagnostico_notrades.csv`, etc.

---

## 🤖 Current Model

- **Type:** RandomForestClassifier (v3 hybrid)
- **Features:** ~25 (RSI, ATR, BBP, MACD, volatility, Donchian position, etc.)
- **Training set:** ~750 labeled real operations
- **Cross-validation Accuracy:** ~71%
- **Post-signal labeling (near-miss):** yes
- **Schema versioning:** yes

---

## 📊 Metrics Summary

| Metric                  | Value       |
|-------------------------|-------------|
| Trades (labeled)        | 750+        |
| Features used           | ~25         |
| Accuracy (cross-val)    | ~71%        |
| Winrate (real trades)   | Varies per run (~60–65%) |
| Return (net bps avg)    | See `reporte.md`         |

---

## ⚠️ Known Limitations

- Model does not generalize across assets without retraining.
- Overfitting risk on small dataset (~750 ops).
- No support for leverage/shorts yet.
- Requires proper risk control and failsafes in production.

---

## 🔁 Retraining Policy

- Manual retraining after each major batch of logs
- Auto-retraining pipeline under development (CRON-based)
- Model versions tracked by hash and schema

---

## 📜 Author

Developed by **Miguel Ángel Monturiol Castillo**  
[GitHub: MiguelAngelAI](https://github.com/MiguelAngelAI)

---

