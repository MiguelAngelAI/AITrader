# 🧠 AITrader – Technical Architecture  

> Version: 1.0 | Last updated: 2025-10-12  

This document describes the technical architecture of the **AITrader** system — an autonomous trading bot supported by machine learning models, signal diagnostics, and simulation modules, organized as a modular monorepo.  

---

## 🔄 General Data Flow  

```text
┌────────────┐        ┌──────────────┐       ┌────────────┐       ┌───────────────┐
│  Binance   │        │ indicators/  │       │  bot/       │       │ diagnostics/  │
│  API       ├──▶─────┤ Indicators   ├──▶────► ML Model    ├──▶────┤ CSV Analysis  │
└────────────┘        └──────────────┘       │ + Logic     │       └────┬──────────┘
                                             └────┬─────────┘            │
                                                  │                     ▼
                                             ┌────▼────┐         ┌────────────┐
                                             │ log_oper│◀────────┤ simulation/│
                                             │  ations │         └────────────┘
                                             └────┬────┘
                                                  ▼
                                           ┌──────────────┐
                                           │ dashboard/   │
                                           │ Streamlit UI │
                                           └──────────────┘
```

---

## 📁 Modular Monorepo Structure  

- `bot/`: Main bot logic. Loads the trained ML model, applies dynamic thresholds, and executes signals.  
- `indicators/`: Calculates more than 25 technical indicators using pandas and NumPy.  
- `collector/`: (future) module for automatic historical data collection from Binance.  
- `modeling/`: Scripts for training ML models (e.g., RandomForest) based on logs and indicators.  
- `simulation/`: Generates near-miss data (unexecuted signals evaluated 15 minutes later).  
- `diagnostics/`: Scripts for result analysis, blocking reasons, and PnL evaluation.  
- `dashboard/`: Interactive Streamlit app for visualizing all metrics, trades, and simulations.  
- `docs/`: Technical documentation (model card, architecture, schemas).  
- `.csv` files: Logs, diagnostics, and simulation results.  

---

## 🛠️ Technologies and Tools  

- **Python 3.10+**  
- **pandas / NumPy** – data processing  
- **scikit-learn** – ML model (RandomForest)  
- **Streamlit** – interactive dashboard  
- **Binance API** – market data connection  
- **Matplotlib / Seaborn (optional)** – offline visualization  
- **Flat CSV files** – lightweight and traceable storage  

---

## 🧩 Module Integration  

| Source        | Destination     | Format     | Description                                       |
|---------------|-----------------|-------------|--------------------------------------------------|
| Binance API   | `bot/`          | JSON/Klines | Live candles and price data                      |
| `bot/`        | `log_operaciones.csv` | CSV       | Structured log of executed or blocked signals    |
| `bot/`        | `simulation/`   | CSV         | Near-miss signals for delayed evaluation         |
| `dashboard/`  | `diagnostics/`, `simulation/`, `log_operaciones.csv` | CSV | Data sources visualized in the dashboard        |

---

## ⚙️ Modularity and Extensibility  

- The system is designed so each component can be tested, extended, or replaced independently.  
- For example, the ML model can be swapped (e.g., XGBoost, LSTM) without changing the bot or dashboard.  
- Simulation and diagnostic modules are decoupled, enabling post-hoc analysis and iterative improvements.  

---

## 🔒 Security and Privacy  

- The public repository only includes **synthetic data**.  
- Critical scripts (real Binance API connection, proprietary trading logic) are partially redacted.  
- No API keys, credentials, or sensitive secrets are ever exposed.