# 📊 AITrader Dashboard

This module provides a lightweight, interactive Streamlit dashboard to visualize the bot's operations, diagnostics, and simulated near-miss trades.

---

## 🚀 Features

- ✅ **Recent Trades**: View recent executions, probabilities, and outcomes (WIN/LOSS/BLOCKED).
- 📉 **PnL Tracking**: Rolling equity curve and per-trade profit/loss.
- 🧪 **Diagnostics**: Frequency of blocked trades by reason and near-miss evaluations.
- 🔍 **Near-Miss Insight**: See how non-executed signals would have performed.

---

## 📂 Input Files

The dashboard expects the following CSV files located at the project root or in the `simulation/` folder:

| File | Description |
|------|-------------|
| `log_operaciones.csv` | Main trade log (executed + blocked) |
| `simulated_trades.csv` | Simulated outcomes for signals not executed |
| `diagnostico_dinamicos.csv` | Filter evaluations at decision time |
| `diagnostico_notrades.csv` | Logs of blocked signals with reasons |

These files can be auto-generated using:

```bash
python simulation/generate_demo_data.py
```

---

## 🛠️ How to Run

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Launch the dashboard
streamlit run app.py
```

> ℹ️ Ensure you're running this from the `dashboard/` folder, or paths may break.

---

## 📸 Sample Views

- Signals and filters table
- PnL curve with rolling equity
- Diagnostic charts (blocked reasons, near-miss winrate)
- Execution stats (winrate, equity, result types)

---

## 🔐 Notes

- Dashboard runs entirely locally. No API keys are needed.
- All data used is synthetic (no real user data).
- Make sure input files exist before launching, or the app will display a warning.

---

© AITrader — Modular ML-Powered Trading Suite