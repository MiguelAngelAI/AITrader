# 📊 AITrader – Data Schema

> Version: 1.0 | Last updated: 2025-10-12

This document describes the structure of key CSV files used in the AITrader system. These datasets are used for logging real trades, diagnostics, and simulation of near-miss scenarios. They enable explainability, post-trade analysis, and model evaluation.

---

## 📁 Core Datasets

### 1. `log_operaciones.csv`

Structured log of executed or blocked signals, used for real-world PnL computation.

| Column             | Type     | Description                                      |
|--------------------|----------|--------------------------------------------------|
| `timestamp`        | datetime | Signal time (UTC)                                |
| `accion`           | string   | Action taken (`compra`, `venta`)                |
| `precio`           | float    | Executed price                                   |
| `prob_compra`      | float    | Model probability at signal time                |
| `executed`         | int      | `1` if trade executed, `0` if blocked            |
| `blocked_reason`   | string   | Reason why the signal was blocked (if any)       |
| `schema_version`   | string   | Version tag for diagnostics                      |

Additional columns may include technical indicators such as RSI, BBP, ATR, etc., depending on the schema version.

---

### 2. `diagnostico_dinamicos.csv`

Logs all signals evaluated by the bot in live mode, including context indicators and thresholds.

| Column               | Type     | Description                                   |
|----------------------|----------|-----------------------------------------------|
| `timestamp`          | datetime | Evaluation time                               |
| `price`              | float    | Market price                                  |
| `atr_pct`            | float    | ATR percentile at that time                   |
| `volat_pct`          | float    | Volatility percentile                         |
| `vol_rel`            | float    | Relative volume                               |
| `bbp`, `rsi`, `roc`  | float    | Standard technical indicators                 |
| `donchian_pos`       | float    | Position within Donchian channel              |
| `prob`, `p75_prob`, `p25_prob` | float | Model probabilities                         |
| `umbral_compra`, `umbral_venta` | float | Dynamic thresholds used                     |
| `estado`             | string   | Outcome (`ejecutado`, `bloqueado`, etc.)      |

---

### 3. `diagnostico_notrades.csv`

Records blocked signals along with the reason they were discarded.

| Column       | Type     | Description                                    |
|--------------|----------|------------------------------------------------|
| `timestamp`  | datetime | Evaluation time                                |
| `reason`     | string   | Human-readable reason for not trading          |
| ...          | float    | Indicator context (ATR, RSI, BBP, etc.)        |

---

### 4. `simulated_trades.csv`

Contains simulated trades labeled after delayed evaluation (15 minutes later).

| Column         | Type     | Description                                   |
|----------------|----------|-----------------------------------------------|
| `timestamp`    | datetime | Original signal time                          |
| `price_entry`  | float    | Entry price                                   |
| `delta_15m`    | float    | % change in price after 15 minutes            |
| `label`        | string   | `win`, `loss`, or `neutral`                   |
| `notes`        | string   | Motive or condition that blocked the signal   |

---

## 🔄 Generated Reports

The script `diagnostics/analizar_resultados.py` processes these files to produce:

- `pnl_trades.csv`: Paired buy-sell operations and their real returns
- `bloqueos_por_motivo.csv`: Blocked trades grouped by reason
- `bloqueos_por_hora.csv`: Hourly distribution of blocked trades
- `sim_summary.csv`: Distribution of near-miss outcomes
- `sim_por_motivo.csv`: Winrate of near-miss trades by motive
- `reporte.md`: Full markdown report with KPIs and insights

---

## 🧪 Notes

- All timestamps are assumed to be in UTC.
- Some fields may be missing depending on schema version.
- CSVs may require cleaning (see `read_csv_resilient()` in diagnostics).

