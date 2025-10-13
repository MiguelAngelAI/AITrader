# 🧠 AITrader (Redacted Version)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-%F0%9F%A7%A0-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Status](https://img.shields.io/badge/status-stable-green)

**AI-powered trading dashboard with near-miss diagnostics and equity insights.**  
This is a public-facing, redacted version for educational and portfolio purposes.

![Vista Principal](docs/screenshot_dashboard.png)
![Near miss](docs/screenshot_dashboard2.png)
![curva de equity](docs/screenshot_dashboard3.png)

---

## 📌 About this project

AITrader is a modular trading system that uses technical indicators and machine learning to make real-time decisions.

This repository contains:

- A **Streamlit dashboard** to visualize trades, winrate, diagnostics, and missed opportunities
- Synthetic data to simulate a working environment
- Redacted or demo components to protect proprietary code

> **Note:** The full trading engine is **not included** in this public repo.

---

## ✨ Key Features

- Tabbed dashboard with **real-time trade metrics**
- **PnL tracking** and rolling equity curve
- Visualization of **blocking reasons** and **near-miss trades**
- Works entirely with **synthetic data** for safe public demo
- No external API calls or credentials needed to run the demo

---

## ⚙️ How to run (demo mode only)

This version runs with generated fake data and does **not require real trading accounts** or API keys.

```bash
# 1. Clone the repository
git clone https://github.com/MiguelAngelAI/AITrader.git
cd AITrader

# 2. Create and activate a virtual environment (optional)
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

# 3. Install requirements
cd dashboard
pip install -r requirements.txt

# 4. Generate demo data
cd ../simulation
python generate_demo_data.py

# 5. Launch the dashboard
cd ../dashboard
streamlit run app.py

🔐 Confidentiality Notice

This is a partial redacted version intended for portfolio and educational review only.
The following are intentionally excluded:

Proprietary trading logic and signal selection engine

API keys or real market execution logic

Real historical or live data

Full ML training pipeline

If you're a recruiter or collaborator and want to know more, feel free to contact me privately.

🧰 Tech Stack

Python 3.9+

Streamlit

pandas, numpy

Custom synthetic data

(Optional) Docker / .env

💼 What this project demonstrates
Skill Area	Description
Data Engineering	Custom feature generation, synthetic pipelines
Streamlit Dashboards	Real-time UI, metrics, charts, diagnostics
Logging & Analysis	Winrate, blocking reasons, trade simulations
Code Structure	Modular monorepo, .env separation, demo-ready setup
Clean GitHub Practices	Public repo without leaking sensitive code

📜 License

MIT License.
No financial advice is given.
This repository is for portfolio/demo purposes only.


[def]: docs/screensot_dashboard2.png