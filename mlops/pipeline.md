# ⚙️ AITrader MLOps — Pipeline Overview

**Version:** 1.0  
**Status:** Draft (for planning and future automation)

This document outlines the envisioned MLOps workflow for the AITrader system, aiming to enable scalable retraining, model tracking, and automated diagnostics.

---

## 🔄 Pipeline Stages

```text
[1] New Data Logged
    ↓
[2] Data Preprocessing
    - Load logs + indicators
    - Validate schema & data types
    - Feature generation

    ↓
[3] Model Retraining
    - Run `train_model.py`
    - Store model (.pkl) with metadata
    - Evaluate using `evaluate_model.py`

    ↓
[4] Diagnostics & Reporting
    - Run `analizar_resultados.py`
    - Generate KPIs, PnL, report.md

    ↓
[5] Deployment Prep
    - Update bot with new model
    - Sync schema version
```

---

## 🧠 Key Features (Planned)

- **Versioning**: Maintain `model_vX.pkl`, with logs of `feature_names_in_`, training date, and schema_version.
- **Validation**: Ensure consistent feature order and presence before prediction.
- **Testing**: Unit tests for feature generation and schema conformance.
- **Scheduling**: Retraining via CRON, Airflow or CI (e.g., GitHub Actions).
- **Monitoring**: Rolling metrics on winrate, equity, and block reasons.

---

## 📁 File Structure (proposed)

```text
mlops/
├── pipeline.md                # This document
├── retrain_cron.sh            # (Future) CRON job to trigger training
├── experiments.json           # Manual or auto-logged training metadata
├── ci.yml                     # CI/CD placeholder (GitHub Actions)
├── validate_schema.py         # Script to validate incoming log schema
└── test_features.py           # Unit tests for indicators
```

---

## ✅ Current Automation (as of v1.0)

- [x] Model training (`modeling/train_model.py`)
- [x] Evaluation (`evaluate_model.py`)
- [x] Diagnostics (`diagnostics/analizar_resultados.py`)
- [ ] Retraining schedule (manual for now)
- [ ] Feature schema validation script
- [ ] Model registry or artifact tracking

---

## 🚧 Next Steps

- Add schema validation to ensure feature compatibility
- Schedule retraining (weekly, paper-mode)
- Track models with hash and performance
- Create `releases/` folder for model artifacts
