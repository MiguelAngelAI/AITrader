# 📦 Modeling – AITrader

This module contains the machine learning modeling pipeline for AITrader, including training, evaluation, and exploratory data analysis.

## 📁 Files

- `train_model.py`: Trains a RandomForestClassifier using a hybrid dataset (real trades + indicators).
- `evaluate_model.py`: Loads a trained model and evaluates it on a holdout set, printing classification metrics.
- `eda_modelo_v3.ipynb`: Jupyter notebook with exploratory analysis of the dataset (label distribution, correlations, etc.).
- `model_entrenado_v3_hibrido.pkl`: Saved trained model (placeholder or downloadable link).

## 📊 Dataset

- Input: CSV file with trade signals and ~25 features (RSI, ATR, MACD, BBP, Donchian, etc.).
- Target: `label` column with 3 classes: `win`, `loss`, `neutral`.

## ▶️ How to train

```bash
python train_model.py
```

This will save the trained model as `model_entrenado_v3_hibrido.pkl`.

## 📈 How to evaluate

```bash
python evaluate_model.py
```

Prints metrics like accuracy, precision, recall, and confusion matrix.

## 📚 EDA Notebook

The notebook `eda_modelo_v3.ipynb` explores the distribution of features and label, correlation matrix, and class-wise boxplots for visual insights.

---

🧠 AITrader – ML modeling module | v3 hybrid dataset | Last updated: 2025-10-12