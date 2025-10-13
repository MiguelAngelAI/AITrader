# modeling/train_model.py

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# === Configuración ===
DATASET_PATH = "dataset_entrenamiento_hibrido_actualizado.csv"
OUTPUT_MODEL_PATH = "modelo_entrenado_v3_hibrido.pkl"
RANDOM_STATE = 42

# === Cargar dataset ===
print(f"🔄 Loading dataset: {DATASET_PATH}")
df = pd.read_csv(DATASET_PATH)
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# === Preprocesamiento ===
if 'label' not in df.columns:
    raise ValueError("❌ 'label' column not found in dataset.")

# Eliminar columnas irrelevantes si existen
cols_to_drop = ['timestamp', 'price_entry', 'price_exit', 'notes']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

df = df.dropna()
X = df.drop(columns=["label"])
y = df["label"]

print(f"🎯 Features: {X.shape[1]} | Target samples: {len(y)}")

# === Split de datos ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
)

# === Entrenamiento ===
print("🚀 Entrenando modelo RandomForestClassifier...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("✅ Modelo entrenado.")

# === Evaluación ===
print("\n📊 Evaluación en test set:")
y_pred = model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# === Importancia de features ===
importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
print("\n⭐ Feature Importances:")
print(importances.head(10))

# === Guardar modelo ===
joblib.dump(model, OUTPUT_MODEL_PATH)
print(f"\n💾 Modelo guardado en: {OUTPUT_MODEL_PATH}")
