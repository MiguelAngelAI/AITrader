# modeling/evaluate_model.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)

# === Configuración ===
DATASET_PATH = "dataset_entrenamiento_hibrido_actualizado.csv"
MODEL_PATH = "modelo_entrenado_v3_hibrido.pkl"

# === Cargar modelo entrenado ===
print(f"🔄 Loading model from: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)
print("✅ Model loaded.")

# === Cargar dataset ===
df = pd.read_csv(DATASET_PATH).dropna()
cols_to_drop = ['timestamp', 'price_entry', 'price_exit', 'notes']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

if 'label' not in df.columns:
    raise ValueError("❌ 'label' column not found.")

X = df.drop(columns=['label'])
y = df['label']

# === Predicciones ===
y_pred = model.predict(X)
y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

# === Reporte de métricas ===
print("\n📊 Classification Report:")
print(classification_report(y, y_pred))

print("📉 Confusion Matrix:")
cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# === Curva ROC (si aplica) ===
if y_proba is not None:
    roc_auc = roc_auc_score(y, y_proba)
    print(f"\n📈 ROC AUC Score: {roc_auc:.4f}")
    RocCurveDisplay.from_predictions(y, y_proba)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ Modelo no soporta predict_proba — ROC no disponible.")
