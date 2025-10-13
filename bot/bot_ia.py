# bot/bot_ia.py
"""
AITrader Bot — Core de ejecución en vivo
Versión anonimizada para portafolio público

Este script demuestra cómo se estructura un bot de trading algorítmico
basado en Machine Learning, utilizando señales probabilísticas,
umbrales dinámicos, y reglas de ejecución con logging estructurado.

🔒 Algunas partes sensibles han sido ocultadas.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from indicadores import calcular_indicadores
from joblib import load
from dotenv import load_dotenv

# Cargar variables de entorno (.env)
load_dotenv()
API_KEY = os.getenv("BINANCE_API_KEY")  # 🔒 No se expone ni se usa en esta demo
SECRET_KEY = os.getenv("BINANCE_SECRET_KEY")

# Configuración de ejecución
MODELO_PATH = "modelo_entrenado_v3_hibrido.pkl"  # 🔒 El modelo no se incluye
UMBRAL_COMPRA = 0.75
UMBRAL_VENTA = 0.25
OVERRIDE_THRESHOLD = 0.99  # 🔒 Lógica de override puede variar según setup

# Modo demo / producción
MODO_DEMO = True  # Si True, no se hacen órdenes reales

# === 1. Cargar modelo (dummy)
try:
    modelo = load(MODELO_PATH)
except Exception:
    print(f"⚠️ Modelo no encontrado en {MODELO_PATH}. Usando dummy.")
    modelo = None

# === 2. Función para obtener datos recientes (dummy)
def obtener_datos(symbol="DOGEUSDT", interval="1m", limit=100):
    # 🔒 En producción, se conecta a Binance API para obtener velas.
    # En esta demo, devolvemos un DataFrame simulado.
    df = pd.read_csv("demo_kline.csv")  # Dataset ficticio para correr en local
    return df

# === 3. Función principal del bot
def ejecutar_bot():
    print(f"[{datetime.now()}] ⏳ Ejecutando ciclo de evaluación...")

    # Obtener data de mercado
    df = obtener_datos()

    # Calcular indicadores técnicos
    df = calcular_indicadores(df)

    # Preprocesamiento: seleccionar última fila
    x = df.dropna().tail(1)
    if x.empty:
        print("❌ No hay datos válidos.")
        return

    # Features esperados por el modelo
    features = modelo.feature_names_in_ if modelo else df.columns
    x_input = x[features]

    # Inferencia
    prob = modelo.predict_proba(x_input)[0][1] if modelo else np.random.rand()
    print(f"📊 Probabilidad de éxito (modelo): {prob:.4f}")

    # Calcular umbrales dinámicos (simplificado)
    umbral_actual = UMBRAL_COMPRA  # 🔒 Aquí puede entrar lógica más sofisticada

    # === 4. Decisión de ejecución
    ejecutado = False
    motivo_bloqueo = ""

    if prob >= OVERRIDE_THRESHOLD:
        print("⚡ Señal override: forzar entrada (alta confianza)")
        ejecutado = True
    elif prob >= umbral_actual:
        print("✅ Señal válida: ejecutar compra")
        ejecutado = True
    else:
        motivo_bloqueo = "Probabilidad insuficiente"
        print(f"⛔ Bloqueado: {motivo_bloqueo}")

    # === 5. Logging estructurado
    log = {
        "timestamp": datetime.now().isoformat(),
        "symbol": "DOGEUSDT",
        "price": x["close"].values[0],
        "prob": round(prob, 4),
        "umbral": umbral_actual,
        "override_used": prob >= OVERRIDE_THRESHOLD,
        "executed": int(ejecutado),
        "blocked_reason": motivo_bloqueo,
        "schema_version": "v3.0.0",
        "modelo_path": MODELO_PATH,
    }

    # Agregar features relevantes al log
    for col in features:
        log[col] = x[col].values[0]

    # Guardar en CSV (modo append)
    archivo_log = "log_operaciones.csv"
    df_log = pd.DataFrame([log])
    existe = os.path.exists(archivo_log)
    df_log.to_csv(archivo_log, mode='a', index=False, header=not existe)

    print("📝 Log registrado.")

# === 6. Loop principal (simulado una vez)
if __name__ == "__main__":
    ejecutar_bot()
