# init_logs.py
import pandas as pd

SCHEMA_VERSION = "v3.0"

# 25 features del modelo v3 (contrato fijo)
cols_features = [
    "precio","precio_entrada","precio_salida",
    "rsi","ema_9","ema_21","ema_diff",
    "macd","macd_signal","macd_hist",
    "bollinger_upper","bollinger_lower","bollinger_perc",
    "roc","volume","volatilidad","cambio_3min",
    "taker_base_vol","taker_quote_vol","num_trades",
    "atr","donchian_high","donchian_low","donchian_range","donchian_pos",
]

historico_cols = ["schema_version","timestamp"] + cols_features
oper_cols      = ["schema_version","timestamp","accion","precio","prob_compra"] + cols_features

pd.DataFrame(columns=historico_cols).to_csv("historico_datos_avanzado.csv", index=False)
pd.DataFrame(columns=oper_cols).to_csv("log_operaciones.csv", index=False)

print("✅ Listo. Archivos inicializados con headers:")
print(" - historico_datos_avanzado.csv")
print(" - log_operaciones.csv")
