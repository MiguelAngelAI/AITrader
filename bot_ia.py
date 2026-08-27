import time
import math
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import deque
from binance.client import Client
from dotenv import load_dotenv
import os
from indicadores import calcular_indicadores

# ✅ EXTRA IMPORT (debug stacktrace)
import traceback

# =============================================================================
# Config general
# =============================================================================
SCHEMA_VERSION = "v4.6.1-timeexit+progressive-sl+breakeven-fix"

load_dotenv()
API_KEY = os.getenv("BINANCE_API_KEY")
API_SECRET = os.getenv("BINANCE_API_SECRET")
assert API_KEY and API_SECRET, "Faltan claves en .env"

client = Client(API_KEY, API_SECRET, testnet=False)

SIMBOLO = "DOGEUSDT"
USDT_POR_OPERACION = 5
MODELO_PATH = "modelo_entrenado_v3_hibrido.pkl"

LOG_CSV = "log_operaciones.csv"
DIAG_CSV = "diagnostico_dinamicos.csv"
NOTRADE_CSV = "diagnostico_notrades.csv"

# ✅ NUEVO: sidecar CSV para quality flag (sin romper headers viejos)
QUALITY_CSV = "trade_quality_flags.csv"

# Futures risk config
LEVERAGE = 10
MARGIN_TYPE = "ISOLATED"

# Loop
TIEMPO_ENTRE_ITERACIONES = 30
TIEMPO_MIN_HOLD = 180

# ----------------------------
# BAILOUT (lento / estancado)
# ----------------------------
BAILOUT_SECONDS = 60 * 60
BAILOUT_MIN_PROGRESS = 0.0012
BAILOUT_ONLY_IF_LOSS = False

# ----------------------------
# TIME-BASED DEFENSIVE EXIT
# ----------------------------
EARLY_EXIT_SECONDS = 25 * 60
EARLY_EXIT_MIN_MOVE = 0.0010
EARLY_EXIT_REQUIRE_WEAK_PROB = True

# más fino según calidad
EARLY_EXIT_SECONDS_WEAK = 15 * 60
EARLY_EXIT_SECONDS_NORMAL = 22 * 60
EARLY_EXIT_SECONDS_HIGH = 35 * 60

EARLY_EXIT_MIN_MOVE_WEAK = 0.0006
EARLY_EXIT_MIN_MOVE_NORMAL = 0.0009
EARLY_EXIT_MIN_MOVE_HIGH = 0.0013
# ----------------------------

# =============================================================================
# NUEVO: HARD TIME-BASED EXIT (core del fix)
# =============================================================================
MAX_HOLD_WEAK = 900      # 15 min
MAX_HOLD_NORMAL = 1500  # 25 min
MAX_HOLD_HIGH = 2100    # 35 min

def get_max_hold_seconds(trade_quality):
    if trade_quality == "high":
        return MAX_HOLD_HIGH
    elif trade_quality == "weak":
        return MAX_HOLD_WEAK
    return MAX_HOLD_NORMAL

# =============================================================================
# NUEVO: SL PROGRESIVO
# =============================================================================
SL_REDUCE_1 = 0.5
SL_REDUCE_2 = 0.3

# =============================================================================
# NUEVO: PROTECT PROFIT / BREAKEVEN
# 0.25% expresado en decimal
# =============================================================================
BREAKEVEN_TRIGGER = 0.0025
SIM_FEES_ROUNDTRIP_PCT = 0.0005

# Cuando el trade ya tocó +0.25%, intentamos no dejarlo regresar por debajo
# de un movimiento que cubra aproximadamente el round-trip fee configurado.
# No es una garantía de PnL exacto porque existe slippage.
BREAKEVEN_EXIT_FLOOR = SIM_FEES_ROUNDTRIP_PCT

# Ventanas
HISTORIAL_PROBAS = 12
WIN_CALIB = 40
WIN_VOLMEAN = 20

# Límites de seguridad (clamps)
LIMITS = {
    "ATR_MIN_PCT": (0.0004, 0.0030),
    "VOLAT_MIN_PCT": (0.0003, 0.0030),
    "VOL_MIN_REL": (0.40, 1.20),
    "BBP_MIN": (0.05, 0.35),
    "RSI_BAND_WIDTH": (5, 16),
    "MIN_PROB_DIN": (0.55, 0.80),
    "ATR_TP_K": (1.5, 3.0),
    "ATR_SL_K": (1.0, 1.5),
    "TP_FLOOR": (0.0025, 0.0060),
    "SL_CEIL": (0.0060, 0.0110),
}

# --------- Simulaciones (near-miss) ---------
SIM_CSV = "simulated_trades.csv"
SIM_SCHEMA = "v1.0-sim"
SIM_HORIZON_MIN = 15
SIM_MAX_PER_HOUR = 5
SIM_MAX_OPEN = 30
SIM_TRIGGER_FACTOR = 0.90
_last_sim_cleanup = datetime.min
sim_timestamps_hour = deque(maxlen=SIM_MAX_PER_HOUR)
# --------------------------------------------

# Contrato de features (25) - SOLO NUMÉRICAS
COLUMNAS_MODELO = [
    "precio", "precio_entrada", "precio_salida",
    "rsi", "ema_9", "ema_21", "ema_diff",
    "macd", "macd_signal", "macd_hist",
    "bollinger_upper", "bollinger_lower", "bollinger_perc",
    "roc", "volume", "volatilidad", "cambio_3min",
    "taker_base_vol", "taker_quote_vol", "num_trades",
    "atr", "donchian_high", "donchian_low", "donchian_range", "donchian_pos"
]
LOG_HEADER = ["schema_version", "timestamp", "accion", "precio", "prob_compra"] + COLUMNAS_MODELO

# =============================================================================
# Estado
# =============================================================================
ultimas_probabilidades = deque(maxlen=HISTORIAL_PROBAS)
en_posicion = False
precio_entrada = 0.0
hora_entrada = None
cantidad_operada = 0.0

# ✅ estado del setup al entrar
setup_quality_actual = "unknown"

# ✅ estado de gestión del trade actual
# max_favorable_pct guarda el mejor avance observado DESDE la entrada.
# breakeven_armed queda activado una vez que el trade tocó BREAKEVEN_TRIGGER.
max_favorable_pct = 0.0
breakeven_armed = False

# =============================================================================
# Utils / Sanitizers
# =============================================================================
def clip(val, lo, hi):
    return float(max(lo, min(hi, val)))

def pct(x):
    return 100.0 * x

def _ensure_csv(path, header_cols):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        pd.DataFrame(columns=header_cols).to_csv(path, index=False)

def _needs_header_or_mismatch(path: str, expected_header: list) -> bool:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return True
    try:
        with open(path, "r", encoding="utf-8") as f:
            first = f.readline().strip()
        return first.split(",") != expected_header
    except Exception:
        return True

def _looks_like_datetime_str(s: str) -> bool:
    s = (s or "").strip()
    if len(s) < 16:
        return False
    return ("-" in s) and (":" in s)

def safe_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)

        if isinstance(x, (pd.Timestamp, np.datetime64, datetime)):
            return float(default)

        if isinstance(x, str):
            s = x.strip()
            if s == "":
                return float(default)
            if _looks_like_datetime_str(s):
                return float(default)
            try:
                v = float(s)
            except Exception:
                return float(default)
            if not np.isfinite(v):
                return float(default)
            return float(v)

        v = float(x)
        if not np.isfinite(v):
            return float(default)
        return float(v)
    except Exception:
        return float(default)

def safe_float_ts(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)

        if isinstance(x, (pd.Timestamp, np.datetime64, datetime)):
            ts = pd.to_datetime(x, errors="coerce")
            if pd.isna(ts):
                return float(default)
            return float(ts.timestamp())

        if isinstance(x, str):
            s = x.strip()
            if s == "":
                return float(default)
            ts = pd.to_datetime(s, errors="coerce")
            if not pd.isna(ts):
                return float(ts.timestamp())
            return safe_float(s, default)

        return safe_float(x, default)
    except Exception:
        return float(default)

def sanitize_row_numeric(row: dict, numeric_cols: list) -> dict:
    out = dict(row)
    for c in numeric_cols:
        if c in out:
            out[c] = safe_float(out[c], 0.0)
    return out

def build_model_row(fila: pd.Series, expected_cols: list) -> dict:
    fdict = fila.to_dict()

    precio = safe_float(fdict.get("precio", fdict.get("close", 0.0)), 0.0)
    fdict["precio"] = precio
    fdict["precio_entrada"] = precio
    fdict["precio_salida"] = precio

    out = {}
    for c in expected_cols:
        v = fdict.get(c, 0.0)
        if ("time" in c.lower()) or ("date" in c.lower()) or (c.lower() == "timestamp"):
            out[c] = safe_float_ts(v, 0.0)
        else:
            out[c] = v
    return out

def debug_find_non_float(df: pd.DataFrame, cols: list, label: str = "df"):
    for c in cols:
        try:
            pd.to_numeric(df[c], errors="raise")
        except Exception:
            bad = df[c].astype(str)
            bad = bad[bad.str.contains("-", na=False) & bad.str.contains(":", na=False)].head(5).tolist()
            print(f"🧨 CAST FAIL en {label}.{c} | ejemplos: {bad}")
            return
    print(f"✅ {label}: columnas OK para numeric")

def to_float_matrix_from_row(row: dict, cols: list) -> pd.DataFrame:
    x = pd.DataFrame([row], columns=cols)
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x.astype(np.float64)

# =============================================================================
# Modelo + whitelist REAL
# =============================================================================
modelo = joblib.load(MODELO_PATH)
_model_cols = list(getattr(modelo, "feature_names_in_", [])) or []
if _model_cols:
    EXPECTED_COLS = [c for c in _model_cols if c in COLUMNAS_MODELO]
    dropped_cols = [c for c in _model_cols if c not in COLUMNAS_MODELO]
    if dropped_cols:
        print(f"⚠️ Ignorando columnas del modelo fuera del contrato (posibles timestamps/strings): {dropped_cols}")
else:
    EXPECTED_COLS = COLUMNAS_MODELO[:]

if not EXPECTED_COLS:
    EXPECTED_COLS = COLUMNAS_MODELO[:]

print("EXPECTED_COLS:", EXPECTED_COLS)

# =============================================================================
# Futures: filtros + leverage/margin + sizing robusto
# =============================================================================
_symbol_filters_cache = {}

def _get_symbol_filters(symbol: str) -> dict:
    if symbol in _symbol_filters_cache:
        return _symbol_filters_cache[symbol]

    info = client.futures_exchange_info()
    syminfo = None
    for s in info.get("symbols", []):
        if s.get("symbol") == symbol:
            syminfo = s
            break
    if not syminfo:
        raise RuntimeError(f"No encontré el símbolo en futures_exchange_info(): {symbol}")

    filters = {f.get("filterType"): f for f in syminfo.get("filters", [])}
    lot = filters.get("LOT_SIZE", {})
    min_qty = safe_float(lot.get("minQty", 0.0), 0.0)
    step_size = safe_float(lot.get("stepSize", 0.0), 1.0)

    min_notional = 0.0
    if "MIN_NOTIONAL" in filters:
        min_notional = safe_float(filters["MIN_NOTIONAL"].get("notional", 0.0), 0.0)

    out = {"minQty": min_qty, "stepSize": step_size, "minNotional": min_notional}
    _symbol_filters_cache[symbol] = out
    return out

def _floor_to_step(qty: float, step: float) -> float:
    if step <= 0:
        return float(qty)
    return math.floor(qty / step) * step

def set_margin_and_leverage():
    try:
        client.futures_change_margin_type(symbol=SIMBOLO, marginType=MARGIN_TYPE)
        print(f"✅ MarginType seteado: {MARGIN_TYPE}")
    except Exception as e:
        msg = str(e)
        if "No need to change margin type" not in msg and "code=-4046" not in msg:
            print(f"⚠️ No pude setear marginType ({MARGIN_TYPE}): {e}")

    try:
        client.futures_change_leverage(symbol=SIMBOLO, leverage=LEVERAGE)
        print(f"✅ Leverage seteado: {LEVERAGE}x")
    except Exception as e:
        print(f"⚠️ No pude setear leverage ({LEVERAGE}x): {e}")

def get_available_usdt() -> float:
    try:
        bal = client.futures_account_balance()
        for b in bal:
            if b.get("asset") == "USDT":
                return safe_float(b.get("availableBalance", b.get("balance", 0.0)), 0.0)
    except Exception:
        pass
    return 0.0

def calcular_cantidad(precio: float) -> float:
    filtros = _get_symbol_filters(SIMBOLO)
    min_qty = filtros["minQty"]
    step = filtros["stepSize"]
    min_notional = filtros["minNotional"]

    p = max(safe_float(precio, 0.0), 1e-9)
    desired_qty = float(USDT_POR_OPERACION) / p
    qty = _floor_to_step(desired_qty, step)

    if qty <= 0:
        return 0.0

    if min_qty > 0 and qty < min_qty:
        qty = _floor_to_step(min_qty, step)
        if qty < min_qty:
            qty = min_qty

    if min_notional > 0 and (qty * p) < min_notional:
        need_qty = min_notional / p
        qty = _floor_to_step(need_qty, step)
        if (qty * p) < min_notional:
            qty = qty + step

    avail = get_available_usdt()
    if avail > 0:
        notional = qty * p
        approx_margin = notional / max(LEVERAGE, 1)
        if approx_margin > (avail * 0.85):
            max_notional = (avail * 0.85) * max(LEVERAGE, 1)
            qty2 = _floor_to_step(max_notional / p, step)
            if qty2 > 0:
                qty = qty2

    return float(qty)

def ejecutar_orden(tipo, cantidad, reduce_only=False):
    if cantidad is None or float(cantidad) <= 0:
        print("⚠️ Cantidad calculada es 0.0; no ejecuto orden.")
        return False
    try:
        side = Client.SIDE_BUY if tipo == "compra" else Client.SIDE_SELL
        order_params = dict(
            symbol=SIMBOLO,
            side=side,
            type=Client.ORDER_TYPE_MARKET,
            quantity=float(cantidad)
        )
        if reduce_only:
            order_params["reduceOnly"] = True
        client.futures_create_order(**order_params)
        return True
    except Exception as e:
        print(f"❌ Error al ejecutar orden: {e}")
        return False

def reconciliar_posicion_inicio():
    global en_posicion, cantidad_operada, precio_entrada, hora_entrada
    global setup_quality_actual, max_favorable_pct, breakeven_armed

    try:
        modo_posicion = client.futures_get_position_mode()
        posiciones = client.futures_position_information(symbol=SIMBOLO)
    except Exception as e:
        raise RuntimeError(
            f"No se pudo reconciliar la posición Futures de {SIMBOLO}; "
            "inicio cancelado para evitar una entrada duplicada."
        ) from e

    if not isinstance(modo_posicion, dict) or modo_posicion.get("dualSidePosition") is not False:
        raise RuntimeError(
            "Modo de posición Futures inesperado o ambiguo. Este bot requiere One-way Mode; "
            "inicio cancelado."
        )

    if not isinstance(posiciones, list) or any(not isinstance(p, dict) for p in posiciones):
        raise RuntimeError(
            f"Binance devolvió una respuesta de posiciones inválida para {SIMBOLO}; "
            "inicio cancelado."
        )

    # Position Information V3 solo devuelve símbolos con posición u órdenes
    # abiertas. En One-way Mode, una lista vacía válida significa posición flat.
    if not posiciones:
        print(f"✅ Sin posición Futures abierta en {SIMBOLO}; estado local limpio.")
        return

    posiciones_simbolo = [p for p in posiciones if p.get("symbol") == SIMBOLO]
    if not posiciones_simbolo:
        raise RuntimeError(
            f"Binance no devolvió información de posición para {SIMBOLO}; "
            "inicio cancelado para evitar una entrada duplicada."
        )

    if any(p.get("positionSide") != "BOTH" for p in posiciones_simbolo):
        raise RuntimeError(
            f"Respuesta de posición incompatible con One-way Mode para {SIMBOLO}; "
            "inicio cancelado."
        )

    try:
        posiciones_con_cantidad = [
            (p, float(p.get("positionAmt", 0.0))) for p in posiciones_simbolo
        ]
    except (TypeError, ValueError) as e:
        raise RuntimeError(
            f"Binance devolvió positionAmt inválido para {SIMBOLO}; inicio cancelado."
        ) from e

    cortos = [cantidad for _, cantidad in posiciones_con_cantidad if cantidad < 0]
    if cortos:
        raise RuntimeError(
            f"Posición SHORT inesperada detectada en {SIMBOLO} "
            f"(positionAmt={sum(cortos)}). Este bot solo gestiona LONG; inicio cancelado."
        )

    largos = [(p, cantidad) for p, cantidad in posiciones_con_cantidad if cantidad > 0]
    if not largos:
        print(f"✅ Sin posición Futures abierta en {SIMBOLO}; estado local limpio.")
        return

    cantidad_real = sum(cantidad for _, cantidad in largos)
    try:
        precio_real = sum(
            float(p.get("entryPrice", 0.0)) * cantidad for p, cantidad in largos
        ) / cantidad_real
    except (TypeError, ValueError) as e:
        raise RuntimeError(
            f"Binance devolvió entryPrice inválido para {SIMBOLO}; inicio cancelado."
        ) from e

    if precio_real <= 0:
        raise RuntimeError(
            f"Binance devolvió entryPrice={precio_real} para una posición LONG abierta en "
            f"{SIMBOLO}; inicio cancelado."
        )

    en_posicion = True
    cantidad_operada = cantidad_real
    precio_entrada = precio_real
    # Los logs locales no guardan cantidad ni order/trade ID, por lo que no
    # permiten vincular con seguridad esta posición real con una compra previa.
    # None evita inventar una antigüedad y desactiva reglas basadas en tiempo.
    hora_entrada = None
    setup_quality_actual = "unknown"
    max_favorable_pct = 0.0
    breakeven_armed = False
    print(
        f"🔄 Posición LONG reconciliada desde Binance: {SIMBOLO} "
        f"qty={cantidad_operada} entryPrice={precio_entrada}."
    )
    print(
        "⚠️ No se pudo recuperar de forma fiable la hora original de entrada; "
        "las reglas de salida basadas en tiempo quedan desactivadas para esta posición."
    )

# =============================================================================
# CSV headers + writers
# =============================================================================
DIAG_HEADER = [
    "schema_version","timestamp","price",
    "atr_pct","volat_pct","vol_rel","bbp","rsi","roc","donchian_pos",
    "ATR_MIN_PCT","VOL_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI",
    "prob","p75_prob","p25_prob","umbral_compra","umbral_venta",
    "ATR_TP_K","ATR_SL_K","TP_FLOOR","SL_CEIL",
    "estado"
]
NOTRADE_HEADER = [
    "schema_version","timestamp","reason",
    "price","atr_pct","volat_pct","vol_rel","bbp","rsi","roc","donchian_pos",
    "ATR_MIN_PCT","VOL_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI"
]

QUALITY_HEADER = [
    "schema_version","timestamp","accion","setup_quality",
    "price","prob_compra","rsi","bbp","atr_pct","vol_rel","donchian_pos"
]

_ensure_csv(DIAG_CSV, DIAG_HEADER)
_ensure_csv(NOTRADE_CSV, NOTRADE_HEADER)
_ensure_csv(LOG_CSV, LOG_HEADER)
_ensure_csv(QUALITY_CSV, QUALITY_HEADER)

DIAG_NUMERIC_COLS = [
    "price","atr_pct","volat_pct","vol_rel","bbp","rsi","roc","donchian_pos",
    "ATR_MIN_PCT","VOL_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI",
    "prob","p75_prob","p25_prob","umbral_compra","umbral_venta",
    "ATR_TP_K","ATR_SL_K","TP_FLOOR","SL_CEIL"
]
NOTRADE_NUMERIC_COLS = [
    "price","atr_pct","volat_pct","vol_rel","bbp","rsi","roc","donchian_pos",
    "ATR_MIN_PCT","VOL_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI"
]
LOG_NUMERIC_COLS = ["precio", "prob_compra"] + COLUMNAS_MODELO
QUALITY_NUMERIC_COLS = ["price","prob_compra","rsi","bbp","atr_pct","vol_rel","donchian_pos"]

def write_diag(row: dict):
    row2 = {"schema_version": SCHEMA_VERSION, **row}
    row2 = sanitize_row_numeric(row2, DIAG_NUMERIC_COLS)
    pd.DataFrame([row2], columns=DIAG_HEADER).to_csv(DIAG_CSV, mode="a", header=False, index=False)

def write_notrade(reason: str, ctx: dict):
    row = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reason": str(reason),
        "price": ctx.get("price", np.nan),
        "atr_pct": ctx.get("atr_pct", np.nan),
        "volat_pct": ctx.get("volat_pct", np.nan),
        "vol_rel": ctx.get("vol_rel", np.nan),
        "bbp": ctx.get("bbp", np.nan),
        "rsi": ctx.get("rsi", np.nan),
        "roc": ctx.get("roc", np.nan),
        "donchian_pos": ctx.get("donchian_pos", np.nan),
        "ATR_MIN_PCT": ctx.get("ATR_MIN_PCT", np.nan),
        "VOL_MIN_PCT": ctx.get("VOL_MIN_PCT", np.nan),
        "VOL_MIN_REL": ctx.get("VOL_MIN_REL", np.nan),
        "BBP_MIN": ctx.get("BBP_MIN", np.nan),
        "RSI_LO": ctx.get("RSI_LO", np.nan),
        "RSI_HI": ctx.get("RSI_HI", np.nan)
    }
    row = sanitize_row_numeric(row, NOTRADE_NUMERIC_COLS)
    pd.DataFrame([row], columns=NOTRADE_HEADER).to_csv(NOTRADE_CSV, mode="a", header=False, index=False)

def registrar_log(accion, precio, prob, features_dict):
    log = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accion": str(accion),
        "precio": precio,
        "prob_compra": prob,
    }
    for col in COLUMNAS_MODELO:
        log[col] = features_dict.get(col, 0.0)

    log = sanitize_row_numeric(log, LOG_NUMERIC_COLS)

    df_log = pd.DataFrame([log], columns=LOG_HEADER)

    mode, header = ("a", False)
    if _needs_header_or_mismatch(LOG_CSV, LOG_HEADER):
        mode, header = ("w", True)
    df_log.to_csv(LOG_CSV, mode=mode, header=header, index=False)

def registrar_quality_flag(accion, setup_quality, precio, prob_compra, rsi, bbp, atr_pct, vol_rel, donchian_pos):
    row = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accion": str(accion),
        "setup_quality": str(setup_quality),
        "price": precio,
        "prob_compra": prob_compra,
        "rsi": rsi,
        "bbp": bbp,
        "atr_pct": atr_pct,
        "vol_rel": vol_rel,
        "donchian_pos": donchian_pos,
    }
    row = sanitize_row_numeric(row, QUALITY_NUMERIC_COLS)
    pd.DataFrame([row], columns=QUALITY_HEADER).to_csv(QUALITY_CSV, mode="a", header=False, index=False)

# =============================================================================
# Calidad de setup (soft flag)
# =============================================================================
def classify_setup_quality(rsi, bbp, atr_pct, vol_rel, donchian_pos):
    rsi = safe_float(rsi, 0.0)
    bbp = safe_float(bbp, 0.0)
    atr_pct = safe_float(atr_pct, 0.0)
    vol_rel = safe_float(vol_rel, 0.0)
    donchian_pos = safe_float(donchian_pos, 0.0)

    score = 0

    if rsi <= 65:
        score += 1
    elif rsi > 80:
        score -= 1

    if bbp >= 0.75:
        score += 1
    elif bbp < 0.55:
        score -= 1

    if atr_pct >= 0.0015:
        score += 1

    if vol_rel >= 0.90:
        score += 1

    if donchian_pos >= 0.75:
        score += 1

    if score >= 4:
        return "high"
    elif score >= 2:
        return "normal"
    return "weak"

def get_early_exit_params(setup_quality: str):
    if setup_quality == "high":
        return EARLY_EXIT_SECONDS_HIGH, EARLY_EXIT_MIN_MOVE_HIGH
    if setup_quality == "weak":
        return EARLY_EXIT_SECONDS_WEAK, EARLY_EXIT_MIN_MOVE_WEAK
    return EARLY_EXIT_SECONDS_NORMAL, EARLY_EXIT_MIN_MOVE_NORMAL

# =============================================================================
# Datos + Indicadores
# =============================================================================
def obtener_datos():
    base_limit = min(1499, WIN_CALIB + 200)
    last_df = pd.DataFrame()
    for extra in [0, 200]:
        limit = min(1499, base_limit + extra)
        klines = client.futures_klines(
            symbol=SIMBOLO,
            interval=Client.KLINE_INTERVAL_1MINUTE,
            limit=limit
        )
        df = pd.DataFrame(klines, columns=[
            "timestamp","o","h","l","c","v","_","_","_","_","_","_"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df["open"] = df["o"].astype(float)
        df["high"] = df["h"].astype(float)
        df["low"] = df["l"].astype(float)
        df["close"] = df["c"].astype(float)
        df["volume"] = df["v"].astype(float)
        df["precio"] = df["close"]

        df = calcular_indicadores(df).dropna().copy()
        last_df = df
        if len(df) >= WIN_CALIB:
            return df
    return last_df

# =============================================================================
# Calibraciones dinámicas
# =============================================================================
def calibrar_umbral_percentil(series, p, limits):
    if len(series) < 5:
        return limits[0]
    val = float(np.nanpercentile(series, p))
    return clip(val, limits[0], limits[1])

def calibrar_rsi_banda(rsi_series):
    if len(rsi_series) < 10:
        return (40, 60)
    q1 = float(np.nanpercentile(rsi_series, 25))
    q3 = float(np.nanpercentile(rsi_series, 75))
    med = float(np.nanpercentile(rsi_series, 50))
    iqr = max(1.0, q3 - q1)
    half_width = clip(0.35 * iqr, LIMITS["RSI_BAND_WIDTH"][0], LIMITS["RSI_BAND_WIDTH"][1])
    lo = clip(med - half_width, 0, 100)
    hi = clip(med + half_width, 0, 100)
    if hi - lo < 5:
        m = (hi + lo) / 2
        lo, hi = m - 2.5, m + 2.5
    return (lo, hi)

def calibrar_regimen_ATR(atr_pct_series):
    if len(atr_pct_series) < 10:
        return (2.2, 1.2, 0.0030, 0.0105)

    p25 = float(np.nanpercentile(atr_pct_series, 25))
    p75 = float(np.nanpercentile(atr_pct_series, 75))
    last = float(atr_pct_series.iloc[-1])

    if last >= p75:
        return (
            clip(2.6, *LIMITS["ATR_TP_K"]),
            clip(1.1, *LIMITS["ATR_SL_K"]),
            clip(0.0035, *LIMITS["TP_FLOOR"]),
            clip(0.0100, *LIMITS["SL_CEIL"])
        )
    elif last <= p25:
        return (
            clip(1.9, *LIMITS["ATR_TP_K"]),
            clip(1.3, *LIMITS["ATR_SL_K"]),
            clip(0.0030, *LIMITS["TP_FLOOR"]),
            clip(0.0110, *LIMITS["SL_CEIL"])
        )
    else:
        return (
            clip(2.2, *LIMITS["ATR_TP_K"]),
            clip(1.2, *LIMITS["ATR_SL_K"]),
            clip(0.0030, *LIMITS["TP_FLOOR"]),
            clip(0.0105, *LIMITS["SL_CEIL"])
        )

# =============================================================================
# Simulaciones (near-miss) - epoch seconds float
# =============================================================================
def _ensure_sim_csv():
    header = [
        "schema_version","origin","sample_weight",
        "timestamp_entry","price_entry","prob_entry","p75_prob","p25_prob","umbral_compra",
        "ATR_MIN_PCT","VOLAT_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI",
        "rsi_entry","atr_pct_entry","volat_pct_entry","vol_rel_entry","bbp_entry",
        "ema9_entry","ema21_entry","macd_hist_entry",
        "timestamp_eval","price_eval","prob_eval","atr_pct_eval","volat_pct_eval","vol_rel_eval","bbp_eval","ema9_eval","ema21_eval","macd_hist_eval",
        "label","return_pct","return_abs","fee_cost","notes"
    ]
    _ensure_csv(SIM_CSV, header)

def _coerce_sim_numeric(sim_df: pd.DataFrame) -> pd.DataFrame:
    num_cols = [
        "timestamp_entry","timestamp_eval",
        "price_entry","price_eval",
        "prob_entry","prob_eval",
        "atr_pct_entry","atr_pct_eval",
        "volat_pct_entry","volat_pct_eval",
        "vol_rel_entry","vol_rel_eval",
        "bbp_entry","bbp_eval",
        "ema9_entry","ema9_eval",
        "ema21_entry","ema21_eval",
        "macd_hist_entry","macd_hist_eval",
        "return_pct","return_abs","fee_cost",
        "sample_weight","p75_prob","p25_prob","umbral_compra",
        "ATR_MIN_PCT","VOLAT_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI",
        "rsi_entry"
    ]
    for c in num_cols:
        if c in sim_df.columns:
            sim_df[c] = pd.to_numeric(sim_df[c], errors="coerce")
    return sim_df

def _count_open_simulations():
    if not os.path.exists(SIM_CSV) or os.path.getsize(SIM_CSV) == 0:
        return 0
    df = pd.read_csv(SIM_CSV, usecols=["label"])
    return int((df["label"] == "not_evaluated").sum())

def _hour_quota_available():
    now = datetime.now()
    while sim_timestamps_hour and (now - sim_timestamps_hour[0]) > timedelta(hours=1):
        sim_timestamps_hour.popleft()
    return len(sim_timestamps_hour) < SIM_MAX_PER_HOUR

SIM_NUMERIC_COLS = [
    "sample_weight",
    "timestamp_entry","timestamp_eval",
    "price_entry","prob_entry","p75_prob","p25_prob","umbral_compra",
    "ATR_MIN_PCT","VOLAT_MIN_PCT","VOL_MIN_REL","BBP_MIN","RSI_LO","RSI_HI",
    "rsi_entry","atr_pct_entry","volat_pct_entry","vol_rel_entry","bbp_entry",
    "ema9_entry","ema21_entry","macd_hist_entry",
    "price_eval","prob_eval","atr_pct_eval","volat_pct_eval","vol_rel_eval","bbp_eval","ema9_eval","ema21_eval","macd_hist_eval",
    "return_pct","return_abs","fee_cost"
]

def log_simulated_entry(price, prob, p75, p25, umbral, ctx_features, notes="near_miss"):
    if not _hour_quota_available():
        return
    if _count_open_simulations() >= SIM_MAX_OPEN:
        return
    _ensure_sim_csv()

    now_ts = float(datetime.now().timestamp())

    row = {
        "schema_version": SIM_SCHEMA,
        "origin": "simulated",
        "sample_weight": 0.2,
        "timestamp_entry": now_ts,
        "price_entry": price,
        "prob_entry": prob,
        "p75_prob": p75 if p75 is not None else np.nan,
        "p25_prob": p25 if p25 is not None else np.nan,
        "umbral_compra": umbral if umbral is not None else np.nan,
        "ATR_MIN_PCT": ctx_features.get("ATR_MIN_PCT", np.nan),
        "VOLAT_MIN_PCT": ctx_features.get("VOL_MIN_PCT", np.nan),
        "VOL_MIN_REL": ctx_features.get("VOL_MIN_REL", np.nan),
        "BBP_MIN": ctx_features.get("BBP_MIN", np.nan),
        "RSI_LO": ctx_features.get("RSI_LO", np.nan),
        "RSI_HI": ctx_features.get("RSI_HI", np.nan),
        "rsi_entry": ctx_features.get("rsi", np.nan),
        "atr_pct_entry": ctx_features.get("atr_pct", np.nan),
        "volat_pct_entry": ctx_features.get("volat_pct", np.nan),
        "vol_rel_entry": ctx_features.get("vol_rel", np.nan),
        "bbp_entry": ctx_features.get("bbp", np.nan),
        "ema9_entry": ctx_features.get("ema_9", np.nan),
        "ema21_entry": ctx_features.get("ema_21", np.nan),
        "macd_hist_entry": ctx_features.get("macd_hist", np.nan),
        "timestamp_eval": np.nan,
        "price_eval": np.nan,
        "prob_eval": np.nan,
        "atr_pct_eval": np.nan,
        "volat_pct_eval": np.nan,
        "vol_rel_eval": np.nan,
        "bbp_eval": np.nan,
        "ema9_eval": np.nan,
        "ema21_eval": np.nan,
        "macd_hist_eval": np.nan,
        "label": "not_evaluated",
        "return_pct": np.nan,
        "return_abs": np.nan,
        "fee_cost": np.nan,
        "notes": str(notes)
    }

    row = sanitize_row_numeric(row, SIM_NUMERIC_COLS)
    pd.DataFrame([row]).to_csv(SIM_CSV, mode="a", header=False, index=False)
    sim_timestamps_hour.append(datetime.now())

def evaluate_simulations(horizon_min=SIM_HORIZON_MIN, fees_roundtrip_pct=SIM_FEES_ROUNDTRIP_PCT):
    if not os.path.exists(SIM_CSV) or os.path.getsize(SIM_CSV) == 0:
        return

    sim_df = pd.read_csv(SIM_CSV)
    if sim_df.empty or "label" not in sim_df.columns:
        return

    sim_df = _coerce_sim_numeric(sim_df)

    now = datetime.now()
    changed = False

    for idx, row in sim_df[sim_df["label"] == "not_evaluated"].iterrows():
        t_entry_epoch = safe_float(row.get("timestamp_entry", np.nan), np.nan)
        if not np.isfinite(t_entry_epoch):
            continue

        t_entry = datetime.fromtimestamp(float(t_entry_epoch))

        if (now - t_entry).total_seconds() < horizon_min * 60:
            continue

        eval_ts = t_entry + timedelta(minutes=horizon_min)
        start_ms = int(eval_ts.timestamp() * 1000)

        try:
            kl = client.futures_klines(
                symbol=SIMBOLO,
                interval=Client.KLINE_INTERVAL_1MINUTE,
                startTime=start_ms,
                limit=1
            )
            if not kl:
                kl2 = client.futures_klines(symbol=SIMBOLO, interval=Client.KLINE_INTERVAL_1MINUTE, limit=1)
                price_eval = float(kl2[-1][4])
            else:
                price_eval = float(kl[0][4])
        except Exception:
            continue

        price_entry = safe_float(row.get("price_entry", 0.0), 0.0)
        if price_entry <= 0:
            continue

        ret_pct = (price_eval - price_entry) / max(price_entry, 1e-9)
        fee_cost = fees_roundtrip_pct
        ret_pct_net = ret_pct - fee_cost

        atr_pct_entry = safe_float(row.get("atr_pct_entry", 0.0), 0.0)
        tp = max(2.2 * atr_pct_entry, 0.0025)
        sl = min(1.2 * atr_pct_entry, 0.0110)

        if ret_pct_net >= tp:
            label = "win"
        elif ret_pct_net <= -sl:
            label = "loss"
        else:
            label = "neutral"

        sim_df.loc[idx, "timestamp_eval"] = float(eval_ts.timestamp())
        sim_df.loc[idx, "price_eval"] = safe_float(price_eval, 0.0)
        sim_df.loc[idx, "return_pct"] = safe_float(ret_pct_net, 0.0)
        sim_df.loc[idx, "return_abs"] = safe_float(price_eval - price_entry, 0.0)
        sim_df.loc[idx, "fee_cost"] = safe_float(fee_cost, 0.0)
        sim_df.loc[idx, "label"] = label
        sim_df.loc[idx, "notes"] = str(sim_df.loc[idx, "notes"]) + f" | evaluated_h={horizon_min}m"
        changed = True

    if changed:
        sim_df.to_csv(SIM_CSV, index=False)

# =============================================================================
# Señales derivadas / overrides
# =============================================================================
def is_momentum(ema9, ema21, roc):
    return (ema9 > ema21) or (roc > 0.0)

def is_breakout(bbp, donchian_pos):
    return (bbp >= 0.72) or (donchian_pos >= 0.88)

def high_prob_override(prob, umbral, atr_pct, bbp, donchian_pos, ema9, ema21, roc):
    prob = safe_float(prob, np.nan)
    umbral = safe_float(umbral, np.nan)
    if np.isnan(prob) or np.isnan(umbral) or umbral <= 0:
        return False
    if prob < 0.99 * umbral:
        return False
    cond_atr = safe_float(atr_pct, 0.0) >= 0.0015
    cond_break = is_breakout(safe_float(bbp, 0.0), safe_float(donchian_pos, 0.0))
    cond_momo = is_momentum(safe_float(ema9, 0.0), safe_float(ema21, 0.0), safe_float(roc, 0.0))
    score = int(cond_atr) + int(cond_break) + int(cond_momo)
    return score >= 2

# =============================================================================
# Boot
# =============================================================================
set_margin_and_leverage()
reconciliar_posicion_inicio()
try:
    _ = _get_symbol_filters(SIMBOLO)
except Exception as e:
    print(f"⚠️ No pude cargar filtros de símbolo ({SIMBOLO}): {e}")

print("🤖 Bot IA v4.6 iniciado...\n")

# =============================================================================
# Main loop
# =============================================================================
while True:
    try:
        if (datetime.now() - _last_sim_cleanup) >= timedelta(minutes=5):
            evaluate_simulations()
            _last_sim_cleanup = datetime.now()

        df = obtener_datos()
        if df.empty or len(df) < WIN_CALIB:
            print(f"⚠️ No hay datos suficientes para calibrar (tengo {len(df)}, necesito {WIN_CALIB}). Reintentando...")
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        fila = df.iloc[-1].copy()
        precio = safe_float(fila.get("close", 0.0), 0.0)

        cantidad = calcular_cantidad(precio)
        if cantidad <= 0:
            print("⚠️ Cantidad quedó en 0 (por step/minQty/minNotional/balance). Esperando...")
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        # Series de calibración
        ctx = df.tail(WIN_CALIB).copy()
        vol_mean20 = safe_float(ctx["volume"].tail(WIN_VOLMEAN).mean(), 0.0)
        vol_rel_series = ctx["volume"] / max(vol_mean20, 1e-9)

        atr_pct_series = ctx["atr"] / ctx["close"].replace(0, np.nan)
        volat_pct_series = ctx["volatilidad"] / ctx["close"].replace(0, np.nan)
        bbp_series = ctx["bollinger_perc"]
        rsi_series = ctx["rsi"]

        ATR_MIN_PCT_raw = calibrar_umbral_percentil(atr_pct_series.dropna(), 52, LIMITS["ATR_MIN_PCT"])
        ATR_MIN_PCT = max(ATR_MIN_PCT_raw, 0.0014)
        VOLAT_MIN_PCT = calibrar_umbral_percentil(volat_pct_series.dropna(), 52, LIMITS["VOLAT_MIN_PCT"])
        VOL_MIN_REL = calibrar_umbral_percentil(vol_rel_series.dropna(), 40, LIMITS["VOL_MIN_REL"])
        BBP_MIN = calibrar_umbral_percentil(bbp_series.dropna(), 52, LIMITS["BBP_MIN"])
        RSI_LO, RSI_HI = calibrar_rsi_banda(rsi_series.dropna())
        ATR_TP_K, ATR_SL_K, TP_FLOOR, SL_CEIL = calibrar_regimen_ATR(atr_pct_series.dropna())

        # Contexto actual
        vol_mean20_now = safe_float(df["volume"].tail(WIN_VOLMEAN).mean(), 0.0)
        vol_rel_now = safe_float(fila.get("volume", 0.0), 0.0) / max(vol_mean20_now, 1e-9)

        atr = safe_float(fila.get("atr", 0.0), 0.0)
        atr_pct = atr / max(precio, 1e-9)
        volat = safe_float(fila.get("volatilidad", 0.0), 0.0)
        volat_pct = volat / max(precio, 1e-9)
        rsi = safe_float(fila.get("rsi", 0.0), 0.0)
        bbp = safe_float(fila.get("bollinger_perc", 0.0), 0.0)
        ema9 = safe_float(fila.get("ema_9", 0.0), 0.0)
        ema21 = safe_float(fila.get("ema_21", 0.0), 0.0)
        donchian_pos = safe_float(fila.get("donchian_pos", 0.0), 0.0)
        roc = safe_float(fila.get("roc", 0.0), 0.0)

        setup_quality = classify_setup_quality(rsi, bbp, atr_pct, vol_rel_now, donchian_pos)

        raw_row = build_model_row(fila, EXPECTED_COLS)

        try:
            _tmp = pd.DataFrame([raw_row], columns=EXPECTED_COLS)
            debug_find_non_float(_tmp, EXPECTED_COLS, label="raw_row_model")
        except Exception as _e:
            print("🧨 Falló debug model row:", _e)

        x = to_float_matrix_from_row(raw_row, EXPECTED_COLS)

        proba = modelo.predict_proba(x)[0]
        prob_compra = safe_float(proba[1], 0.0)
        ultimas_probabilidades.append(prob_compra)

        if len(ultimas_probabilidades) < HISTORIAL_PROBAS:
            print("⏳ Esperando historial de confianza...")
            write_diag({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "price": precio, "atr_pct": atr_pct, "volat_pct": volat_pct, "vol_rel": vol_rel_now,
                "bbp": bbp, "rsi": rsi, "roc": roc, "donchian_pos": donchian_pos,
                "ATR_MIN_PCT": ATR_MIN_PCT, "VOL_MIN_PCT": VOLAT_MIN_PCT,
                "VOL_MIN_REL": VOL_MIN_REL, "BBP_MIN": BBP_MIN, "RSI_LO": RSI_LO, "RSI_HI": RSI_HI,
                "prob": prob_compra, "p75_prob": np.nan, "p25_prob": np.nan,
                "umbral_compra": np.nan, "umbral_venta": np.nan,
                "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                "estado": "blocked"
            })
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        p75 = float(np.percentile(ultimas_probabilidades, 75))
        p25 = float(np.percentile(ultimas_probabilidades, 25))
        MIN_PROB_DIN = clip(max(0.55, p75 * 1.02), *LIMITS["MIN_PROB_DIN"])
        umbral_compra = max(p75 * 1.03, MIN_PROB_DIN)
        umbral_venta = p25 * 0.95

        ctx_row = {
            "price": precio,
            "atr_pct": atr_pct, "volat_pct": volat_pct, "vol_rel": vol_rel_now,
            "bbp": bbp, "rsi": rsi, "roc": roc, "donchian_pos": donchian_pos,
            "ATR_MIN_PCT": ATR_MIN_PCT, "VOL_MIN_PCT": VOLAT_MIN_PCT,
            "VOL_MIN_REL": VOL_MIN_REL, "BBP_MIN": BBP_MIN, "RSI_LO": RSI_LO, "RSI_HI": RSI_HI,
        }

        breakout_ok = is_breakout(bbp, donchian_pos)
        momentum_ok = is_momentum(ema9, ema21, roc)
        override_ok = high_prob_override(prob_compra, umbral_compra, atr_pct, bbp, donchian_pos, ema9, ema21, roc)

        try:
            _tmp2 = pd.DataFrame([raw_row], columns=EXPECTED_COLS)
            debug_find_non_float(_tmp2, EXPECTED_COLS, label="raw_row_model_pre_notrade")
        except Exception as _e:
            print("🧨 Falló debug pre-notrade:", _e)

        if (RSI_LO <= rsi <= RSI_HI) and not (breakout_ok or override_ok):
            reason = f"RSI neutro [{RSI_LO:.1f}-{RSI_HI:.1f}] | {rsi:.1f}"
            print(f"⛔ {reason} | setup={setup_quality}")
            write_notrade(reason, ctx_row)
            write_diag({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **ctx_row,
                "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                "estado": "blocked"
            })
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        if (atr_pct < ATR_MIN_PCT) and not override_ok:
            reason = f"ATR% bajo {pct(atr_pct):.2f}% < {pct(ATR_MIN_PCT):.2f}%"
            print(f"⛔ {reason} | setup={setup_quality}")
            write_notrade(reason, ctx_row)
            write_diag({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **ctx_row,
                "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                "estado": "blocked"
            })
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        if (volat_pct < VOLAT_MIN_PCT) and not (override_ok or breakout_ok):
            reason = f"Vol% baja {pct(volat_pct):.2f}% < {pct(VOLAT_MIN_PCT):.2f}%"
            print(f"⛔ {reason} | setup={setup_quality}")
            write_notrade(reason, ctx_row)
            write_diag({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **ctx_row,
                "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                "estado": "blocked"
            })
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        if (vol_rel_now < VOL_MIN_REL) and not (breakout_ok or override_ok):
            reason = f"VolRel bajo {vol_rel_now:.2f} < {VOL_MIN_REL:.2f}"
            print(f"⛔ {reason} | setup={setup_quality}")
            write_notrade(reason, ctx_row)
            write_diag({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **ctx_row,
                "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                "estado": "blocked"
            })
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        if not (momentum_ok or breakout_ok or override_ok):
            reason = "Sin momentum/rompimiento (EMA9<=EMA21 y ROC<=0 y BBP<0.72 y Donchian<0.88)"
            print(f"⛔ {reason} | setup={setup_quality}")
            write_notrade(reason, ctx_row)
            write_diag({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **ctx_row,
                "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                "estado": "blocked"
            })
            time.sleep(TIEMPO_ENTRE_ITERACIONES)
            continue

        print(
            f"{datetime.now().strftime('%H:%M:%S')} | P:{precio:.5f} Prob:{prob_compra:.2f} "
            f"| Buy>{umbral_compra:.2f} / Sell<{umbral_venta:.2f} "
            f"| ATR%:{pct(atr_pct):.2f} (min:{pct(ATR_MIN_PCT):.2f}) "
            f"| Vol%:{pct(volat_pct):.2f} (min:{pct(VOLAT_MIN_PCT):.2f}) "
            f"| VolRel:{vol_rel_now:.2f} (min:{VOL_MIN_REL:.2f}) "
            f"| BBP:{bbp:.2f} | RSI:{rsi:.1f} | ROC:{roc:.4f} | Dpos:{donchian_pos:.2f} "
            f"| Qty:{cantidad:.6f} | Q:{setup_quality}"
        )

        write_diag({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **ctx_row,
            "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
            "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
            "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K, "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
            "estado": "ok"
        })

        # Entradas / Salidas
        if (not en_posicion) and (prob_compra >= umbral_compra):
            if ejecutar_orden("compra", cantidad):
                en_posicion = True
                precio_entrada = precio
                hora_entrada = datetime.now()
                cantidad_operada = cantidad
                setup_quality_actual = setup_quality

                # Reset de estado de gestión para ESTA operación.
                max_favorable_pct = 0.0
                breakeven_armed = False

                features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                registrar_log("compra", precio, prob_compra, features_for_log)

                registrar_quality_flag(
                    accion="compra",
                    setup_quality=setup_quality_actual,
                    precio=precio,
                    prob_compra=prob_compra,
                    rsi=rsi,
                    bbp=bbp,
                    atr_pct=atr_pct,
                    vol_rel=vol_rel_now,
                    donchian_pos=donchian_pos
                )

                print(f"🟢 COMPRA ejecutada | setup_quality={setup_quality_actual}")

        elif en_posicion:
            cambio_pct = (precio - precio_entrada) / max(precio_entrada, 1e-9)

            # ============================================================
            # Contexto temporal + memoria del mejor avance (MFE simplificado)
            # ============================================================
            tiempo_en_trade = (
                (datetime.now() - hora_entrada).total_seconds()
                if hora_entrada is not None else 0.0
            )
            max_hold = get_max_hold_seconds(setup_quality_actual)

            # Guardamos el mejor avance observado durante TODO el trade.
            max_favorable_pct = max(max_favorable_pct, cambio_pct)

            # El breakeven se "arma" y NO se desarma si el precio retrocede.
            if (not breakeven_armed) and (max_favorable_pct >= BREAKEVEN_TRIGGER):
                breakeven_armed = True
                print(
                    f"🛡️ BREAKEVEN ARMADO | mejor avance={pct(max_favorable_pct):.2f}% "
                    f"| floor≈{pct(BREAKEVEN_EXIT_FLOOR):.2f}%"
                )

            # ============================================================
            # TP / SL base
            # ============================================================
            tp_dyn = clip(
                max(ATR_TP_K * atr_pct, LIMITS["TP_FLOOR"][0]),
                *LIMITS["TP_FLOOR"]
            )
            sl_base = clip(
                min(ATR_SL_K * atr_pct, LIMITS["SL_CEIL"][1]),
                *LIMITS["SL_CEIL"]
            )

            # ============================================================
            # CAPA 1: SL PROGRESIVO
            # A medida que envejece el trade, reducimos la pérdida tolerada.
            # ============================================================
            if tiempo_en_trade >= max_hold * 0.75:
                sl_dyn = sl_base * SL_REDUCE_2
                sl_stage = "75%"
            elif tiempo_en_trade >= max_hold * 0.50:
                sl_dyn = sl_base * SL_REDUCE_1
                sl_stage = "50%"
            else:
                sl_dyn = sl_base
                sl_stage = "base"

            # ============================================================
            # 1) TAKE PROFIT tiene prioridad.
            # Así un trade que ya alcanzó TP no es cerrado como timeout/early.
            # ============================================================
            if cambio_pct >= tp_dyn:
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (TP dyn)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (TP dyn)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    print(
                        f"✅ VENTA TP dyn (+{pct(cambio_pct):.2f}%, tp={pct(tp_dyn):.2f}%) "
                        f"| MFE={pct(max_favorable_pct):.2f}% | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

                    time.sleep(TIEMPO_ENTRE_ITERACIONES)
                    continue

            # ============================================================
            # CAPA 2: PROTECT PROFIT / BREAKEVEN REAL
            #
            # IMPORTANTE:
            # Antes se hacía:
            #     if cambio_pct >= trigger:
            #         sl_dyn = max(sl_dyn, 0)
            #
            # Eso NO protegía nada porque sl_dyn es una distancia positiva.
            #
            # Ahora recordamos que el trade YA tocó +0.25% y, si luego vuelve
            # hasta el floor aproximado de fees, cerramos.
            # ============================================================
            if breakeven_armed and cambio_pct <= BREAKEVEN_EXIT_FLOOR:
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (PROTECT PROFIT)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (PROTECT PROFIT)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    write_diag({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        **ctx_row,
                        "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                        "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                        "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K,
                        "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                        "estado": "exit-protect-profit"
                    })

                    print(
                        f"🛡️ PROTECT PROFIT: Δ={pct(cambio_pct):.2f}% "
                        f"| MFE={pct(max_favorable_pct):.2f}% "
                        f"| floor≈{pct(BREAKEVEN_EXIT_FLOOR):.2f}% "
                        f"| t={int(tiempo_en_trade)}s | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

                    time.sleep(TIEMPO_ENTRE_ITERACIONES)
                    continue

            # ============================================================
            # 2) STOP LOSS progresivo
            # ============================================================
            if cambio_pct <= -sl_dyn:
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (SL dyn)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (SL dyn)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    print(
                        f"🛑 VENTA SL dyn ({pct(cambio_pct):.2f}%, sl={pct(sl_dyn):.2f}%) "
                        f"| base_sl={pct(sl_base):.2f}% | stage={sl_stage} "
                        f"| t={int(tiempo_en_trade)}s/{max_hold}s "
                        f"| MFE={pct(max_favorable_pct):.2f}% | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

                    time.sleep(TIEMPO_ENTRE_ITERACIONES)
                    continue

            # ============================================================
            # Defensive EARLY EXIT dependiente de quality
            # ============================================================
            early_exit_seconds_dyn, early_exit_min_move_dyn = get_early_exit_params(setup_quality_actual)

            weak_move = abs(cambio_pct) < early_exit_min_move_dyn
            weak_prob = (
                prob_compra <= umbral_compra
                if EARLY_EXIT_REQUIRE_WEAK_PROB else True
            )

            if (
                tiempo_en_trade >= early_exit_seconds_dyn
                and weak_move
                and weak_prob
            ):
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (EARLY EXIT)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (EARLY EXIT)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    write_diag({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        **ctx_row,
                        "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                        "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                        "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K,
                        "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                        "estado": "exit-early"
                    })

                    print(
                        f"🟡 EARLY EXIT: {int(tiempo_en_trade)}s | Δ={pct(cambio_pct):.2f}% "
                        f"(abs<{pct(early_exit_min_move_dyn):.2f}%) "
                        f"| MFE={pct(max_favorable_pct):.2f}% | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

                    time.sleep(TIEMPO_ENTRE_ITERACIONES)
                    continue

            # ============================================================
            # CAPA 3: HARD TIME-BASED EXIT
            # weak=15m, normal=25m, high=35m
            # ============================================================
            if tiempo_en_trade >= max_hold:
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (TIMEOUT)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (TIMEOUT)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    write_diag({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        **ctx_row,
                        "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                        "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                        "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K,
                        "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                        "estado": "exit-timeout"
                    })

                    print(
                        f"⏰ TIMEOUT EXIT: {int(tiempo_en_trade)}s/{max_hold}s "
                        f"| Δ={pct(cambio_pct):.2f}% "
                        f"| MFE={pct(max_favorable_pct):.2f}% | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

                    time.sleep(TIEMPO_ENTRE_ITERACIONES)
                    continue

            # ============================================================
            # BAILOUT legado (queda intacto como última red temporal)
            # Con max_hold <= 35m normalmente TIMEOUT ocurrirá antes,
            # pero lo conservamos para no eliminar funcionalidad previa.
            # ============================================================
            stuck = abs(cambio_pct) < BAILOUT_MIN_PROGRESS
            loss_gate = (cambio_pct < 0.0) if BAILOUT_ONLY_IF_LOSS else True

            if (
                tiempo_en_trade >= BAILOUT_SECONDS
                and stuck
                and loss_gate
            ):
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (BAILOUT)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (BAILOUT)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    write_diag({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        **ctx_row,
                        "prob": prob_compra, "p75_prob": p75, "p25_prob": p25,
                        "umbral_compra": umbral_compra, "umbral_venta": umbral_venta,
                        "ATR_TP_K": ATR_TP_K, "ATR_SL_K": ATR_SL_K,
                        "TP_FLOOR": TP_FLOOR, "SL_CEIL": SL_CEIL,
                        "estado": "exit-bailout"
                    })

                    print(
                        f"🟠 BAILOUT: {int(tiempo_en_trade)}s | Δ={pct(cambio_pct):.2f}% "
                        f"| MFE={pct(max_favorable_pct):.2f}% | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

                    time.sleep(TIEMPO_ENTRE_ITERACIONES)
                    continue

            # ============================================================
            # Salida IA original: se conserva.
            # ============================================================
            if (
                hora_entrada is not None
                and tiempo_en_trade >= TIEMPO_MIN_HOLD
                and prob_compra <= umbral_venta
            ):
                if ejecutar_orden("venta", cantidad_operada, reduce_only=True):
                    features_for_log = {k: safe_float(fila.get(k, 0.0), 0.0) for k in COLUMNAS_MODELO}
                    registrar_log("venta (IA)", precio, prob_compra, features_for_log)

                    registrar_quality_flag(
                        accion="venta (IA)",
                        setup_quality=setup_quality_actual,
                        precio=precio,
                        prob_compra=prob_compra,
                        rsi=rsi,
                        bbp=bbp,
                        atr_pct=atr_pct,
                        vol_rel=vol_rel_now,
                        donchian_pos=donchian_pos
                    )

                    print(
                        f"📉 VENTA IA. Δ={pct(cambio_pct):.2f}% "
                        f"| Prob {prob_compra:.2f} < {umbral_venta:.2f} "
                        f"| MFE={pct(max_favorable_pct):.2f}% | Q={setup_quality_actual}"
                    )

                    en_posicion = False
                    hora_entrada = None
                    cantidad_operada = 0.0
                    setup_quality_actual = "unknown"
                    max_favorable_pct = 0.0
                    breakeven_armed = False

        # Near-miss
        if (not en_posicion) and (prob_compra >= umbral_compra * SIM_TRIGGER_FACTOR) and (prob_compra < umbral_compra):
            ctx_row_sim = dict(ctx_row)
            ctx_row_sim["ema_9"] = ema9
            ctx_row_sim["ema_21"] = ema21
            ctx_row_sim["macd_hist"] = safe_float(fila.get("macd_hist", 0.0), 0.0)
            log_simulated_entry(precio, prob_compra, p75, p25, umbral_compra, ctx_row_sim, notes="near_miss_passed_filters")

    except Exception as e:
        print(f"❌ Error: {e}")
        traceback.print_exc()

    time.sleep(TIEMPO_ENTRE_ITERACIONES)
