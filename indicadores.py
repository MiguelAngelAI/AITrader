import pandas as pd
import numpy as np

def calcular_indicadores(df):
    df = df.copy()

    # RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-6)
    df["rsi"] = 100 - (100 / (1 + rs))

    # EMAs y diferencia
    df["ema_9"] = df["close"].ewm(span=9).mean()
    df["ema_21"] = df["close"].ewm(span=21).mean()
    df["ema_diff"] = df["ema_9"] - df["ema_21"]

    # MACD
    exp1 = df["close"].ewm(span=12).mean()
    exp2 = df["close"].ewm(span=26).mean()
    df["macd"] = exp1 - exp2
    df["macd_signal"] = df["macd"].ewm(span=9).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Bollinger Bands
    rolling_mean = df["close"].rolling(window=20).mean()
    rolling_std = df["close"].rolling(window=20).std()
    df["bollinger_upper"] = rolling_mean + 2 * rolling_std
    df["bollinger_lower"] = rolling_mean - 2 * rolling_std
    df["bollinger_perc"] = (df["close"] - df["bollinger_lower"]) / (
        df["bollinger_upper"] - df["bollinger_lower"] + 1e-6)

    # ROC y volatilidad
    df["roc"] = df["close"].pct_change(periods=5)
    df["volatilidad"] = df["close"].rolling(5).std()
    df["cambio_3min"] = df["close"].pct_change(periods=3)

    # Nuevos indicadores:
    df["taker_base_vol"] = df["volume"]  # Reutilizado
    df["taker_quote_vol"] = df["volume"] * df["close"]
    df["num_trades"] = np.random.randint(50, 150, size=len(df))  # Placeholder si no disponible

    # ATR
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"]
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(window=14).mean()

    # Donchian Channels
    df["donchian_high"] = df["close"].rolling(window=20).max()
    df["donchian_low"] = df["close"].rolling(window=20).min()
    df["donchian_range"] = df["donchian_high"] - df["donchian_low"]
    df["donchian_pos"] = (df["close"] - df["donchian_low"]) / (
        df["donchian_range"] + 1e-6)

    return df
