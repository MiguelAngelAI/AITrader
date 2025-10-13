# indicators/indicadores.py

"""
AITrader — Indicadores Técnicos

Este módulo contiene una colección de funciones para calcular indicadores
técnicos sobre velas OHLCV, incluyendo RSI, EMAs, Bollinger Bands,
Donchian Channels, ATR, Volatilidad, Momentum, y más.

Pensado como librería reutilizable y compatible con pipelines de ML.

Autor: Miguel Ángel Monturiol Castillo
"""

import pandas as pd
import numpy as np

def ema(series, window):
    return series.ewm(span=window, adjust=False).mean()

def rsi(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def macd(series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger(series, window=20, num_std=2):
    sma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    perc = (series - lower) / (upper - lower)
    return upper, lower, perc

def roc(series, period=5):
    return series.pct_change(periods=period)

def atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def donchian_channels(df, window=20):
    high = df["high"].rolling(window).max()
    low = df["low"].rolling(window).min()
    mid = (high + low) / 2
    pos = (df["close"] - low) / (high - low)
    return high, low, high - low, pos

def volumen_relativo(df, window=20):
    vol = df["volume"]
    mean_vol = vol.rolling(window).mean()
    return vol / mean_vol

def volatilidad(df, window=10):
    return df["close"].pct_change().rolling(window).std()

def momentum(df, window=5):
    return df["close"].diff(window)

# Función agregada para aplicar todos los indicadores
def aplicar_indicadores(df):
    df = df.copy()

    df["ema_9"] = ema(df["close"], 9)
    df["ema_21"] = ema(df["close"], 21)
    df["ema_diff"] = df["ema_9"] - df["ema_21"]

    df["rsi"] = rsi(df["close"])
    df["macd"], df["macd_signal"], df["macd_hist"] = macd(df["close"])

    df["bollinger_upper"], df["bollinger_lower"], df["bollinger_perc"] = bollinger(df["close"])

    df["roc"] = roc(df["close"])
    df["atr"] = atr(df)
    df["donchian_high"], df["donchian_low"], df["donchian_range"], df["donchian_pos"] = donchian_channels(df)

    df["vol_rel"] = volumen_relativo(df)
    df["volat"] = volatilidad(df)
    df["momentum"] = momentum(df)

    return df
