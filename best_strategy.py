"""
Strategy v14 — Donchian Breakout + EMA200 Trend + ADX/ATR/RSI + MACD Histogram Filter
Changes from v13:
- Added MACD histogram filter to improve signal quality.
- Kept signal hold bars to maintain trade frequency.
- Minor refactor for clarity.
"""

import pandas as pd
import pandas_ta as ta
from utils import get_ta_column, make_shift_mask, safe_bbands, safe_stoch

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PARAMS = {
    # Donchian channel
    "donchian_period": 20,

    # Trend bias
    "ema_trend": 200,

    # ADX trend strength
    "adx_period": 14,
    "adx_min": 15,                 # relaxed for more signals

    # ATR volatility filter
    "atr_period": 14,
    "atr_sma_period": 14,
    "atr_vol_mult": 0.6,           # relaxed for more signals

    # RSI filter
    "rsi_period": 14,
    "rsi_lower": 30,
    "rsi_upper": 70,

    # MACD filter
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,

    # Signal handling
    "signal_hold_bars": 1,         # keep entry signal for current + next bar
    "max_holding_bars": 20,

    # Position sizing
    "risk_pct": 0.01,
    "atr_stop_mult": 2.0,
}


# ----------------------------------------------------------------------
# Signal generation
# ----------------------------------------------------------------------
def generate_signals(df: pd.DataFrame) -> pd.Series:
    """
    Returns a Series aligned with df.index:
        1   → long entry/hold
       -1   → short entry/hold
        0   → flat
    """
    # ------------------------------
    # Indicator calculations
    # ------------------------------
    ema_trend = ta.ema(df["close"], length=PARAMS["ema_trend"])

    # Donchian channel (previous period high/low)
    donchian_high = df["high"].rolling(window=PARAMS["donchian_period"], min_periods=1).max().shift(1)
    donchian_low = df["low"].rolling(window=PARAMS["donchian_period"], min_periods=1).min().shift(1)

    # ADX
    adx_res = ta.adx(df["high"], df["low"], df["close"], length=PARAMS["adx_period"])
    adx = get_ta_column(adx_res, "ADX")

    # ATR and its SMA
    atr = ta.atr(df["high"], df["low"], df["close"], length=PARAMS["atr_period"])
    atr_sma = ta.sma(atr, length=PARAMS["atr_sma_period"])

    # RSI
    rsi = ta.rsi(df["close"], length=PARAMS["rsi_period"])

    # MACD histogram
    macd_res = ta.macd(df["close"],
                       fast=PARAMS["macd_fast"],
                       slow=PARAMS["macd_slow"],
                       signal=PARAMS["macd_signal"])
    macd_hist = get_ta_column(macd_res, "MACDh")

    # ------------------------------
    # Filters
    # ------------------------------
    up_trend = df["close"] > ema_trend
    down_trend = df["close"] < ema_trend

    adx_ok = adx >= PARAMS["adx_min"]
    atr_ok = (atr > PARAMS["atr_vol_mult"] * atr_sma).fillna(False)

    rsi_long_ok = rsi > PARAMS["rsi_lower"]
    rsi_short_ok = rsi < PARAMS["rsi_upper"]

    macd_long_ok = macd_hist > 0
    macd_short_ok = macd_hist < 0

    # ------------------------------
    # Raw entry signals
    # ------------------------------
    long_entry = (
        (df["close"] > donchian_high) &
        up_trend &
        adx_ok &
        atr_ok &
        rsi_long_ok &
        macd_long_ok
    )

    short_entry = (
        (df["close"] < donchian_low) &
        down_trend &
        adx_ok &
        atr_ok &
        rsi_short_ok &
        macd_short_ok
    )

    long_entry = long_entry.fillna(False)
    short_entry = short_entry.fillna(False)

    # ------------------------------
    # Build signal series with hold bars
    # ------------------------------
    signal = pd.Series(0, index=df.index, dtype=int)
    signal[long_entry] = 1
    signal[short_entry] = -1

    hold = PARAMS["signal_hold_bars"]
    if hold > 0:
        for i in range(1, hold + 1):
            shifted_long = make_shift_mask(long_entry, -i, fill_value=False)
            shifted_short = make_shift_mask(short_entry, -i, fill_value=False)
            signal = signal + shifted_long.astype(int) - shifted_short.astype(int)

    signal = signal.clip(-1, 1)

    return signal


# ----------------------------------------------------------------------
# Position sizing
# ----------------------------------------------------------------------
def get_position_size(capital: float, price: float, atr: float) -> float:
    """
    Fixed‑fractional risk: risk_pct of capital per trade.
    Stop‑loss distance = atr_stop_mult * ATR (fallback to 2 % of price).
    """
    risk_amount = capital * PARAMS["risk_pct"]
    sl_distance = PARAMS["atr_stop_mult"] * atr if atr > 0 else price * 0.02
    if sl_distance <= 0:
        sl_distance = price * 0.02
    size = risk_amount / sl_distance
    return size