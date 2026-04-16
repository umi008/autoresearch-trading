"""
Strategy v23 — Donchian Breakout + EMA Trend + MACD, ADX & RSI Filters

Changes:
- Added RSI momentum filter (55/45) to improve signal quality.
- Kept existing volatility (ATR) and trend (EMA200) filters.
- Maintained entry‑only signal (signal_hold_bars = 0) for higher turnover.
"""

import pandas as pd
import pandas_ta as ta
from utils import get_ta_column, make_shift_mask, safe_stoch

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PARAMS = {
    # Trend
    "ema_trend": 200,

    # Donchian breakout
    "donchian_period": 20,

    # MACD
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,

    # ADX
    "adx_period": 14,
    "adx_min": 15,

    # RSI momentum filter
    "rsi_period": 14,
    "rsi_long_thr": 55,
    "rsi_short_thr": 45,

    # ATR volatility guard
    "atr_period": 14,
    "atr_sma_period": 14,
    "atr_vol_mult": 0.07,
    "atr_stop_mult": 2.0,

    # Signal handling
    "signal_hold_bars": 0,   # entry bar only
    "max_holding_bars": 20,  # forced flat after N bars

    # Position sizing
    "risk_pct": 0.008,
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
    # ----- Indicators ----------------------------------------------------
    ema_trend = ta.ema(df["close"], length=PARAMS["ema_trend"])

    # Donchian channel (previous bar high/low)
    donchian_high = df["high"].rolling(PARAMS["donchian_period"], min_periods=1).max().shift(1)
    donchian_low = df["low"].rolling(PARAMS["donchian_period"], min_periods=1).min().shift(1)

    macd_res = ta.macd(
        df["close"],
        fast=PARAMS["macd_fast"],
        slow=PARAMS["macd_slow"],
        signal=PARAMS["macd_signal"],
    )
    macd_hist = get_ta_column(macd_res, "MACDh")

    adx_res = ta.adx(df["high"], df["low"], df["close"], length=PARAMS["adx_period"])
    adx = get_ta_column(adx_res, "ADX")

    rsi = ta.rsi(df["close"], length=PARAMS["rsi_period"])

    atr = ta.atr(df["high"], df["low"], df["close"], length=PARAMS["atr_period"])
    atr_sma = ta.sma(atr, length=PARAMS["atr_sma_period"])

    # ----- Filters --------------------------------------------------------
    trend_long = df["close"] > ema_trend
    trend_short = df["close"] < ema_trend

    breakout_long = df["close"] > donchian_high
    breakout_short = df["close"] < donchian_low

    macd_long = macd_hist > 0
    macd_short = macd_hist < 0

    adx_ok = adx >= PARAMS["adx_min"]
    atr_ok = (atr > PARAMS["atr_vol_mult"] * atr_sma).fillna(False)

    rsi_long = rsi > PARAMS["rsi_long_thr"]
    rsi_short = rsi < PARAMS["rsi_short_thr"]

    # ----- Entry logic ----------------------------------------------------
    long_entry = breakout_long & trend_long & macd_long & adx_ok & atr_ok & rsi_long
    short_entry = breakout_short & trend_short & macd_short & adx_ok & atr_ok & rsi_short

    long_entry = long_entry.fillna(False)
    short_entry = short_entry.fillna(False)

    # ----- Build signal series ---------------------------------------------
    signal = pd.Series(0, index=df.index, dtype=int)
    signal[long_entry] = 1
    signal[short_entry] = -1

    # Apply max holding bar rule: after entry, force flat after N bars
    hold = PARAMS["max_holding_bars"]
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