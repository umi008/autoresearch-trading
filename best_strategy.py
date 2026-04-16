"""
Strategy v12 — Donchian Breakout with ADX & ATR Filters + EMA Trend Bias

Changes from v11:
- Replaced EMA cross + MACD confirmation with classic Donchian breakout logic.
- Added EMA‑200 trend filter to bias direction.
- Kept ADX strength and ATR volatility filters for robustness.
- Simplified signal handling while preserving hold‑bars functionality.
"""

import pandas as pd
import pandas_ta as ta
from utils import get_ta_column, make_shift_mask

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PARAMS = {
    # Donchian channel
    "donchian_period": 20,          # look‑back for high/low breakout

    # Trend bias
    "ema_trend": 200,               # EMA200 for directional filter

    # ADX trend strength
    "adx_period": 14,
    "adx_min": 20,                  # require moderate trend

    # ATR volatility filter
    "atr_period": 14,
    "atr_sma_period": 14,
    "atr_vol_mult": 0.8,            # ATR must be > mult * SMA(ATR)

    # Signal handling
    "signal_hold_bars": 1,          # keep entry signal for current bar + next bar
    "max_holding_bars": 20,         # engine enforced flat after N bars

    # Position sizing
    "risk_pct": 0.01,               # 1 % of capital per trade
    "atr_stop_mult": 2.0,           # stop‑loss distance = mult * ATR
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
    # --------------------------------------------------------------
    # Indicator calculations
    # --------------------------------------------------------------
    # EMA 200 – trend direction
    ema_trend = ta.ema(df["close"], length=PARAMS["ema_trend"])

    # Donchian channel: previous period high/low (exclude current bar)
    rolling_high = df["high"].rolling(window=PARAMS["donchian_period"], min_periods=1)
    rolling_low = df["low"].rolling(window=PARAMS["donchian_period"], min_periods=1)
    donchian_high = rolling_high.max().shift(1)   # breakout level
    donchian_low = rolling_low.min().shift(1)

    # ADX
    adx_res = ta.adx(df["high"], df["low"], df["close"], length=PARAMS["adx_period"])
    adx = get_ta_column(adx_res, "ADX")

    # ATR and its SMA for volatility filter
    atr = ta.atr(df["high"], df["low"], df["close"], length=PARAMS["atr_period"])
    atr_sma = ta.sma(atr, length=PARAMS["atr_sma_period"])

    # --------------------------------------------------------------
    # Filters
    # --------------------------------------------------------------
    up_trend = df["close"] > ema_trend
    down_trend = df["close"] < ema_trend

    adx_ok = adx >= PARAMS["adx_min"]
    atr_ok = (atr > PARAMS["atr_vol_mult"] * atr_sma).fillna(False)

    # --------------------------------------------------------------
    # Raw entry signals
    # --------------------------------------------------------------
    long_entry = (
        (df["close"] > donchian_high) &
        up_trend &
        adx_ok &
        atr_ok
    )

    short_entry = (
        (df["close"] < donchian_low) &
        down_trend &
        adx_ok &
        atr_ok
    )

    long_entry = long_entry.fillna(False)
    short_entry = short_entry.fillna(False)

    # --------------------------------------------------------------
    # Build signal series with optional hold bars
    # --------------------------------------------------------------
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