"""
Strategy v38 — EMA200 trend + RSI extremes + Bollinger Band bounce,
ATR volatility filter, stop‑loss based on ATR, and max‑holding exit.
"""

import pandas as pd
import pandas_ta as ta
from utils import get_ta_column, make_shift_mask

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PARAMS = {
    # Trend filter
    "ema_trend_len": 200,

    # RSI extremes
    "rsi_len": 14,
    "rsi_oversold": 30,
    "rsi_overbought": 70,

    # Bollinger Bands bounce
    "bb_len": 20,
    "bb_std": 2.0,
    "bb_touch_distance": 0.5,   # price within 0.5 * std from band

    # ATR volatility guard
    "atr_len": 14,
    "atr_sma_len": 20,
    "atr_factor": 0.8,          # operate only if ATR > factor * SMA(ATR)

    # Trade management
    "max_holding_bars": 48,     # ~12 h on M15
    "risk_pct": 0.01,           # 1 % of capital per trade
    "atr_stop_mult": 1.5,       # stop‑loss distance = mult * ATR
}

# ----------------------------------------------------------------------
# Signal generation
# ----------------------------------------------------------------------
def generate_signals(df: pd.DataFrame) -> pd.Series:
    """
    Returns a Series aligned with df.index:
        1   → long entry / hold
       -1   → short entry / hold
        0   → flat
    """
    # ----- Indicators -----
    ema_trend = ta.ema(df["close"], length=PARAMS["ema_trend_len"])

    rsi = ta.rsi(df["close"], length=PARAMS["rsi_len"])

    # Bollinger Bands
    bb = ta.bbands(df["close"], length=PARAMS["bb_len"], std=PARAMS["bb_std"])
    bb_lower = get_ta_column(bb, "BBL")
    bb_upper = get_ta_column(bb, "BBU")
    bb_mid = get_ta_column(bb, "BBM")

    # ATR and its SMA for volatility filter
    atr = ta.atr(df["high"], df["low"], df["close"], length=PARAMS["atr_len"])
    atr_sma = atr.rolling(PARAMS["atr_sma_len"]).mean()
    vol_ok = atr > (PARAMS["atr_factor"] * atr_sma)

    # ----- Entry conditions -----
    # Trend direction
    trend_long = df["close"] < ema_trend
    trend_short = df["close"] > ema_trend

    # RSI extremes
    rsi_long = rsi <= PARAMS["rsi_oversold"]
    rsi_short = rsi >= PARAMS["rsi_overbought"]

    # Bollinger bounce: price near lower band for long, near upper for short
    bb_touch_long = (df["close"] - bb_lower) <= (PARAMS["bb_touch_distance"] * (bb_mid - bb_lower))
    bb_touch_short = (bb_upper - df["close"]) <= (PARAMS["bb_touch_distance"] * (bb_upper - bb_mid))

    # Combine conditions with volatility filter
    long_cond = trend_long & rsi_long & bb_touch_long & vol_ok
    short_cond = trend_short & rsi_short & bb_touch_short & vol_ok

    long_cond = long_cond.fillna(False)
    short_cond = short_cond.fillna(False)

    # ----- Raw signals -----
    signal = pd.Series(0, index=df.index, dtype=int)
    signal[long_cond] = 1
    signal[short_cond] = -1

    # ----- Max‑holding‑bars exit -----
    if PARAMS["max_holding_bars"] > 0:
        exit_mask = make_shift_mask(signal != 0, PARAMS["max_holding_bars"], fill_value=False)
        signal[exit_mask] = 0

    # ----- Execution delay (enter on next bar) -----
    signal = signal.shift(1).fillna(0).astype(int)

    return signal


# ----------------------------------------------------------------------
# Position sizing
# ----------------------------------------------------------------------
def get_position_size(capital: float, price: float, atr: float) -> float:
    """
    Fixed‑fractional risk: risk_pct of capital per trade.
    Stop‑loss distance = atr_stop_mult * ATR.
    """
    risk_amount = capital * PARAMS["risk_pct"]
    sl_distance = PARAMS["atr_stop_mult"] * atr if atr > 0 else price * 0.015
    if sl_distance <= 0:
        sl_distance = price * 0.015
    return risk_amount / sl_distance