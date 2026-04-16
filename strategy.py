"""
Strategy v15 — Donchian Breakout + EMA200 Trend + Bollinger Squeeze + ADX/ATR/RSI + Stochastic Filter
Changes from v14:
- Replaced MACD filter with Stochastic filter (more robust on M15).
- Added Bollinger squeeze detection using safe_bbands().
- Simplified signal hold logic and ensured no dict .empty usage.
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

    # Trend filter
    "ema_trend": 200,

    # ADX strength filter
    "adx_period": 14,
    "adx_min": 10,

    # ATR volatility filter (used for stop‑loss sizing & volatility check)
    "atr_period": 14,
    "atr_sma_period": 14,
    "atr_vol_mult": 0.4,          # require ATR > mult * SMA(ATR)

    # RSI filter
    "rsi_period": 14,
    "rsi_lower": 35,              # avoid extreme oversold/overbought noise
    "rsi_upper": 65,

    # Stochastic filter
    "stoch_length": 14,
    "stoch_smooth_k": 3,
    "stoch_smooth_d": 3,
    "stoch_oversold": 20,
    "stoch_overbought": 80,

    # Bollinger squeeze filter
    "bb_length": 20,
    "bb_std": 2.0,
    "bb_squeeze_lookback": 30,
    "bb_squeeze_mult": 0. nine,  # width < median * mult → inside squeeze (no trade)

    # Signal handling
    "signal_hold_bars": 2,        # keep entry signal for current + next bar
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
        1  → long entry/hold
       -1  → short entry/hold
        0  → flat
    """
    # ---------- Indicators ----------
    ema_trend = ta.ema(df["close"], length=PARAMS["ema_trend"])

    donchian_high = (
        df["high"]
        .rolling(window=PARAMS["donchian_period"], min_periods=1)
        .max()
        .shift(1)
    )
    donchian_low = (
        df["low"]
        .rolling(window=PARAMS["donchian_period"], min_periods=1)
        .min()
        .shift(1)
    )

    adx_res = ta.adx(df["high"], df["low"], df["close"], length=PARAMS["adx_period"])
    adx = get_ta_column(adx_res, "ADX")

    atr = ta.atr(df["high"], df["low"], df["close"], length=PARAMS["atr_period"])
    atr_sma = ta.sma(atr, length=PARAMS["atr_sma_period"])

    rsi = ta.rsi(df["close"], length=PARAMS["rsi_period"])

    # Stochastic (safe wrapper)
    stoch_res = safe_stoch(df, length=PARAMS["stoch_length"],
                           smooth_k=PARAMS["stoch_smooth_k"],
                           smooth_d=PARAMS["stoch_smooth_d"])
    stoch_k = get_ta_column(stoch_res, "STOCHk")
    stoch_d = get_ta_column(stoch_res, "STOCHd")

    # Bollinger Bands (safe wrapper)
    bb_res = safe_bbands(df, length=PARAMS["bb_length"], std=PARAMS["bb_std"])
    bb_upper = get_ta_column(bb_res, "BBU")
    bb_lower = get_ta_column(bb_res, "BBL")

    # ---------- Filters ----------
    up_trend = df["close"] > ema_trend
    down_trend = df["close"] < ema_trend

    adx_ok = adx >= PARAMS["adx_min"]
    atr_ok = (atr > PARAMS["atr_vol_mult"] * atr_sma).fillna(False)

    rsi_long_ok = rsi > PARAMS["rsi_lower"]
    rsi_short_ok = rsi < PARAMS["rsi_upper"]

    # Stochastic bullish/bearish
    stoch_long_ok = (stoch_k > stoch_d) & (stoch_k > PARAMS["stoch_oversold"])
    stoch_short_ok = (stoch_k < stoch_d) & (stoch_k < PARAMS["stoch_overbought"])

    # Bollinger squeeze detection
    width = bb_upper - bb_lower
    median_width = width.rolling(window=PARAMS["bb_squeeze_lookback"], min_periods=1).median()
    not_in_squeeze = width > median_width * PARAMS["bb_squeeze_mult"]

    # ---------- Raw entry signals ----------
    long_entry = (
        (df["close"] > donchian_high) &
        up_trend &
        adx_ok &
        atr_ok &
        rsi_long_ok &
        stoch_long_ok &
        not_in_squeeze
    )

    short_entry = (
        (df["close"] < donchian_low) &
        down_trend &
        adx_ok &
        atr_ok &
        rsi_short_ok &
        stoch_short_ok &
        not_in_squeeze
    )

    long_entry = long_entry.fillna(False)
    short_entry = short_entry.fillna(False)

    # ---------- Build signal series with hold bars ----------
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
    sl_distance = (
        PARAMS["atr_stop_mult"] * atr if atr > 0 else price * 0.02
    )
    if sl_distance <= 0:
        sl_distance = price * 0.02
    size = risk_amount / sl_distance
    return size