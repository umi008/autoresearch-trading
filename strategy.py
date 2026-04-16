"""
Strategy v24 — Bollinger‑Band Reversal with RSI, ADX & ATR Filters

Changes:
- Switched from Donchian breakout to Bollinger‑Band bounce (mean‑reversion).
- Added Bollinger‑Band squeeze filter to stay out of low‑volatility periods.
- Retained RSI momentum, ADX trend strength and ATR volatility guard.
- Simplified signal holding: entry‑only with forced flat after max_holding_bars.
"""

import pandas as pd
import pandas_ta as ta
from utils import get_ta_column, make_shift_mask, safe_bbands

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PARAMS = {
    # Bollinger Bands
    "bb_length": 20,
    "bb_std": 2.0,
    "bb_width_sma": 30,          # SMA period for BB width
    "bb_squeeze_mult": 0.9,      # width < SMA * mult → squeeze (avoid)
    "bb_release_mult": 1.1,      # width > SMA * mult → release (allow)

    # RSI
    "rsi_period": 14,
    "rsi_oversold": 30,
    "rsi_overbought": 70,

    # ADX
    "adx_period": 14,
    "adx_min": 15,

    # ATR volatility guard & stop‑loss multiplier
    "atr_period": 14,
    "atr_sma_period": 14,
    "atr_vol_mult": 0.07,
    "atr_stop_mult": 2.0,

    # Signal handling
    "signal_hold_bars": 0,   # entry bar only
    "max_holding_bars": 15,  # force flat after N bars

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
    # Bollinger Bands (safe wrapper returns DataFrame)
    bb = safe_bbands(df, length