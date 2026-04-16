'''
Strategy v27 — Stochastic Reversal with Volatility Filter

Changes:
- Removed conflicting Trend Filter (EMA 50) which was preventing counter-trend entries.
- Added Volatility Filter (ATR > SMA ATR) to eliminate low-volatility whipsaws.
- Tightened ATR Stop Loss from 1.8 to 1.5 to reduce drawdown.
- Reduced max holding bars from 12 to 10 to capture momentum faster.
- Uses safe_stoch and make_shift_mask helpers for robustness.
'''

import pandas as pd
import pandas_ta as ta
from utils import get_ta_column, make_shift_mask, safe_stoch

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
PARAMS = {
    # Momentum Indicators
    'stoch_length': 14,
    'stoch_smooth_k': 3,
    'stoch_smooth_d': 3,

    # Volatility & Risk
    'atr_period': 14,
    'atr_stop_mult': 1.5,     # Tighter stop to reduce drawdown
    'atr_sma_period': 14,     # For volatility filter

    # Risk Management
    'max_holding_bars': 10,   # Reduce holding time
    'risk_pct': 0.01,         # 1% risk per trade
}

# ----------------------------------------------------------------------
# Signal generation
# ----------------------------------------------------------------------
def generate_signals(df: pd.DataFrame) -> pd.Series:
    '''
    Returns a Series aligned with df.index:
        1   → long entry/hold
       -1   → short entry/hold
        0   → flat
    '''
    # ----- Indicators ----------------------------------------------------
    # Stochastic Oscillator (Oversold/Overbought momentum)
    stoch_res = safe_stoch(
        df, 
        length=PARAMS['stoch_length'], 
        smooth_k=PARAMS['stoch_smooth_k'], 
        smooth_d=PARAMS['stoch_smooth_d']
    )
    stoch_k = stoch_res['STOCHk']

    # ATR Volatility (Used for stop loss and volatility filter)
    atr = ta.atr(df['high'], df['low'], df['close'], length=PARAMS['atr_period'])
    
    # Volatility Filter: Only trade if current ATR is above average ATR
    # This avoids low-volatility "sideways" markets where stochastic is noisy
    sma_atr = ta.sma(atr, length=PARAMS['atr_sma_period'])
    volatility_filter = atr > sma_atr

    # ----- Entry logic (Reversal) -----------------------------------------
    # Long Entry: Stoch K crosses UP from oversold zone (20) AND Volatility is high
    stoch_cross_up = (stoch_k > 20) & (stoch_k.shift(1) <= 20)
    long_entry = stoch_cross_up & volatility_filter

    # Short Entry: Stoch K crosses DOWN from overbought zone (80) AND Volatility is high
    stoch_cross_down = (stoch_k < 80) & (stoch_k.shift(1) >= 80)
    short_entry = stoch_cross_down & volatility_filter

    long_entry = long_entry.fillna(False)
    short_entry = short_entry.fillna(False)

    # ----- Build signal series ---------------------------------------------
    signal = pd.Series(0, index=df.index, dtype=int)
    signal[long_entry] = 1
    signal[short_entry] = -1

    # Apply max holding bar rule: exit after N bars
    hold = PARAMS['max_holding_bars']
    if hold > 0:
        # Shift the long entry signal forward to find the exit point
        time_exit_long = make_shift_mask(long_entry, -hold, fill_value=False)
        signal[time_exit_long] = -1

    # Realistic execution delay (enter on next bar)
    signal = signal.shift(1).fillna(0).astype(int)
    return signal


# ----------------------------------------------------------------------
# Position sizing
# ----------------------------------------------------------------------
def get_position_size(capital: float, price: float, atr: float) -> float:
    '''
    Fixed‑fractional risk: risk_pct of capital per trade.
    Stop‑loss distance = atr_stop_mult * ATR.
    '''
    risk_amount = capital * PARAMS['risk_pct']
    sl_distance = PARAMS['atr_stop_mult'] * atr if atr > 0 else price * 0.015
    if sl_distance <= 0:
        sl_distance = price * 0.015
    size = risk_amount / sl_distance
    return size