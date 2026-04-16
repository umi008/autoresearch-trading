# Autoresearch Trading - Common utilities/helpers.

from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ─── Path helpers ──────────────────────────────────────────────────────────────
def get_project_root() -> Path:
    '''Get project root directory.'''
    return Path(__file__).parent


def ensure_dir(path: Path | str) -> Path:
    '''Ensure directory exists.'''
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ─── Date/time helpers ─────────────────────────────────────────────────────────
def now_iso() -> str:
    '''Get current UTC datetime as ISO string.'''
    return datetime.now(timezone.utc).isoformat()


def parse_timeframe(tf: str) -> int:
    '''Parse timeframe string to minutes.'''
    mapping = {
        'M1': 1,
        'M5': 5,
        'M15': 15,
        'M30': 30,
        'H1': 60,
        'H4': 240,
        'D1': 1440,
    }
    return mapping.get(tf, 15)


# ─── Hashing ────────────────────────────────────────────────────────────────────
def short_hash(text: str) -> str:
    '''Return 8-char SHA256 hash.'''
    return hashlib.sha256(text.encode()).hexdigest()[:8]


# ─── Number formatting ─────────────────────────────────────────────────────────
def format_pct(value: float) -> str:
    '''Format as percentage string.'''
    return f'{value:.2%}'


def format_price(value: float, decimals: int = 5) -> str:
    '''Format price with appropriate decimals.'''
    if value >= 1000:
        decimals = 2
    elif value >= 1:
        decimals = 4
    return f'{value:.{decimals}f}'


# ─── DataFrame helpers ─────────────────────────────────────────────────────────
def dropna_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    '''Drop rows with NaN in OHLCV columns.'''
    return df.dropna(subset=['open', 'high', 'low', 'close'])


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    '''Resample OHLCV data to different timeframe.'''
    tf_map = {
        'M1': '1T',
        'M5': '5T',
        'M15': '15T',
        'M30': '30T',
        'H1': '1H',
        'H4': '4H',
        'D1': '1D',
    }
    
    freq = tf_map.get(timeframe, '15T')
    
    resampled = df.set_index('timestamp').resample(freq).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
    })
    
    resampled['asset'] = df['asset'].iloc[0]
    resampled['timeframe'] = timeframe
    
    return resampled.reset_index()


# ─── Logging helpers ────────────────────────────────────────────────────────────
def setup_logging(log_dir: Path | str = 'logs', rotation: str = '00:00') -> None:
    '''Configure loguru logging.'''
    from loguru import logger
    
    log_dir = Path(log_dir)
    ensure_dir(log_dir)
    
    # File output with short format (no year, no seconds/millis)
    logger.add(
        log_dir / f'autoresearch_{datetime.now(timezone.utc):%Y%m%d}.log',
        rotation=rotation,
        format='{time:MM-DD HH:mm} | {level} | {message}',
        level='INFO',
    )


# ─── Validation helpers ─────────────────────────────────────────────────────────
def validate_ohlcv(df: pd.DataFrame) -> bool:
    '''Validate OHLCV DataFrame has required columns and valid data.'''
    required = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'asset', 'timeframe']
    
    for col in required:
        if col not in df.columns:
            return False
    
    if df.empty:
        return False
    
    # Check high >= low
    if not (df['high'] >= df['low']).all():
        return False
    
    # Check high >= open, close
    if not ((df['high'] >= df['open']) & (df['high'] >= df['close'])).all():
        return False
    
    # Check low <= open, close
    if not ((df['low'] <= df['open']) & (df['low'] <= df['close'])).all():
        return False
    
    return True


# ─── JSON helpers ──────────────────────────────────────────────────────────────
def to_json_serializable(obj: Any) -> Any:
    '''Convert numpy/pandas types to JSON-serializable Python types.'''
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {k: to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json_serializable(i) for i in obj]
    return obj


# ─── Math helpers ──────────────────────────────────────────────────────────────
def nanmean(arr: list[float]) -> float:
    '''Mean ignoring NaN values.'''
    cleaned = [x for x in arr if x is not None and not np.isnan(x)]
    return float(np.mean(cleaned)) if cleaned else 0.0


def nanstd(arr: list[float]) -> float:
    '''Std ignoring NaN values.'''
    cleaned = [x for x in arr if x is not None and not np.isnan(x)]
    return float(np.std(cleaned)) if cleaned else 0.0


# ─── Pandas TA column access helpers ─────────────────────────────────────────
def get_ta_column(df: pd.DataFrame, prefix: str) -> pd.Series:
    '''
    Robust column access for pandas_ta output.

    Problem: pandas_ta column names vary by version/params (e.g., 'BBU_20_2.0'
    vs 'BBU_20_2' vs 'BBU'). This function finds the column by prefix match.

    Args:
        df: DataFrame from pandas_ta indicator function
        prefix: Column prefix to find (e.g., 'BBU', 'BBL', 'BBM')

    Returns:
        pd.Series for the matched column

    Raises:
        KeyError: If no column matches the prefix

    Example:
        >>> bbands = ta.bbands(close, length=20, std=2)
        >>> bbu = get_ta_column(bbands, 'BBU')  # Works regardless of exact name
    '''
    if df is None:
        raise KeyError(f'None passed to get_ta_column with prefix={prefix}')
    if isinstance(df, dict):
        raise KeyError(f'Dict passed to get_ta_column with prefix={prefix}. Use safe_stoch() or safe_bbands() helpers instead.')
    if df.empty:
        raise KeyError(f'Empty DataFrame passed to get_ta_column with prefix={prefix}')

    # Try exact match first
    if prefix in df.columns:
        return df[prefix]

    # Find columns matching the prefix
    matching = [col for col in df.columns if col.startswith(prefix)]

    if not matching:
        available = ', '.join(df.columns.tolist())
        raise KeyError(
            f'Column with prefix {prefix!r} not found. Available columns: {available}'
        )

    # If multiple matches, prefer the shorter one (less specific suffix)
    if len(matching) > 1:
        matching.sort(key=len)
        # Filter out common suffixes like _2.0 or _2
        clean_matches = [m for m in matching if not any(
            m.endswith(s) for s in ['_2.0', '_2', '_1.0', '_1']
        )]
        if clean_matches:
            return df[clean_matches[0]]

    return df[matching[0]]


def safe_bbands(df_or_close: pd.DataFrame | pd.Series, length: int = 20, std: float = 2.0) -> dict[str, pd.Series]:
    '''
    Safely compute and access Bollinger Bands columns.

    Returns dict with keys: 'BBU', 'BBM', 'BBL', 'BBB' (bandwidth), 'BBP' (percent).

    Args:
        df_or_close: DataFrame with 'close' column OR a pd.Series of close prices directly
        length: Bollinger Bands period
        std: Standard deviation multiplier

    Returns:
        dict mapping band names to Series
    '''
    import pandas_ta as ta

    if isinstance(df_or_close, pd.Series):
        close = df_or_close
    else:
        close = df_or_close['close']
    bbands = ta.bbands(close, length=length, std=std)

    result = {}
    for key in ['BBU', 'BBM', 'BBL', 'BBB', 'BBP']:
        try:
            result[key] = get_ta_column(bbands, key)
        except KeyError:
            pass  # Optional columns may not exist in all pandas_ta versions

    return result


def safe_stoch(df_or_high: pd.DataFrame | pd.Series, df_low: pd.Series | None = None, df_close: pd.Series | None = None, length: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> dict[str, pd.Series]:
    '''
    Safely compute and access Stochastic Oscillator columns.

    Returns dict with keys: 'STOCHk' (%K fast), 'STOCHd' (%D slow).

    Args:
        df_or_high: DataFrame with 'high', 'low', 'close' columns OR the high pd.Series directly
        df_low: Low pd.Series (required if df_or_high is a Series, ignored otherwise)
        df_close: Close pd.Series (required if df_or_high is a Series, ignored otherwise)
        length: Stochastic period (default 14)
        smooth_k: K smoothing period (default 3)
        smooth_d: D smoothing period (default 3)

    Returns:
        dict mapping keys to Series
    '''
    import pandas_ta as ta

    if isinstance(df_or_high, pd.DataFrame):
        high = df_or_high['high']
        low = df_or_high['low']
        close = df_or_high['close']
    else:
        # Individual Series passed
        high = df_or_high
        low = df_low
        close = df_close
    stoch = ta.stoch(high, low, close, length=length, smooth_k=smooth_k, smooth_d=smooth_d)

    result = {}
    for key in ['STOCHk', 'STOCHd']:
        try:
            result[key] = get_ta_column(stoch, key)
        except KeyError:
            pass

    return result


# ─── Signal generation helpers ────────────────────────────────────────────────
def make_shift_mask(series: pd.Series, shift_n: int, fill_value: bool = False) -> pd.Series:
    '''
    Create shifted mask without FutureWarning.

    Addresses pandas FutureWarning when using fillna(False) on boolean indexers.
    Uses explicit boolean conversion + reindex for clean operation.

    Args:
        series: Boolean Series to shift
        shift_n: Number of periods to shift
        fill_value: Value to use for filled positions

    Returns:
        pd.Series with shift applied, reindexed to original index
    '''
    shifted = series.shift(shift_n)
    if fill_value is False:
        # Convert to bool and use where for proper masking
        mask = shifted.astype('boolean')
        return mask.fillna(False)
    else:
        return shifted.fillna(fill_value)