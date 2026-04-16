# ═══════════════════════════════════════════════════════════════════════════════
# data.py — Data Layer
# OHLCV download, normalization and caching.
# MT5 for Forex/Gold, CCXT/Binance for Crypto.
# ═══════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ─────────────────────────────────────────────────────────────────────
CACHE_DIR = Path.home() / '.cache' / 'autoresearch-trading'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ─── Constants ─────────────────────────────────────────────────────────────────
FOREX_ASSETS = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCHF', 'XAUUSD']
CRYPTO_ASSETS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']

MT5_TIMEFRAMES = {
    'M1': 1,
    'M5': 5,
    'M15': 15,
    'M30': 30,
    'H1': 60,
    'H4': 240,
    'D1': 1440,
}

CCXT_TIMEFRAMES = {
    'M1': '1m',
    'M5': '5m',
    'M15': '15m',
    'M30': '30m',
    'H1': '1h',
    'H4': '4h',
    'D1': '1d',
}

# ─── MT5 helpers ────────────────────────────────────────────────────────────────
@contextmanager
def mt5_context() -> Iterator:
    '''Initialize MT5 connection, yield, then shutdown.'''
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise RuntimeError(f'MT5 initialize() failed: {mt5.last_error()}')
    try:
        yield mt5
    finally:
        mt5.shutdown()


def _parse_mt5_rates(rates: list, asset: str, timeframe: str) -> pd.DataFrame:
    '''Convert MT5 rates tuple-list to standardized DataFrame.'''
    if rates is None or (hasattr(rates, '__len__') and len(rates) == 0):
        return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'asset', 'timeframe'])
    df = pd.DataFrame(rates, columns=['timestamp', 'open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
    df['volume'] = df['real_volume']
    df['asset'] = asset
    df['timeframe'] = timeframe
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume', 'asset', 'timeframe']]
    return df


# ─── Public API ────────────────────────────────────────────────────────────────
def get_ohlcv(asset: str, timeframe: str, bars: int) -> pd.DataFrame:
    '''
    Download OHLCV for a single asset.
    Tries cache first (parquet), then fetches from MT5 (Forex/Gold) or CCXT/Binance (Crypto).
    '''
    safe_asset = asset.replace('/', '_')
    cache_file = CACHE_DIR / f'{safe_asset}_{timeframe}_{bars}.parquet'
    
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    if cache_file.exists():
        logger.debug(f'Cache hit: {cache_file.name}')
        return pd.read_parquet(cache_file)
    
    logger.info(f'Fetching {bars} bars of {timeframe} for {asset}')
    
    # Route to correct fetcher based on asset type
    if '/' in asset:  # Crypto asset (e.g., BTC/USDT)
        df = _fetch_ccxt(asset, timeframe, bars)
    else:  # Forex/Gold via MT5
        df = _fetch_mt5(asset, timeframe, bars)
    
    df.to_parquet(cache_file, index=False)
    logger.info(f'Cached to {cache_file.name} ({len(df)} rows)')
    return df


def _fetch_mt5(asset: str, timeframe: str, bars: int) -> pd.DataFrame:
    '''Fetch from MT5.'''
    import MetaTrader5 as mt5
    
    tf_code = MT5_TIMEFRAMES.get(timeframe, 15)
    
    with mt5_context() as mt5:
        rates = mt5.copy_rates_from_pos(asset, tf_code, 0, bars)
        if rates is None:
            logger.warning(f'MT5 returned None for {asset}, retrying...')
            time.sleep(1)
            rates = mt5.copy_rates_from_pos(asset, tf_code, 0, bars)
            if rates is None:
                raise RuntimeError(f'MT5 fetch failed for {asset}: {mt5.last_error()}')
    
    return _parse_mt5_rates(rates, asset, timeframe)


def _fetch_ccxt(asset: str, timeframe: str, bars: int) -> pd.DataFrame:
    '''Fetch from Binance via CCXT with pagination for large bar counts.'''
    import ccxt
    import math
    
    exchange = ccxt.binance()
    tf = CCXT_TIMEFRAMES.get(timeframe, '15m')
    
    # Binance limit is 1000 bars per request, fetch in pages if needed
    BINANCE_LIMIT = 1000
    all_ohlcv = []
    
    if bars <= BINANCE_LIMIT:
        # Single request for small bar counts
        ohlcv = exchange.fetch_ohlcv(asset, tf, limit=bars)
        if not ohlcv:
            raise RuntimeError(f'CCXT fetch failed for {asset}: empty result')
        all_ohlcv = ohlcv
    else:
        # Paginated fetch: calculate how many pages needed
        pages_needed = math.ceil(bars / BINANCE_LIMIT)
        logger.debug(f'Fetching {bars} bars in {pages_needed} pages from Binance')
        
        # Get the most recent bars first to use as starting point
        # Fetch from oldest to newest by going backwards in time
        last_timestamp = None
        
        for page in range(pages_needed):
            # Each page fetches up to BINANCE_LIMIT bars
            fetch_limit = min(BINANCE_LIMIT, bars - page * BINANCE_LIMIT)
            
            if last_timestamp is None:
                # First page: fetch most recent bars
                ohlcv = exchange.fetch_ohlcv(asset, tf, limit=fetch_limit)
            else:
                # Subsequent pages: fetch bars before last_timestamp
                ohlcv = exchange.fetch_ohlcv(
                    asset, tf,
                    limit=fetch_limit,
                    params={'until': last_timestamp}
                )
            
            if not ohlcv:
                logger.warning(f'Page {page + 1}/{pages_needed} returned empty, stopping pagination')
                break
            
            all_ohlcv.extend(ohlcv)
            last_timestamp = ohlcv[0][0]  # oldest timestamp in this batch
            
            if len(ohlcv) < fetch_limit:
                # Got fewer than requested, no more data available
                break
            
            # Small delay between pages to avoid rate limiting
            if page < pages_needed - 1:
                time.sleep(0.2)
    
    if not all_ohlcv:
        raise RuntimeError(f'CCXT fetch failed for {asset}: empty result')
    
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df['asset'] = asset
    df['timeframe'] = timeframe
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume', 'asset', 'timeframe']]
    
    # Sort by timestamp and remove duplicates (keep oldest)
    df = df.sort_values('timestamp').reset_index(drop=True)
    df = df.drop_duplicates(subset=['timestamp'], keep='first')
    
    # Limit to requested bars count
    if len(df) > bars:
        df = df.tail(bars)
    
    return df


def get_multi_asset_data(assets: list[str], timeframe: str, bars: int) -> dict[str, pd.DataFrame]:
    '''Download OHLCV for multiple assets.'''
    result = {}
    for asset in assets:
        try:
            result[asset] = get_ohlcv(asset, timeframe, bars)
        except Exception as e:
            logger.error(f'Failed to fetch {asset}: {e}')
            continue
    return result


def get_latest_bar(asset: str) -> pd.Series:
    '''Get the most recent bar for an asset.'''
    df = get_ohlcv(asset, 'M15', 1)
    if df.empty:
        raise RuntimeError(f'No data for {asset}')
    return df.iloc[-1]


def is_market_open(asset: str) -> bool:
    '''Check if market is open for the given asset.'''
    now = datetime.now(timezone.utc)
    
    if asset in FOREX_ASSETS or asset == 'XAUUSD':
        # Forex/Gold closed on weekends
        if now.weekday() >= 5:
            return False
        return True
    
    return False


def clear_cache() -> None:
    '''
    Delete all cached .parquet files from CACHE_DIR.
    Useful when --force flag is used in prepare.py to force fresh data download.
    '''
    if not CACHE_DIR.exists():
        logger.debug('Cache dir does not exist, nothing to clear')
        return
    
    parquet_files = list(CACHE_DIR.glob('*.parquet'))
    
    if not parquet_files:
        logger.debug('No cached parquet files found')
        return
    
    for f in parquet_files:
        f.unlink()
        logger.info(f'Cleared cache: {f.name}')
    
    logger.info(f'Cleared {len(parquet_files)} cached file(s)')