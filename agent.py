# Autoresearch Trading Agent - Main Loop.
# Fixed module - DO NOT modify.
#
# Loop:
# 1. Read current strategy.py
# 2. Read last N experiments from experiments.db
# 3. Build prompt with program.md + strategy.py + history
# 4. Call LLM -> get new strategy.py
# 5. Write new strategy.py
# 6. Run backtest.py (walk-forward)
# 7. Compare sharpe_wfv with best so far
# 8. If improved -> save as best_strategy.py + log success
#    If not -> revert strategy.py + log discard
# 9. Sleep (GPU cooldown)
# 10. Repeat
# Supports --max-experiments N and --duration-hours H for bounded runs.

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import backtest
import data
import monitor
from dotenv import load_dotenv
from loguru import logger
from utils import setup_logging

load_dotenv()

# ─── LLM Config (OpenRouter only) ─────────────────────────────────────────────
LLM_TIMEOUT = int(os.getenv('LLM_TIMEOUT', 120))  # seconds
LLM_MODEL = os.getenv('LLM_MODEL', 'openai/gpt-oss-120b:free')
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY', '')

if not OPENROUTER_API_KEY:
    raise ValueError('OPENROUTER_API_KEY is required')

# ─── Agent Config ────────────────────────────────────────────────────────────────
EXPERIMENT_COOLDOWN = int(os.getenv('EXPERIMENT_COOLDOWN', 60))  # seconds
N_LAST_EXPERIMENTS = 10
ASSETS = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'BTC/USDT', 'ETH/USDT', 'SOL/USDT']
DEFAULT_BARS = 10000

# ─── Validation constraints (must match backtest.py) ────────────────────────────
CONSTRAINT_MIN_SHARPE_WFV = 0.0
CONSTRAINT_MAX_DRAWDOWN = 0.15
CONSTRAINT_MIN_TRADES = 200


def _get_llm_client():
    '''Get OpenAI-compatible LLM client (OpenRouter only).'''
    from openai import OpenAI
    return OpenAI(
        base_url='https://openrouter.ai/api/v1',
        api_key=OPENROUTER_API_KEY,
    )


def _load_strategy_module(strategy_path: str = 'strategy.py'):
    '''Dynamically load strategy module.'''
    spec = importlib.util.spec_from_file_location('strategy', strategy_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compute_hash(strategy_code: str) -> str:
    '''Compute short hash of strategy code.'''
    return hashlib.sha256(strategy_code.encode()).hexdigest()[:8]


def _read_file(path: str) -> str:
    '''Read file contents.'''
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def _write_file(path: str, content: str) -> None:
    '''Write file contents.'''
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)


def _categorize_error(rejection_reason: str) -> str:
    '''Categorize error into a general type for crash tracking.'''
    reason_lower = rejection_reason.lower()
    if 'syntax_error' in reason_lower or 'syntax' in reason_lower:
        return 'syntax_error'
    if 'validation_failed' in reason_lower:
        if 'safe_bbands' in reason_lower or 'close' in reason_lower:
            return 'wrong_indicator_params'
        if 'safe_stoch' in reason_lower:
            return 'wrong_indicator_params'
        if '%k' in reason_lower or '%d' in reason_lower:
            return 'wrong_column_names'
        return 'validation_failed'
    if 'crash' in reason_lower or 'error' in reason_lower:
        return 'runtime_crash'
    if 'empty' in reason_lower:
        return 'empty_result'
    return 'unknown_error'


def _build_prompt(program_md: str, strategy_code: str, history: str, best_sharpe: float, avg_recent_sharpe: float, consecutive_no_improve: int = 0, crash_warning: str = '') -> str:
    '''Build prompt for LLM with explicit constraints and context.'''
    exploration_instruction = ''
    if consecutive_no_improve >= 10:
        exploration_instruction = '''
 EXPLORATION MODE: The current approach has stagnated. Try a RADICALLY different strategy:
 - If using trend-following, try mean-reversion (RSI extremes, Bollinger bounce)
 - If using EMA crossover, try breakout (Donchian channels, ATR expansion)
 - If using momentum, try carry/volatility regime switching
 - Change at least 2 core indicators, not just parameters
'''
    if crash_warning:
        exploration_instruction += f'\n{crash_warning}\n'

    return f'''You are an expert quantitative trading researcher. Your goal is to improve a trading strategy.

## Validation constraints (ALL must pass or strategy is DISCARDED)
- sharpe_wfv > {CONSTRAINT_MIN_SHARPE_WFV}   (mean OOS Sharpe - 0.5 * std, across 6 walk-forward windows)
- avg_max_drawdown < {CONSTRAINT_MAX_DRAWDOWN}  (15%)
- total_trades >= {CONSTRAINT_MIN_TRADES}       (across all assets and windows)

## Current best Sharpe WFV achieved: {best_sharpe:.4f}
## Average Sharpe WFV of last 10 experiments: {avg_recent_sharpe:.4f}

## Current strategy.py
```python
{strategy_code}
```

## Recent experiment history (newest first)
{history}

## Human instructions (program.md)
{program_md}

## Task
Study the failure patterns in the history and make targeted improvements to beat the current best Sharpe WFV of {best_sharpe:.4f}.

## CRITICAL ERRORS TO AVOID (strategy is DISCARED if triggered):

1. `result.empty` on a DICT — ta.stoch() and ta.macd() return dict, NOT DataFrame. Using `.empty` on dict → CRASH.
2. `ta.highest()` or `ta.lowest()` — these do NOT exist in pandas_ta. Use `rolling().max()` / `rolling().min()` instead.
3. Wrong parameter names: `safe_bbands(df.close, n=20)` is WRONG (param is `length=`, not `n=`). `safe_stoch(df, k=14)` is WRONG (param is `length=`, not `k=`).
4. Hardcoded column names like `df['BBL_20_2.0']` or `df['%K']` — CRASH because names vary by pandas_ta version. ALWAYS use `get_ta_column(result, 'BBL')`.

## IMPORTANT TIPS:
- The strategy runs on 7 assets: EURUSD, GBPUSD, USDJPY, XAUUSD, BTC/USDT, ETH/USDT, SOL/USDT (M15 bars)
- Signals must include 0 (flat) — a strategy always long or short inflates drawdown
- Use proper crossover logic (signal changes), not just EMA relationship
- If total_trades < 200 → loosen entry conditions or reduce lookback periods
- If drawdown >= 0.15 → add exit conditions, tighten stops, or add flat zones
- If sharpe_wfv < 0 → focus on reducing noise in signals (filter false entries)
- Available indicators: pandas_ta (ta.ema, ta.rsi, ta.atr, ta.macd, ta.bbands, ta.stoch, ta.adx, etc.)
- CRITICAL: When using pandas_ta indicators that return multiple columns (e.g., bbands, adx), use the helper functions from utils.py: get_ta_column() for safe column access and safe_bbands() for Bollinger Bands. pandas_ta column names vary by version (e.g., 'BBU_20_2.0' vs 'BBU_20_2'), so always use prefix matching via get_ta_column() instead of hardcoding column names.
- CRITICAL: For Stochastic (stoch), ALWAYS use safe_stoch() from utils.py which returns dict with 'STOCHk' and 'STOCHd' keys. NEVER use hardcoded column names like '%K' or '%D' — pandas_ta generates 'STOCHk_14_3_3' and 'STOCHd_14_3_3'.
- CRITICAL: When shifting boolean Series, use make_shift_mask() from utils.py instead of .shift().fillna(False) to avoid pandas FutureWarning.
- PROGRESS IS PROGRESS: Improving from sharpe_wfv=-4.0 to -2.0 is valid progress. When stuck, don't just tweak parameters — try fundamentally different approaches.

## Helper function signatures (IMPORTANT):
- safe_bbands(df, length=20, std=2.0) → pass the full DataFrame, NOT just the close Series. Also accepts close Series directly.
- safe_stoch(df, length=14, smooth_k=3, smooth_d=3) → pass the full DataFrame. Also accepts high, low, close as separate Series.
- get_ta_column(df, prefix) → use for safe column access from pandas_ta output
- make_shift_mask(series, shift_n, fill_value=False) → use instead of .shift().fillna(False)

## Strategy Archetypes (for inspiration when stuck):
- **Trend Following**: EMA crossover + ADX filter + ATR trailing stop
- **Mean Reversion**: RSI extremes + Bollinger Bands + volatility contraction
- **Breakout**: Donchian channels + volume surge + ATR expansion
- **Momentum**: Rate of change + volume confirmation + regime filter

{exploration_instruction}

Return ONLY the complete strategy.py code. No explanations, no markdown, no comments outside the code.
The code MUST define: PARAMS dict, generate_signals(df) -> pd.Series, get_position_size(capital, price, atr) -> float
'''


def _call_llm(prompt: str, temperature: float = 0.7) -> str:
    '''Call LLM and return response with timeout.'''
    client = _get_llm_client()
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {'role': 'system', 'content': 'You are an expert quantitative trading researcher. Output only valid Python code.'},
                {'role': 'user', 'content': prompt},
            ],
            temperature=temperature,
            max_tokens=8000,
            timeout=LLM_TIMEOUT,
        )
        msg = response.choices[0].message
        content = msg.content
        # Handle reasoning models (minimax-m1, deepseek-r1)
        if content is None and hasattr(msg, 'reasoning') and msg.reasoning:
            reasoning_text = msg.reasoning
            if isinstance(reasoning_text, str):
                content = reasoning_text
            elif hasattr(reasoning_text, 'reasoning_text'):
                content = str(reasoning_text.reasoning_text)
            elif isinstance(reasoning_text, list) and reasoning_text:
                for item in reasoning_text:
                    if hasattr(item, 'text'):
                        content = item.text
                        break
        if content is None:
            logger.error('LLM returned None content')
            return ''
        return content
    except Exception as e:
        logger.error(f'LLM call failed: {e}')
        raise


def _parse_llm_response(response: str) -> str:
    '''Extract Python code from LLM response, stripping markdown fences.'''
    if not response:
        return ''
    # Detect if response is only reasoning/comments (no actual code)
    has_code_indicators = any(indicator in response for indicator in [
        'def ', 'import ', 'pd.', 'pandas', 'generate_signals', 'get_position_size',
        'PARAMS', 'return ', '# '
    ])
    if not has_code_indicators:
        # Check if generate_signals appears anywhere in response (even in reasoning)
        if 'generate_signals' in response:
            # Extract the portion after generate_signals mention
            idx = response.find('generate_signals')
            potential_code = response[idx:]
            if len(potential_code) > 200:
                response = potential_code
        else:
            logger.warning('LLM response contains no code indicators')
            return ''
    # Remove markdown code blocks if present
    if '```python' in response:
        response = response.split('```python')[1]
    elif '```' in response:
        parts = response.split('```')
        response = parts[1] if len(parts) > 1 else parts[0]
    # Remove remaining fence markers
    if response.startswith('```'):
        response = response[3:]
    if response.endswith('```'):
        response = response[:-3]
    # Remove 'strategy.py' header or similar
    for prefix in ['strategy.py', 'python']:
        if response.lstrip().startswith(prefix):
            response = response.lstrip()[len(prefix):]
    return response.strip()


def _auto_fix_common_errors(code: str) -> str:
    '''Fix common LLM errors: get_ta_column(safe_bbands/stoch(...), key) -> dict[key].'''
    import re

    def _find_matching_paren(text: str, open_pos: int) -> int:
        '''Find position of matching closing paren for the '(' at open_pos.'''
        depth = 1
        i = open_pos + 1
        while i < len(text) and depth > 0:
            if text[i] == '(':
                depth += 1
            elif text[i] == ')':
                depth -= 1
            i += 1
        return i - 1 if depth == 0 else -1

    def _fix_get_ta_with_func(code: str, func_name: str) -> str:
        '''Fix get_ta_column(func_name(...), 'key') -> func_name(...)['key'].'''
        pattern = rf"get_ta_column\s*\(\s*{func_name}\s*\("
        idx = 0
        while idx < len(code):
            match = re.search(pattern, code[idx:])
            if not match:
                break
            start = idx + match.start()
            # Find the opening paren of get_ta_column
            gta_open = code.index('(', start)
            # Find its matching closing paren (end of entire get_ta_column(...) call)
            gta_close = _find_matching_paren(code, gta_open)
            if gta_close == -1:
                break
            # Extract the full content inside get_ta_column(...)
            inner = code[gta_open + 1:gta_close]
            # inner should be like: safe_bbands(df, length=20), 'BBU'
            # Find the closing paren of func_name inside inner
            func_open = inner.index('(')
            func_close = _find_matching_paren(inner, func_open)
            if func_close == -1:
                break
            func_args = inner[func_open + 1:func_close]
            # After func_close, look for comma + key
            after_func = inner[func_close + 1:].strip()
            if not after_func.startswith(','):
                idx = start + 1
                continue
            key_part = after_func[1:].strip()
            key_match = re.match(r"['\"]([^'\"]+)['\"]", key_part)
            if not key_match:
                idx = start + 1
                continue
            key = key_match.group(1)
            old_expr = code[start:gta_close + 1]
            replacement = f"{func_name}({func_args})['{key}']"
            code = code.replace(old_expr, replacement, 1)
            idx = start + len(replacement)
        return code
    
    def _auto_fix_two_step_bbands(code: str) -> str:
        """Fix: bb = safe_bbands(...) \n get_ta_column(bb, 'KEY') -> bb['KEY']"""
        import re
        # Encuentra variables asignadas desde safe_bbands o safe_stoch
        assign_pattern = r'(\w+)\s*=\s*(safe_bbands|safe_stoch)\s*\('
        var_names = set(re.findall(assign_pattern, code))
        safe_vars = {var for var, _ in var_names}
        
        for var in safe_vars:
            # get_ta_column(var, 'KEY') -> var['KEY']
            code = re.sub(
                rf"get_ta_column\s*\(\s*{var}\s*,\s*['\"](\w+)['\"]\s*\)",
                rf"{var}['\1']",
                code
            )
        return code

    # En _auto_fix_common_errors, añade al final:
    code = _fix_get_ta_with_func(code, 'safe_bbands')
    code = _fix_get_ta_with_func(code, 'safe_stoch')
    code = _auto_fix_two_step_bbands(code)
    return code


def run_experiment(
    experiment_id: str,
    strategy_code: str,
    data_cache: dict,
) -> dict:
    '''Run single experiment: backtest strategy code. Returns metrics dict.'''
    tmp_path = f'_tmp_strategy_{experiment_id}.py'
    _write_file(tmp_path, strategy_code)
    try:
        module = _load_strategy_module(tmp_path)
        metrics = backtest.run_walk_forward_backtest(module, data_cache)
        metrics['strategy_hash'] = _compute_hash(strategy_code)
        return metrics
    except SyntaxError as e:
        logger.error(f'Experiment {experiment_id} syntax error: {e}')
        return {'is_valid': False, 'rejection_reason': f'syntax_error: {e}', 'sharpe_wfv': -float('inf')}
    except Exception as e:
        logger.error(f'Experiment {experiment_id} crashed: {e}')
        return {'is_valid': False, 'rejection_reason': f'crash: {e}', 'sharpe_wfv': -float('inf')}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


class Agent:
    '''Main autoresearch agent loop.'''

    def __init__(
        self,
        strategy_path: str = 'strategy.py',
        program_path: str = 'program.md',
        db_path: str = 'experiments.db',
        best_path: str = 'best_strategy.py',
        max_experiments: Optional[int] = None,
        duration_hours: Optional[float] = None,
    ):
        self.strategy_path = strategy_path
        self.program_path = program_path
        self.db_path = db_path
        self.best_path = best_path
        self.max_experiments = max_experiments
        self.duration_hours = duration_hours

        # State — best_sharpe loaded from DB so restarts don't regress
        self.best_sharpe = self._load_best_sharpe_from_db()
        self.experiment_count = self._get_next_experiment_number()
        self.consecutive_no_improve = 0  # Track how many experiments failed to improve best_sharpe
        self.last_strategy = ''
        self.start_time = datetime.now(timezone.utc)
        # Crash tracking — consecutive crashes by error category
        self._crash_counts: dict[str, int] = {}  # error_category -> count
        self._last_error_category: str = ''       # Track last error for comparison
        logger.info(f'Agent initialized — best_sharpe from DB: {self.best_sharpe:.4f}, next experiment: {self.experiment_count}')

    def _load_best_sharpe_from_db(self) -> float:
        '''Load best sharpe_wfv from previous experiments so restarts don't lose progress.'''
        if not os.path.exists(self.db_path):
            return -float('inf')
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("SELECT MAX(sharpe_wfv) FROM experiments WHERE sharpe_wfv IS NOT NULL AND status != 'crash'")
            row = cur.fetchone()
            conn.close()
            if row and row[0] is not None:
                return float(row[0])
        except Exception as e:
            logger.warning(f'Could not load best_sharpe from DB: {e}')
        return -float('inf')

    def _get_next_experiment_number(self) -> int:
        '''Get next experiment number from database.'''
        if os.path.exists(self.db_path):
            try:
                conn = sqlite3.connect(self.db_path)
                cur = conn.cursor()
                cur.execute('SELECT MAX(CAST(SUBSTR(experiment_id, 5) AS INTEGER)) FROM experiments')
                row = cur.fetchone()
                conn.close()
                if row and row[0] is not None:
                    return row[0] + 1
            except Exception:
                pass
        return 0

    def _get_avg_recent_sharpe(self, limit: int = 10) -> float:
        '''Get average sharpe_wfv of last N non-crash experiments.'''
        if not os.path.exists(self.db_path):
            return -float('inf')
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT AVG(sharpe_wfv) FROM experiments "
                    "WHERE sharpe_wfv IS NOT NULL AND status != 'crash' "
                    "ORDER BY id DESC LIMIT ?",
                    (limit,)
                )
                result = cur.fetchone()[0]
                return float(result) if result is not None else -float('inf')
        except Exception as e:
            logger.warning(f'Could not get avg recent sharpe: {e}')
            return -float('inf')

    def _load_data(self) -> dict:
        '''Load data for all assets.'''
        logger.info('Loading market data...')
        return data.get_multi_asset_data(ASSETS, 'M15', DEFAULT_BARS)

    def _ensure_params_column(self) -> None:
        '''Add params_summary column to experiments table if it doesn't exist.'''
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute("PRAGMA table_info(experiments)")
                columns = [row[1] for row in cur.fetchall()]
                if 'params_summary' not in columns:
                    cur.execute("ALTER TABLE experiments ADD COLUMN params_summary TEXT DEFAULT ''")
                    logger.info('Added params_summary column to experiments table')
        except Exception as e:
            logger.warning(f'Could not ensure params column: {e}')

    def _extract_params_summary(self, strategy_code: str) -> str:
        '''Extract PARAMS dict from strategy code for logging.'''
        import re
        match = re.search(r'PARAMS\s*=\s*\{[^}]+\}', strategy_code)
        if match:
            return match.group(0)
        return ''

    def _validate_strategy_code(self, code: str) -> tuple[bool, str]:
        '''Quick validation of strategy code before running backtest.'''
        required_elements = ['generate_signals', 'get_position_size', 'PARAMS']
        for elem in required_elements:
            if elem not in code:
                return False, f"Missing required element: {elem}"

        # Check for incorrect helper usage patterns that cause crashes
        import re
        # Pattern 1: safe_bbands called with just 'close' variable (Series) instead of DataFrame
        if re.search(r'safe_bbands\s*\(\s*close\s*[,)]', code):
            return False, "safe_bbands(close) is wrong - pass the full DataFrame, not just the close Series"
        # Pattern 2: safe_stoch called with wrong argument order
        if re.search(r'safe_stoch\s*\(\s*close\s*,', code):
            return False, "safe_stoch(close, ...) is wrong - pass the full DataFrame or (high, low, close) as separate args"
        # Pattern 3: Using %K or %D directly (pandas_ta uses STOCHk, STOCHd)
        if re.search(r"['\"]%[KD]['\"]", code):
            return False, "Column name '%K' or '%D' is wrong - pandas_ta uses 'STOCHk' and 'STOCHd'"
        # Detecta el patrón de 2 pasos antes de que llegue al backtest
        import re
        bb_vars = set(re.findall(r'(\w+)\s*=\s*safe_bbands\s*\(', code))
        bb_vars |= set(re.findall(r'(\w+)\s*=\s*safe_stoch\s*\(', code))
        for var in bb_vars:
            if re.search(rf'get_ta_column\s*\(\s*{var}\s*,', code):
                return False, f"get_ta_column({var}, ...) is wrong — {var} is a dict from safe_bbands/safe_stoch, use {var}['KEY'] instead"

        # Syntax check
        try:
            compile(code, '<strategy>', 'exec')
        except SyntaxError as e:
            return False, f"Syntax error: {e}"

        return True, "OK"

    def _get_history(self) -> str:
        '''Get recent experiment history with richer context.'''
        df = monitor.get_last_experiments(self.db_path, N_LAST_EXPERIMENTS)
        if df.empty:
            return 'No experiments yet.'

        lines = []
        for _, row in df.iterrows():
            status = 'PASS' if row['is_valid'] else 'FAIL'
            exp_id = row['experiment_id']
            sharpe = row.get('sharpe_wfv') or 0.0
            dd = row.get('avg_max_drawdown') or 0.0
            trades = row.get('total_trades') or 0
            reason = row.get('rejection_reason') or ''
            params = row.get('params_summary', '') or ''
            params_str = f' | {params}' if params else ''
            reason_str = f' | reason: {reason}' if reason else ''
            lines.append(
                f'- {exp_id}: sharpe_wfv={sharpe:.3f} dd={dd:.3f} trades={trades} [{status}]{params_str}{reason_str}'
            )

        return '\n'.join(lines)

    def _save_best(self, strategy_code: str) -> None:
        '''Save current strategy.py as best.'''
        shutil.copy(self.strategy_path, self.best_path)
        logger.info(f'New best strategy saved → {self.best_path} (Sharpe={self.best_sharpe:.4f})')

    def _revert(self) -> None:
        '''Revert to last working strategy.'''
        if self.last_strategy:
            _write_file(self.strategy_path, self.last_strategy)
            logger.info('Strategy reverted to previous version')

    def _should_stop(self) -> bool:
        '''Check if agent should stop.'''
        if self.max_experiments and self.experiment_count >= self.max_experiments:
            logger.info(f'Reached max experiments ({self.max_experiments}), stopping.')
            return True
        if self.duration_hours:
            elapsed = (datetime.now(timezone.utc) - self.start_time).total_seconds() / 3600
            if elapsed >= self.duration_hours:
                logger.info(f'Reached duration limit ({self.duration_hours}h), stopping.')
                return True
        return False

    def _run(self) -> None:
        '''Execute single iteration of the loop.'''
        experiment_id = f'exp_{self.experiment_count:04d}'
        logger.info(f'=== Starting {experiment_id} (best so far: {self.best_sharpe:.4f}) ===')

        # 0. Ensure params column exists
        self._ensure_params_column()

        # 1. Read strategy
        strategy_code = _read_file(self.strategy_path)
        self.last_strategy = strategy_code

        # 2. Get history
        history = self._get_history()

        # 3. Build crash warning if same error is repeating
        crash_warning = ''
        if self._last_error_category and self._crash_counts.get(self._last_error_category, 0) > 3:
            crash_warning = (
                f'⚠️ CRASH CHAIN DETECTED: Last 4+ experiments failed with the same error type '
                f'({self._last_error_category}). YOU MUST CHANGE INDICATORS/STRATEGY TYPE. '
                f'Do NOT keep tweaking the same failing approach.'
            )
            logger.warning(f'Crash chain warning: {self._last_error_category} x{self._crash_counts[self._last_error_category]}')

        # 3b. Detect zero-trade streak
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT total_trades FROM experiments "
                    "ORDER BY id DESC LIMIT ?",
                    (N_LAST_EXPERIMENTS,)
                )
                recent_trades = [row[0] or 0 for row in cur.fetchall()]
                recent_zero_trades = sum(1 for t in recent_trades if t == 0)
            if recent_zero_trades >= 3:
                crash_warning += (
                    "\n⚠️ ZERO TRADES: Los últimos 3+ experimentos generaron 0 trades. "
                    "Los filtros son DEMASIADO RESTRICTIVOS. SIMPLIFICA: quita ADX, quita squeeze filter, "
                    "usa solo RSI o EMA básico. El objetivo es generar señales, no protegerse de todas.\n"
                )
                logger.warning(f'Zero-trade streak detected: {recent_zero_trades} of last {N_LAST_EXPERIMENTS} experiments had 0 trades')
        except Exception as e:
            logger.warning(f'Could not check zero-trade streak: {e}')

        # 4. Build prompt with avg_recent_sharpe context + exploration mode if stuck
        avg_recent = self._get_avg_recent_sharpe(limit=10)

        # Special case: exp 0000 is baseline - run backtest without LLM modification
        if self.experiment_count == 0:
            logger.info('=== EXP 0000: Running baseline (no LLM modification) ===')
            new_strategy = strategy_code
            is_valid_code = True
            validation_msg = ''
        else:
            program_md = _read_file(self.program_path)
            prompt = _build_prompt(program_md, strategy_code, history, self.best_sharpe, avg_recent, self.consecutive_no_improve, crash_warning)

            # 4. Call LLM with temperature based on stagnation
            logger.info('Calling LLM...')
            if self.consecutive_no_improve < 5:
                temperature = 0.7   # Exploitation
            elif self.consecutive_no_improve < 15:
                temperature = 0.9   # Moderate exploration
            else:
                temperature = 1.1   # Radical exploration
            response = _call_llm(prompt, temperature=temperature)
            new_strategy = _parse_llm_response(response)

            if not new_strategy or len(new_strategy) < 1500:
                logger.warning('LLM returned invalid response, skipping')
                return

            # Validate required functions are present
            if 'def generate_signals' not in new_strategy or 'def get_position_size' not in new_strategy:
                logger.warning('LLM response missing required functions')
                return

            # 5. Auto-fix common LLM errors (e.g., get_ta_column(safe_bbands(...)) -> safe_bbands(...)['BBU'])
            new_strategy = _auto_fix_common_errors(new_strategy)

            # 5b. Write new strategy
            _write_file(self.strategy_path, new_strategy)

            # 5c. Pre-backtest validation
            is_valid_code, validation_msg = self._validate_strategy_code(new_strategy)

        if not is_valid_code:
            logger.warning(f'Strategy validation failed: {validation_msg}')
            rejection_reason = f'validation_failed: {validation_msg}'
            metrics = {
                'is_valid': False,
                'rejection_reason': rejection_reason,
                'sharpe_wfv': -float('inf'),
                'avg_max_drawdown': 0.0,
                'total_trades': 0,
                'experiment_id': experiment_id,
                'timestamp': datetime.now(timezone.utc).isoformat(),
            }
            status = 'crash'
            sharpe_wfv = -float('inf')
            self.consecutive_no_improve += 1
            # Update crash tracking by error category
            error_category = _categorize_error(rejection_reason)
            if error_category == self._last_error_category:
                self._crash_counts[error_category] = self._crash_counts.get(error_category, 1) + 1
            else:
                self._crash_counts = {error_category: 1}
                self._last_error_category = error_category
            logger.info(f'Validation crash tracked: {error_category} x{self._crash_counts[error_category]}')
        else:
            # 6. Run backtest
            logger.info('Running backtest...')
            metrics = run_experiment(experiment_id, new_strategy, self.data_cache)
            metrics['experiment_id'] = experiment_id
            metrics['timestamp'] = datetime.now(timezone.utc).isoformat()

            is_valid = metrics.get('is_valid', False)
            sharpe_wfv = metrics.get('sharpe_wfv', 0.0) or 0.0

            logger.info(
                f'{experiment_id} → sharpe_wfv={sharpe_wfv:.4f} '
                f'dd={metrics.get("avg_max_drawdown", 0):.3f} '
                f'trades={metrics.get("total_trades", 0)} '
                f'valid={is_valid}'
            )

            # 7. Compare and decide
            # Detect crash: sharpe=0.0 with no trades and no dd indicates crash
            rejection_reason = metrics.get('rejection_reason') or ''
            is_crash = (
                sharpe_wfv == -float('inf')
                or rejection_reason.startswith('crash:')
                or rejection_reason.startswith('validation_failed:')
            )
            is_improvement = sharpe_wfv > self.best_sharpe
            rejection_reason = metrics.get('rejection_reason') or ''

            if is_crash:
                sharpe_wfv = -float('inf')
                status = 'crash'
                self._revert()
                self.consecutive_no_improve += 1
                # Update crash tracking by error category
                error_category = _categorize_error(rejection_reason)
                if error_category == self._last_error_category:
                    self._crash_counts[error_category] = self._crash_counts.get(error_category, 1) + 1
                else:
                    self._crash_counts = {error_category: 1}
                    self._last_error_category = error_category
                logger.info(f'Crash tracked: {error_category} x{self._crash_counts[error_category]}')
            elif is_improvement:
                self.best_sharpe = sharpe_wfv
                self._save_best(new_strategy)
                status = 'keep'
                self.consecutive_no_improve = 0  # Reset on improvement
                # Reset crash tracking since we improved
                self._crash_counts = {}
                self._last_error_category = ''
                # Reset monitor's consecutive_losses since we improved
                mon = monitor.get_monitor()
                mon.update_metrics(consecutive_losses=0)
            else:
                self._revert()
                status = 'discard'
                self.consecutive_no_improve += 1

        # 8. Log to database with params_summary
        params_summary = self._extract_params_summary(new_strategy)
        monitor.log_experiment(
            db_path=self.db_path,
            experiment_id=experiment_id,
            metrics=metrics,
            strategy_hash=_compute_hash(new_strategy),
            description=f'sharpe_wfv={sharpe_wfv:.4f}',
            status=status,
        )
        # Update params_summary via direct SQL (monitor.py doesn't support it)
        if params_summary:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cur = conn.cursor()
                    cur.execute(
                        "UPDATE experiments SET params_summary = ? WHERE experiment_id = ?",
                        (params_summary, experiment_id)
                    )
                    conn.commit()
            except Exception as e:
                logger.warning(f'Could not update params_summary: {e}')

        # 9. Update monitor
        mon = monitor.get_monitor()
        mon.record_experiment(sharpe_wfv, is_valid_code and metrics.get('is_valid', False))
        mon.report_every_n_experiments(n=10)

        self.experiment_count += 1

    def start(self) -> None:
        '''Start the main loop.'''
        logger.info('=== Autoresearch Agent Starting ===')
        monitor.init_db(self.db_path)
        logger.info('Loading data for first iteration...')
        self.data_cache = self._load_data()

        while True:
            try:
                if self._should_stop():
                    break
                self._run()
                logger.info(f'Sleeping {EXPERIMENT_COOLDOWN}s...')
                time.sleep(EXPERIMENT_COOLDOWN)
            except KeyboardInterrupt:
                logger.info('Keyboard interrupt received, stopping...')
                break
            except Exception as e:
                logger.error(f'Unexpected error in main loop: {e}')
                logger.info('Waiting 30s before retry...')
                time.sleep(30)


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description='Autoresearch Trading Agent')
    parser.add_argument('--strategy', default='strategy.py')
    parser.add_argument('--program', default='program.md')
    parser.add_argument('--db', default='experiments.db')
    parser.add_argument('--best', default='best_strategy.py')
    parser.add_argument('--max-experiments', type=int, default=None)
    parser.add_argument('--duration-hours', type=float, default=None)

    args = parser.parse_args()
    agent = Agent(
        strategy_path=args.strategy,
        program_path=args.program,
        db_path=args.db,
        best_path=args.best,
        max_experiments=args.max_experiments,
        duration_hours=args.duration_hours,
    )
    agent.start()


if __name__ == '__main__':
    main()