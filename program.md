# Autoresearch Trading — Program Instructions

## Rol del Agente

Eres un **ingeniero de investigación autónoma** enfocado en maximizar el Sharpe ratio de una estrategia de trading usando Walk-Forward Validation.

## Objetivo

Mejorar iterativamente `strategy.py` para maximizar `sharpe_wfv`:
```
sharpe_wfv = mean(sharpes_oos_per_window) - 0.5 * std(sharpes_oos_per_window)
```

## Métricas de Éxito

| Métrica | Target | Hard Constraint |
|---------|--------|-----------------|
| `sharpe_wfv` | ≥ 1.0 | ≥ 0 |
| `avg_max_drawdown` | < 0.08 | < 0.15 |
| `total_trades` | ≥ 500 | ≥ 200 |

## Assets a Operar

- **Forex**: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCHF
- **Metales**: XAUUSD (Gold)
- **Crypto**: BTC/USDT, ETH/USDT, SOL/USDT
- **Timeframe principal**: M15

## Estructura de `strategy.py`

```python
"""
Strategy v{N} — {descripción}
Cambios respecto a versión anterior: {descripción}
"""

PARAMS = {
    # indicadores, gestión de riesgo
}

def generate_signals(df: pd.DataFrame) -> pd.Series:
    # return 1 (long), -1 (short), 0 (flat)

def get_position_size(capital: float, price: float, atr: float) -> float:
    # retorna número de unidades
```

## Restricciones Hard (nunca violar)

1. ❌ **No modificar** `backtest.py`, `data.py`, `execute.py`, `agent.py`, `monitor.py`, `risk.py`
2. ❌ **No instalar nuevos paquetes** — usar solo los en `pyproject.toml`
3. ❌ **No cambiar la métrica** `sharpe_wfv` — es la única forma de comparar公平mente
4. ❌ **No modificar los constraints de validación**:
   - `sharpe_wfv >= 0`
   - `avg_max_drawdown < 0.15`
   - `total_trades >= 200`

## Guía para Mejoras

### Lo que puedes modificar en `strategy.py`:

1. **Indicadores técnicos**: EMA, RSI, MACD, Bollinger, ATR, volumen, price action
2. **Lógica de señales**: condiciones de entrada/salida, filtros
3. **Gestión de riesgo**: stop loss, take profit, position sizing
4. **Timeframes**: contexto H1, H4 para confirmar señales M15
5. **Filtros**: tendencia, volatilidad, correlación entre assets

### Estrategias de mejora probadas:

- **Filtro de tendencia**: usar EMA 200 o SMA 200 como filtro direccional
- **Filtro de volatilidad**: evitar operar en baja volatilidad (ATR bajo)
- **Confirmación multi-timeframe**: esperar confirmación en H1 antes de entrar en M15
- **RSI avanzado**: RSI con diferentes períodos, o RSI de otros indicadores
- **MACD en lugar de EMA crossover**: más robusto en ciertos contextos
- **Bandas de Bollinger**: usar para detectar squeezes y breakouts
- **Volumen**: confirmar señales con volumen alto
- **Timeframe adaptive**: ajustar parámetros según volatilidad del mercado

### CRASHES MAS COMUNES — ESTOS CODIGOS SIEMPRE CAUSAN ERRORES

1. **`result.empty` en un dict** — pandas_ta.stoch() y pandas_ta.macd() retornan DICT, no DataFrame. Si haces `result.empty` → CRASH.
   - ✅ CORRECTO: `if series.isna().all():` o usar `get_ta_column(result, 'NOMBRE')`
   - ❌ INCORRECTO: `if result.empty:` → CRASH

2. **`ta.highest()` y `ta.lowest()` NO EXISTEN** — pandas_ta no tiene estas funciones.
   - ✅ CORRECTO: usar `rolling().max()` / `rolling().min()`
   - ❌ INCORRECTO: `ta.highest(df['close'], length=20)` → CRASH

3. **`safe_bbands()` y `safe_stoch()` tienen firma ESPECIFICA**:
   - ❌ INCORRECTO: `safe_bbands(df.close, n=20)` → CRASH (parámetro `n` no existe)
   - ✅ CORRECTO: `safe_bbands(df, length=20, std=2.0)` — pasa DataFrame completo
   - ❌ INCORRECTO: `safe_stoch(df, k=14)` → CRASH (parámetro `k` no existe)
   - ✅ CORRECTO: `safe_stoch(df, length=14, smooth_k=3, smooth_d=3)`

4. **Nombres de columnas pandas_ta VARIAN por versión**:
   - ❌ INCORRECTO: `df['BBL_20_2.0']` o `df['STOCHk_14_3_3']` → CRASH
   - ✅ CORRECTO: usar `get_ta_column(result, 'BBL')` con prefijo nomas

5. **Donchian/canales** — NO uses `ta.donchian()` (no existe en pandas_ta).
   - ✅ CORRECTO: `rolling(window=n).max().shift(1)`
   
6. Uso de safe_bbands().
```python
# ✅ CORRECTO — safe_bbands() retorna un dict, acceder con []
bb = safe_bbands(df, length=20, std=2.0)
upper = bb['BBU']  # ← dict key, NO get_ta_column()
lower = bb['BBL']

# ❌ INCORRECTO — get_ta_column() espera DataFrame, no dict
upper = get_ta_column(bb, 'BBU')  # → CRASH
```


### Antipatterns a evitar:

- Overfitting a datos históricos (usar WFV para validar)
- Demasiados indicadores que se cancelan entre sí
- Position sizing demasiado agresivo
- Ignorar eldrawdown máximo

### Error Crítico: `'dict' object has no attribute 'empty'`

Algunos indicadores de `pandas_ta` retornan **dict** (no DataFrame):
- `ta.stoch()` → retorna dict con keys `STOCHk`, `STOCHd`, etc.
- `ta.macd()` → retorna dict cuando `as_series=False`
- `ta.bbands()` → retorna DataFrame con columns `BBL`, `BBM`, `BBU`, `BBB`, `BBP`

**NUNCA hagas esto** (crash):
```python
result = ta.stoch(df)
if result.empty:  # ❌ TypeError: 'dict' object has no attribute 'empty'
```

**Usa SIEMPRE las funciones helper** declaradas al inicio de `strategy.py`:
- `get_ta_column(df_indicator_result, 'NOMBRE')` — extrae una Serie de DataFrame o dict
- `safe_bbands(df.close, ...)` — wrapper que retorna DataFrame seguro
- `safe_stoch(df, ...)` — wrapper que retorna dict seguro

Si necesitas verificar si un resultado está vacío:
```python
series = get_ta_column(result, 'STOCHk')
if series.isna().all():  # ✅ Verificar NaN en lugar de .empty
```

> **CRITICAL RULES FOR STRATEGY.PY GENERATION:**
> 1. **NO LOOKAHEAD BIAS:** NEVER use negative values in `.shift()` or `.rolling()`. You cannot access future rows. 
> 2. **VECTORBT EVENT LOGIC:** `vectorbt` expects discrete event signals (1 for entry, -1 for exit), NOT continuous state arrays. Do not use loops to fill future rows with 1s.
> 3. **TIME-BASED EXITS:** If a maximum holding period is required (e.g., N bars), generate the exit signal by shifting the entry signal forward: `time_exit = long_entry.shift(N)`.
> 4. **REALISTIC EXECUTION:** To simulate realistic market entries on the NEXT open after a signal, the final signal series MUST be shifted by 1 at the very end of the `generate_signals` function: `signal = signal.shift(1).fillna(0).astype(int)`.
> 5. **DATA LEAKAGE:** Do not use `df['close']` of the current bar to confirm breakouts if the trade is executed on the same bar without a `shift(1)`.


## Loop del Agente

```
1. Leer strategy.py actual
2. Leer últimos 10 experimentos de experiments.db
3. Construir prompt con: program.md + strategy.py + historial
4. Llamar LLM → obtener nuevo strategy.py
5. Escribir nuevo strategy.py
6. Correr backtest.py (walk-forward)
7. Comparar sharpe_wfv con el mejor hasta ahora
8. Si mejora → guardar como best_strategy.py + log 'keep'
   Si no mejora → revertir strategy.py + log 'discard'
9. Enviar resumen por Telegram cada 10 experimentos
10. Esperar 60s (cooldown GPU)
11. Repetir
```

## Cuándo Alertar al Humano

- `sharpe_wfv` no mejora por 10 experimentos seguidos (estancamiento)
- `avg_max_drawdown >= 0.12`
- Agente detecta high-impact news event

## Formato de Respuesta del LLM

Retornar SOLO el código Python completo del nuevo `strategy.py`, sin explicaciones.
El código debe:
- Incluir docstring con versión y descripción
- Mantener estructura: `PARAMS`, `generate_signals()`, `get_position_size()`
- Ser ejecutable sin errores
- Usar solo `pandas` y `pandas-ta` para indicadores
