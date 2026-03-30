"""
speculate.py — Investment Signal Scoring Engine
================================================
THIS IS THE ONLY FILE THE AGENT MODIFIES.

Everything in this file is fair game:
  - Signal weights (SIG dict)
  - Decision thresholds (ENTRY_THRESHOLD, EXIT_THRESHOLD)
  - Signal logic — add / remove / change any scoring block
  - Technical indicator parameters (RSI_PERIOD, MACD params, BB params, etc.)
  - Moving average windows (SMA_FAST, SMA_SLOW)
  - Volume parameters
  - 52-week range thresholds
  - Forward evaluation window (FORWARD_DAYS)
  - The simulate_trading() function — buy/sell rules, position sizing strategy
  - Candlestick pattern detection logic
  - Any new signal derived from the data passed to compute_signals()

The evaluation harness (speculate_eval.py) is LOCKED — do not modify it.
The data available to compute_signals() is defined there and cannot be changed.

Available data inputs to compute_signals():
  hist     — pd.DataFrame: Open, High, Low, Close, Volume (daily OHLCV, 2 years)
  spy_hist — pd.DataFrame: same format for SPY (broad market proxy)
  info     — dict: yfinance fundamentals snapshot for the ticker:
               trailingPE, priceToBook, priceToSalesTrailing12Months,
               returnOnEquity, ebitda, grossProfits, revenueGrowth,
               debtToEquity, dividendYield, payoutRatio, dividendRate,
               fiveYearAvgDividendYield, and many more yfinance .info fields.
               Note: fundamentals update quarterly, not daily.

Goal: maximize val_bpb — the average final account value across all test
tickers when starting with $1,000 and following the entry/exit signals.
Higher val_bpb = better. A buy-and-hold baseline is printed for reference.
"""

import numpy as np
import pandas as pd


# ── FORWARD WINDOW (fair game) ────────────────────────────────────────────────
# Used by speculate_eval.py to compute the signal_score secondary metric.
# Number of trading days to look ahead when evaluating signal quality.
FORWARD_DAYS = 10


# ── DECISION THRESHOLDS (fair game) ──────────────────────────────────────────
ENTRY_THRESHOLD = 4.5   # net score >= this → Entry
EXIT_THRESHOLD  = 4.5   # net score <= -this → Exit


# ── TECHNICAL INDICATOR PARAMETERS (fair game) ───────────────────────────────
RSI_PERIOD      = 14
MACD_FAST       = 12
MACD_SLOW       = 26
MACD_SIGNAL     = 9
BB_WINDOW       = 20
BB_STD          = 2.0
SMA_FAST        = 20    # "fast" moving average window (days)
SMA_SLOW        = 50    # "slow" moving average window (days)
VOLUME_WINDOW   = 20    # lookback for average volume
VOLUME_SURGE    = 1.5   # multiplier above average = "high volume day"
RANGE_52W_LOW   = 0.15  # bottom X% of rolling 52-week range = near low
RANGE_52W_HIGH  = 0.85  # top X% of rolling 52-week range = near high


# ── SIGNAL WEIGHTS (fair game) ────────────────────────────────────────────────
# Positive = bullish contribution (adds to score → pushes toward Entry)
# Negative = bearish contribution (subtracts → pushes toward Exit)
# Add new keys here and reference them in the scoring blocks below.
SIG = {
    # RSI — momentum
    "rsi_oversold":          +3.0,   # RSI < 30 — heavily sold
    "rsi_near_os":           +1.5,   # RSI 30–40 — approaching oversold
    "rsi_overbought":        -3.0,   # RSI > 70 — heavily bought
    "rsi_near_ob":           -1.5,   # RSI 60–70 — elevated

    # MACD crossovers — momentum direction change (high weight, rare)
    "macd_bull_cross":       +3.0,   # MACD crossed above signal line
    "macd_bear_cross":       -3.0,   # MACD crossed below signal line

    # MACD histogram flip — early momentum shift signal
    "macd_hist_flip_pos":    +1.5,   # histogram: negative → positive
    "macd_hist_flip_neg":    -1.5,   # histogram: positive → negative

    # MACD position (persistent, lower weight)
    "macd_above":            +0.5,   # MACD currently above signal line
    "macd_below":            -0.5,

    # SMA crossovers — trend direction change
    "price_cross_sma_fast_up": +2.0, # price crossed above fast SMA
    "price_cross_sma_fast_dn": -2.0,

    # SMA trend alignment — confirms direction
    "uptrend_aligned":       +0.5,   # price > SMA_FAST > SMA_SLOW
    "downtrend_aligned":     -0.5,

    # Bollinger Bands — mean-reversion
    "below_lower_bb":        +2.5,   # price at/below lower band
    "above_upper_bb":        -2.5,   # price at/above upper band

    # 52-week range — value context
    "near_52w_low":          +1.5,   # bottom RANGE_52W_LOW of year range
    "near_52w_high":         -1.0,   # top RANGE_52W_HIGH of year range

    # Candlestick patterns
    "hammer":                +1.5,   # bullish reversal candle
    "bullish_engulfing":     +2.0,   # buyers overwhelmed sellers
    "shooting_star":         -1.5,   # bearish reversal candle
    "bearish_engulfing":     -2.0,   # sellers overwhelmed buyers
    "bearish_doji_top":      -1.0,   # indecision after rally

    # Volume confirmation
    "vol_surge_bull":        +1.0,   # >VOLUME_SURGE × avg on green day
    "vol_surge_bear":        -1.0,   # >VOLUME_SURGE × avg on red day

    # Broad market context — SPY vs its 50-day SMA
    "market_bullish":        +0.5,
    "market_bearish":        -0.5,
}


# ── TECHNICAL INDICATOR HELPERS ───────────────────────────────────────────────
# You may change these implementations or add new indicator functions.

def _ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average — causal by nature."""
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder-smoothed RSI. Values 0–100; no lookahead."""
    delta    = close.diff()
    gains    = delta.clip(lower=0)
    losses   = (-delta).clip(lower=0)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).round(1)


def _macd(close: pd.Series, fast: int, slow: int, sig: int):
    """MACD line, signal line, histogram. All causal (EWM)."""
    line   = _ema(close, fast) - _ema(close, slow)
    signal = _ema(line, sig)
    hist   = line - signal
    return line, signal, hist


def _bollinger(close: pd.Series, window: int, n_std: float):
    """Bollinger Bands: (upper, lower). Causal rolling stats."""
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    return sma + n_std * std, sma - n_std * std


def _s(series: pd.Series, i: int):
    """Safe series accessor — returns float or None for NaN/out-of-range."""
    if i < 0 or i >= len(series):
        return None
    v = series.iloc[i]
    return float(v) if pd.notna(v) else None


# ── CORE SIGNAL COMPUTATION ───────────────────────────────────────────────────

def compute_signals(
    hist: pd.DataFrame,
    spy_hist: pd.DataFrame,
    info: dict | None = None,
) -> list[dict]:
    """
    Compute per-day signals with NO LOOKAHEAD BIAS.

    On each day D, only data from rows 0..D is used. All indicators
    (EMA, RSI, MACD, Bollinger, rolling stats) are inherently causal —
    they only use past and present data by construction.

    Parameters
    ----------
    hist     : DataFrame (Open, High, Low, Close, Volume), 2 years of daily data.
    spy_hist : Same format for SPY.
    info     : yfinance .info dict for this ticker (fundamental snapshot).
               Fundamentals are constant for all days (last reported quarter).

    Returns
    -------
    List of dicts, one per day in the last 252 rows of hist:
      date, close, score, decision, bull_reasons, bear_reasons
    """
    info = info or {}

    close  = hist["Close"]
    open_  = hist["Open"]
    high   = hist["High"]
    low    = hist["Low"]
    volume = hist["Volume"]

    # Pre-compute all indicators (vectorised; causal by construction)
    sma_fast_s = close.rolling(SMA_FAST).mean()
    sma_slow_s = close.rolling(SMA_SLOW).mean()
    rsi_s      = _rsi(close, RSI_PERIOD)
    macd_l, macd_sig_s, macd_h = _macd(close, MACD_FAST, MACD_SLOW, MACD_SIGNAL)
    bb_up, bb_lo = _bollinger(close, BB_WINDOW, BB_STD)
    vol_ma     = volume.rolling(VOLUME_WINDOW).mean()
    hi_252     = high.rolling(252, min_periods=20).max()
    lo_252     = low.rolling(252, min_periods=20).min()

    # SPY market context — align to ticker dates via forward-fill
    spy_close = spy_hist["Close"].reindex(hist.index, method="ffill") if spy_hist is not None else None
    spy_sma50 = spy_close.rolling(50).mean() if spy_close is not None else None

    # Analysis window = last 252 trading days
    n_total  = len(hist)
    n_window = min(252, n_total)
    start    = n_total - n_window

    results = []

    for i in range(start, n_total):
        dt = hist.index[i]
        c  = float(close.iloc[i])
        o  = float(open_.iloc[i])
        h  = float(high.iloc[i])
        l  = float(low.iloc[i])
        v  = float(volume.iloc[i])

        # Current indicators
        sf   = _s(sma_fast_s, i)
        ss   = _s(sma_slow_s, i)
        rsi  = _s(rsi_s,      i)
        ml   = _s(macd_l,     i)
        ms   = _s(macd_sig_s, i)
        mh   = _s(macd_h,     i)
        bbu  = _s(bb_up,      i)
        bbl  = _s(bb_lo,      i)
        r52h = _s(hi_252,     i)
        r52l = _s(lo_252,     i)
        va   = _s(vol_ma,     i)

        # Previous-day values (for crossover detection)
        pc   = float(close.iloc[i-1]) if i > 0 else c
        po   = float(open_.iloc[i-1]) if i > 0 else o
        psf  = _s(sma_fast_s, i-1)   if i > 0 else sf
        pml  = _s(macd_l,     i-1)   if i > 0 else ml
        pms  = _s(macd_sig_s, i-1)   if i > 0 else ms
        pmh  = _s(macd_h,     i-1)   if i > 0 else mh

        vol_ratio = v / va if (va and va > 0) else 1.0

        # SPY trend
        spy_bull = None
        if spy_close is not None and spy_sma50 is not None:
            sc  = _s(spy_close, i)
            ss2 = _s(spy_sma50, i)
            if sc and ss2:
                spy_bull = sc > ss2

        # ── Candlestick patterns ──────────────────────────────────────────
        body         = abs(c - o)
        total_range  = h - l if h != l else 0.001
        upper_shadow = h - max(c, o)
        lower_shadow = min(c, o) - l
        is_green = c >= o
        is_red   = not is_green
        is_doji  = body < 0.001 * c or (total_range > 0 and body / total_range < 0.08)

        hammer      = is_green and body > 0 and lower_shadow >= 2.0 * body and upper_shadow <= 0.4 * body
        shoot_star  = is_red   and body > 0 and upper_shadow >= 2.0 * body and lower_shadow <= 0.4 * body

        prev_bt = max(po, pc);  prev_bb = min(po, pc)
        curr_bt = max(o, c);    curr_bb = min(o, c)
        bull_eng = pc < po and c > o and curr_bt > prev_bt and curr_bb < prev_bb and body > 0
        bear_eng = pc > po and c < o and curr_bt > prev_bt and curr_bb < prev_bb and body > 0

        # ── Score accumulation ────────────────────────────────────────────
        score = 0.0
        fired = []   # list of SIG keys that triggered

        def fire(key: str) -> None:
            nonlocal score
            score += SIG[key]
            fired.append(key)

        # RSI
        if rsi is not None:
            if   rsi < 30: fire("rsi_oversold")
            elif rsi < 40: fire("rsi_near_os")
            elif rsi > 70: fire("rsi_overbought")
            elif rsi > 60: fire("rsi_near_ob")

        # MACD crossovers
        if all(v is not None for v in [ml, ms, pml, pms]):
            if   pml <= pms and ml > ms: fire("macd_bull_cross")
            elif pml >= pms and ml < ms: fire("macd_bear_cross")
            elif ml > ms:                fire("macd_above")
            else:                        fire("macd_below")

        # MACD histogram flip
        if mh is not None and pmh is not None:
            if   pmh < 0 and mh >= 0: fire("macd_hist_flip_pos")
            elif pmh > 0 and mh <= 0: fire("macd_hist_flip_neg")

        # SMA crossovers
        if sf is not None and psf is not None:
            if   pc <= psf and c > sf: fire("price_cross_sma_fast_up")
            elif pc >= psf and c < sf: fire("price_cross_sma_fast_dn")

        # SMA trend alignment
        if sf is not None and ss is not None:
            if   c > sf and sf > ss: fire("uptrend_aligned")
            elif c < sf and sf < ss: fire("downtrend_aligned")

        # Bollinger Bands
        if bbu is not None and bbl is not None:
            if   c <= bbl: fire("below_lower_bb")
            elif c >= bbu: fire("above_upper_bb")

        # 52-week range position
        if r52h is not None and r52l is not None and r52h != r52l:
            pct_range = (c - r52l) / (r52h - r52l)
            if   pct_range <= RANGE_52W_LOW:  fire("near_52w_low")
            elif pct_range >= RANGE_52W_HIGH: fire("near_52w_high")

        # Candlestick patterns
        if hammer:     fire("hammer")
        if bull_eng:   fire("bullish_engulfing")
        if shoot_star: fire("shooting_star")
        if bear_eng:   fire("bearish_engulfing")
        if is_doji and rsi and rsi > 60: fire("bearish_doji_top")

        # Volume
        if vol_ratio >= VOLUME_SURGE:
            if is_green: fire("vol_surge_bull")
            elif is_red: fire("vol_surge_bear")

        # Market context
        if spy_bull is True:  fire("market_bullish")
        elif spy_bull is False: fire("market_bearish")

        # ── Decision ─────────────────────────────────────────────────────
        if   score >= ENTRY_THRESHOLD:  decision = "entry"
        elif score <= -EXIT_THRESHOLD:  decision = "exit"
        else:                           decision = "neutral"

        results.append({
            "date":         dt.strftime("%Y-%m-%d"),
            "close":        round(c, 4),
            "score":        round(score, 2),
            "decision":     decision,
            "bull_reasons": [k for k in fired if SIG[k] > 0],
            "bear_reasons": [k for k in fired if SIG[k] < 0],
        })

    return results


# ── TRADING SIMULATION ────────────────────────────────────────────────────────

def simulate_trading(
    signals:       list[dict],
    close_prices:  list[float],
    starting_cash: float = 1000.0,
) -> float:
    """
    Simulate a buy/sell strategy driven by entry/exit signals.

    THIS FUNCTION IS FAIR GAME — modify it to improve val_bpb.

    Current rules (baseline):
      - Start: all cash, no position.
      - Entry signal: invest all available cash (fractional shares allowed).
      - Exit  signal: sell entire position, go to cash.
      - Consecutive entries while already in position: ignored (no cash).
      - End of period: sell any remaining position at last close price.

    Parameters
    ----------
    signals      : output of compute_signals() (list of dicts with 'decision')
    close_prices : closing price for each signal day
    starting_cash: initial portfolio value in dollars

    Returns
    -------
    Final account value in dollars (val_bpb — higher is better).
    """
    cash   = starting_cash
    shares = 0.0

    for i, sig in enumerate(signals):
        price = close_prices[i]
        if price <= 0:
            continue

        if sig["decision"] == "entry" and cash >= price:
            # Buy: invest all cash
            shares_bought = cash / price
            shares += shares_bought
            cash   -= shares_bought * price

        elif sig["decision"] == "exit" and shares > 0:
            # Sell: liquidate entire position
            cash  += shares * price
            shares = 0.0

    # Close any remaining position at the last price
    if shares > 0 and close_prices:
        cash  += shares * close_prices[-1]
        shares = 0.0

    return round(cash, 2)
