"""
speculate_eval.py — LOCKED Evaluation Harness
==============================================
DO NOT MODIFY THIS FILE.

This file defines the ground truth for all experiments:
  - Which tickers are tested (TEST_TICKERS)
  - Which time window is evaluated (EVAL_START → EVAL_END)
  - How the metric is computed
  - The output format that program.md parses

The agent modifies speculate.py only. This file is read-only.

Caching: raw OHLCV + fundamentals are downloaded once and stored in
speculate_eval_data.pkl. Subsequent runs load from cache (fast).
Delete the .pkl file to force a fresh download.
"""

import os
import pickle
import time

import numpy as np
import yfinance as yf

from speculate import (
    compute_signals,
    simulate_trading,
    FORWARD_DAYS,
)

# ── LOCKED CONSTANTS ─────────────────────────────────────────────────────────
# These define the evaluation ground truth. Do not modify.

TEST_TICKERS = [
    "SCHD",   # Schwab US Dividend Equity ETF
    "O",      # Realty Income (monthly dividend REIT)
    "JNJ",    # Johnson & Johnson (Dividend King, healthcare)
    "VZ",     # Verizon (high yield telecom)
    "KO",     # Coca-Cola (Dividend King, consumer)
    "HD",     # Home Depot (growth dividend, retail)
    "JPM",    # JPMorgan Chase (diversified financial)
    "MCD",    # McDonald's (consistent dividend growth)
]

# Data fetch window: extra year of warmup before eval window
DATA_START  = "2023-01-01"   # fetch from here (indicator warmup)
DATA_END    = "2024-12-31"   # fetch through here

# Evaluation window: signals are only scored within this range
EVAL_WINDOW_START = "2024-01-01"
EVAL_WINDOW_END   = "2024-12-31"

# Trading simulation parameters
STARTING_CASH = 1000.0

# Cache settings
CACHE_PATH        = "speculate_eval_data.pkl"
CACHE_MAX_AGE_HRS = 24   # re-download if older than this

# ── DATA MANAGEMENT ───────────────────────────────────────────────────────────

def _load_data() -> dict:
    """
    Returns cached data dict or downloads fresh from Yahoo Finance.

    Cache structure: {symbol: {"hist": DataFrame, "spy": DataFrame, "info": dict}}
    The spy DataFrame is shared across all tickers.
    """
    if os.path.exists(CACHE_PATH):
        age_hrs = (time.time() - os.path.getmtime(CACHE_PATH)) / 3600
        if age_hrs < CACHE_MAX_AGE_HRS:
            with open(CACHE_PATH, "rb") as f:
                return pickle.load(f)
        print("Cache expired — re-downloading data...")
    else:
        print("No cache found — downloading evaluation data (one-time, ~30 sec)...")

    data = {}

    # Fetch SPY first (shared market context)
    spy = yf.Ticker("SPY").history(start=DATA_START, end=DATA_END)
    spy.index = spy.index.tz_localize(None) if spy.index.tzinfo else spy.index

    for sym in TEST_TICKERS:
        tkr  = yf.Ticker(sym)
        hist = tkr.history(start=DATA_START, end=DATA_END)
        hist.index = hist.index.tz_localize(None) if hist.index.tzinfo else hist.index

        # Pull the fundamentals snapshot (quarterly; constant across all days)
        info = tkr.info or {}

        data[sym] = {"hist": hist, "spy": spy, "info": info}
        print(f"  {sym}: {len(hist)} trading days, "
              f"P/E={info.get('trailingPE', 'n/a')}, "
              f"Yield={round(info.get('dividendYield', 0) * 100, 2) if info.get('dividendYield') else 'n/a'}%")

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(data, f)
    print(f"Data cached to {CACHE_PATH}\n")
    return data


# ── EVALUATION ────────────────────────────────────────────────────────────────

def evaluate() -> dict:
    """
    Run the full evaluation across all test tickers.

    For each ticker:
      1. Compute signals using speculate.compute_signals()
      2. Restrict to the eval window (EVAL_WINDOW_START → EVAL_WINDOW_END)
      3. Simulate trading using speculate.simulate_trading()  → val_bpb
      4. Compute forward-return signal quality score          → signal_score
      5. Compute buy-and-hold baseline for the same window    → bah_value

    Returns aggregated metrics dict.
    """
    t0   = time.time()
    data = _load_data()

    per_ticker_results = []

    for sym, d in data.items():
        hist     = d["hist"]
        spy_hist = d["spy"]
        info     = d["info"]

        # Compute signals for the full 2-year history (no lookahead)
        all_signals = compute_signals(hist, spy_hist, info)

        # Restrict to evaluation window
        signals = [s for s in all_signals
                   if EVAL_WINDOW_START <= s["date"] <= EVAL_WINDOW_END]

        if len(signals) < 5:
            print(f"  WARNING: {sym} has only {len(signals)} eval-window signals — skipping")
            continue

        prices = [s["close"] for s in signals]

        # --- val_bpb: simulated trading P&L ---
        final_value = simulate_trading(signals, prices, STARTING_CASH)

        # --- Buy-and-hold baseline ---
        bah_value = round(STARTING_CASH * (prices[-1] / prices[0]), 2) if prices[0] > 0 else STARTING_CASH

        # --- signal_score: forward-return quality ---
        # Measure whether entry signals go up and exit signals go down
        # over the next FORWARD_DAYS trading days.
        entry_fwd = []
        exit_fwd  = []
        for i, sig in enumerate(signals):
            fwd_i = min(i + FORWARD_DAYS, len(signals) - 1)
            if fwd_i == i:
                continue
            fwd_ret = (signals[fwd_i]["close"] - sig["close"]) / sig["close"]
            if sig["decision"] == "entry":
                entry_fwd.append(fwd_ret)
            elif sig["decision"] == "exit":
                exit_fwd.append(fwd_ret)

        mean_entry = float(np.mean(entry_fwd)) if entry_fwd else 0.0
        mean_exit  = float(np.mean(exit_fwd))  if exit_fwd  else 0.0
        # Higher signal_score = entries went up more, exits went down more
        signal_score = mean_entry - mean_exit

        n_entry  = sum(1 for s in signals if s["decision"] == "entry")
        n_exit   = sum(1 for s in signals if s["decision"] == "exit")

        per_ticker_results.append({
            "symbol":       sym,
            "final_value":  final_value,
            "bah_value":    bah_value,
            "signal_score": signal_score,
            "n_entry":      n_entry,
            "n_exit":       n_exit,
            "n_days":       len(signals),
        })

    if not per_ticker_results:
        return {"error": "No tickers evaluated successfully."}

    # Aggregate across all tickers
    avg_val_bpb    = float(np.mean([r["final_value"]  for r in per_ticker_results]))
    avg_bah        = float(np.mean([r["bah_value"]    for r in per_ticker_results]))
    avg_sig_score  = float(np.mean([r["signal_score"] for r in per_ticker_results]))
    total_entry    = sum(r["n_entry"] for r in per_ticker_results)
    total_exit     = sum(r["n_exit"]  for r in per_ticker_results)
    total_days     = sum(r["n_days"]  for r in per_ticker_results)
    total_signals  = total_entry + total_exit

    # Signal frequency penalty
    # Too few signals = system is useless; too many = noisy, can't trust them
    penalty = 0.0
    if total_signals < 10:
        penalty = -500.0   # effectively disqualifies near-zero-signal configs
    elif total_days > 0 and (total_signals / total_days) > 0.50:
        penalty = -200.0   # penalise configs that fire on more than half of days

    val_bpb = round(avg_val_bpb + penalty, 2)

    elapsed = round(time.time() - t0, 1)
    return {
        "val_bpb":           val_bpb,
        "avg_val_bpb":       round(avg_val_bpb, 2),
        "bah_baseline":      round(avg_bah, 2),     # buy-and-hold for reference
        "signal_score":      round(avg_sig_score, 4),
        "n_entry_signals":   total_entry,
        "n_exit_signals":    total_exit,
        "total_signal_days": total_signals,
        "total_days":        total_days,
        "signal_freq_pct":   round(100.0 * total_signals / total_days, 1) if total_days else 0,
        "tickers_evaluated": len(per_ticker_results),
        "penalty":           penalty,
        "eval_seconds":      elapsed,
        "per_ticker":        per_ticker_results,
    }


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = evaluate()

    if "error" in results:
        print(f"ERROR: {results['error']}")
        raise SystemExit(1)

    # ── Standard output format (program.md parses this) ───────────────────
    # Lines starting with known keys are grep-able.
    print("---")
    print(f"val_bpb:           {results['val_bpb']:.2f}")
    print(f"avg_val_bpb:       {results['avg_val_bpb']:.2f}")
    print(f"bah_baseline:      {results['bah_baseline']:.2f}")
    print(f"signal_score:      {results['signal_score']:.4f}")
    print(f"n_entry_signals:   {results['n_entry_signals']}")
    print(f"n_exit_signals:    {results['n_exit_signals']}")
    print(f"total_signal_days: {results['total_signal_days']}")
    print(f"signal_freq_pct:   {results['signal_freq_pct']:.1f}")
    print(f"total_days:        {results['total_days']}")
    print(f"tickers_evaluated: {results['tickers_evaluated']}")
    print(f"penalty:           {results['penalty']:.2f}")
    print(f"eval_seconds:      {results['eval_seconds']}")

    # Per-ticker breakdown
    print("\nPer-ticker results:")
    print(f"  {'Ticker':<8} {'Final $':>9} {'B&H $':>9} {'Entry':>6} {'Exit':>6} {'SigScore':>9}")
    for r in results["per_ticker"]:
        print(f"  {r['symbol']:<8} "
              f"{r['final_value']:>9.2f} "
              f"{r['bah_value']:>9.2f} "
              f"{r['n_entry']:>6} "
              f"{r['n_exit']:>6} "
              f"{r['signal_score']:>9.4f}")
