# speculate_autoresearch

## Purpose

This is an experiment to have the LLM research the efficacy of investing strategies.

The agent autonomously modifies the signal scoring logic in `speculate.py` to maximize
`val_bpb` — the average final account value of a $1,000 portfolio simulated over one
year of historical data across 8 dividend-focused tickers.

---

## Files

| File | Role | Who touches it |
|---|---|---|
| `speculate_eval.py` | **LOCKED** — evaluation harness, metric definition, data cache | Nobody |
| `speculate.py` | **MUTABLE** — signal weights, thresholds, trading logic | **The agent** (only file you edit) |
| `speculate_program.md` | Agent instructions | **The human** |
| `speculate_results.tsv` | Experiment log (auto-generated) | Do not commit |
| `speculate_eval_data.pkl` | Data cache (auto-generated) | Do not commit |

---

## Setup

Work with the user to complete these steps before the experiment loop begins:

1. **Agree on a run tag** — propose a tag based on today's date (e.g. `mar30`).
   The branch `autoresearch/<tag>` must not already exist — this is a fresh run.

2. **Create the branch**
   ```
   git checkout -b autoresearch/<tag>
   ```

3. **Read all in-scope files** — the repo is small, read them fully:
   - `speculate_eval.py` — locked constants: TEST_TICKERS, EVAL_WINDOW, metric logic, penalties
   - `speculate.py` — the file you will modify: SIG weights, thresholds, parameters, indicator logic, trading simulation

4. **Prime the data cache** — on first run, data is downloaded from Yahoo Finance (~30 sec).
   Run once manually to verify everything works and cache is created:
   ```
   python speculate_eval.py
   ```
   Confirm you see the `---` output block and `val_bpb:` line. This is your baseline.

5. **Initialize results.tsv** with just the header row (tab-separated):
   ```
   commit	val_bpb	bah_baseline	status	description
   ```

6. **Confirm and go** — confirm the setup looks correct, then kick off the experiment loop.

---

## What you CAN modify in speculate.py

**Everything** in `speculate.py` is fair game. There are no protected sections.
The agent is encouraged to be creative and systematic.

**Signal weights and thresholds:**
- `SIG` dict — change any weight, add new signal keys, remove unhelpful ones
- `ENTRY_THRESHOLD`, `EXIT_THRESHOLD` — adjust the decision boundary

**Technical indicator parameters:**
- `RSI_PERIOD` — RSI lookback (default 14)
- `MACD_FAST`, `MACD_SLOW`, `MACD_SIGNAL` — MACD EMA spans (default 12/26/9)
- `BB_WINDOW`, `BB_STD` — Bollinger Band window and standard deviation multiplier
- `SMA_FAST`, `SMA_SLOW` — moving average windows (default 20/50)
- `VOLUME_WINDOW`, `VOLUME_SURGE` — volume average window and surge threshold
- `RANGE_52W_LOW`, `RANGE_52W_HIGH` — 52-week range position thresholds
- `FORWARD_DAYS` — forward window used for signal_score secondary metric

**Signal logic (compute_signals function):**
Modify, add, or remove any scoring block. The following signals (and more) are available from the data:

*Technical indicators (from OHLCV):*
  RSI, MACD (crossovers, histogram), SMA crossovers, SMA alignment/trend,
  Bollinger Bands (upper/lower touch, squeeze), 52-week high/low position,
  volume surges, candlestick patterns (Hammer, Shooting Star, Doji, Engulfing,
  Morning Star, Evening Star, Harami, Piercing Line, Dark Cloud Cover, etc.),
  Average True Range (ATR), momentum, rate of change (ROC), Stochastic
  oscillator, Williams %R, Commodity Channel Index (CCI), On-Balance Volume (OBV),
  VWAP, price gaps, trend strength (ADX), pivot points, support/resistance levels,
  divergence between price and indicators, and more.

*Fundamental data (from the `info` dict — quarterly snapshot):*
  P/E ratio (trailingPE, forwardPE), P/B (priceToBook), P/S (priceToSalesTrailing12Months),
  ROE (returnOnEquity), EBITDA (ebitda), Gross Profit (grossProfits),
  Revenue Growth (revenueGrowth), Debt-to-Equity (debtToEquity),
  Dividend Yield (dividendYield), Payout Ratio (payoutRatio),
  Dividend Rate (dividendRate), 5-Year Avg Dividend Yield (fiveYearAvgDividendYield),
  Current Ratio (currentRatio), Quick Ratio (quickRatio), Beta (beta),
  EPS (trailingEps, forwardEps), Book Value per Share (bookValue),
  Operating Margins (operatingMargins), Profit Margins (profitMargins), and more.

*Market context:*
  SPY vs its own moving averages (broad market bull/bear), sector rotation signals
  derivable from SPY relative performance.

**Trading simulation (simulate_trading function):**
  Change the buy/sell rules. For example:
  - Position sizing (all-in vs fractional allocation per signal)
  - Stop-loss logic (sell if price drops X% from entry)
  - Take-profit logic (sell if price rises X% from entry)
  - Partial buys on moderate signals, full buys on strong signals
  - Trailing stop-loss
  - Re-entry logic after an exit
  - Scaling in/out of positions
  - Time-based exits (sell after N days regardless of signal)

---

## What you CANNOT do

- Modify `speculate_eval.py` — it is the locked ground truth
- Change TEST_TICKERS, EVAL_WINDOW_START, or EVAL_WINDOW_END (these are in speculate_eval.py)
- Install new Python packages — use only what is already available (pandas, numpy, yfinance)
- Call external APIs or web services from speculate.py
- Hard-code knowledge of the test ticker identities or eval period into your scoring logic
  (that would be "cheating" — your signals must generalize, not be overfit to the eval set)

---

## The metric

**`val_bpb` — Final portfolio value from a $1,000 starting budget. Higher is better.**

(Naming mirrors Karpathy's `val_bpb` convention. There, lower was better for loss.
Here it is inverted: higher is better for account value.)

The eval tests your signals on 8 tickers across the 2024 calendar year.
`val_bpb` is the **average final account value** across all 8 tickers, after penalties.

A `bah_baseline` (buy-and-hold comparison) is also printed so you can see whether
your strategy actually beats passive holding. That is your real target.

**Penalties** (applied inside the locked speculate_eval.py):
- Total signals < 10 across all tickers: **−$500** (system fires too rarely to be useful)
- > 50% of all days are signals: **−$200** (system fires too often, signals are noise)

**Secondary metric — `signal_score`** (reported but NOT used for keep/discard decisions):
For each signal day, measures whether price moved in the predicted direction
over the next `FORWARD_DAYS` trading days. Higher = better quality signals.
Use this to understand whether your signals have directional predictive power
separate from the trading simulation outcome.

---

## Output format

```
python speculate_eval.py > run.log 2>&1
```

The script prints:
```
---
val_bpb:           1234.56
avg_val_bpb:       1234.56
bah_baseline:      1456.78
signal_score:      0.0123
n_entry_signals:   45
n_exit_signals:    38
total_signal_days: 83
signal_freq_pct:   4.1
total_days:        2016
tickers_evaluated: 8
penalty:           0.00
eval_seconds:      12.3

Per-ticker results:
  Ticker   Final $   B&H $  Entry   Exit  SigScore
  SCHD     1234.56  1456.78    12      9    0.0234
  ...
```

Extract the key metric:
```
grep "^val_bpb:" run.log
```

---

## Logging results

Log every completed experiment to `results.tsv` (tab-separated — commas break descriptions).

**Header:**
```
commit	val_bpb	bah_baseline	status	description
```

**Columns:**
1. `commit` — git commit hash (short, 7 chars)
2. `val_bpb` — final value achieved (e.g. `1234.56`) — use `0.00` for crashes
3. `bah_baseline` — buy-and-hold value from run.log (context for comparison)
4. `status` — `keep`, `discard`, or `crash`
5. `description` — short plain-English note on what this experiment tried

**Example:**
```
commit	val_bpb	bah_baseline	status	description
a1b2c3d	1000.00	1234.56	keep	baseline
b2c3d4e	1189.34	1234.56	keep	raised MACD weights, lowered RSI weight
c3d4e5f	 891.00	1234.56	discard	removed Bollinger Band signals entirely
d4e5f6g	1312.55	1234.56	keep	added stop-loss at 5% below entry price
e5f6g7h	   0.00	1234.56	crash	ATR calculation error — missing column
```

**Important:** Do NOT commit `results.tsv` or `speculate_eval_data.pkl` — they are untracked.

---

## Simplicity criterion

All else being equal, simpler is better.

- A $50 improvement that adds 80 lines of brittle logic? Probably not worth it.
- A $50 improvement from removing or simplifying code? Definitely keep.
- No improvement but much cleaner code? Keep.

Weigh complexity cost honestly. Every added IF block is technical debt the next
iteration has to work around.

---

## The experiment loop

```
LOOP FOREVER — OR UNTIL APPROACHING USAGE LIMIT:

  1. Check git state: confirm the current branch and last commit.

  2. Form a hypothesis: based on results so far, decide ONE experimental change.
     Start simple (adjust a weight), then get bolder if easy wins are exhausted.
     Build on what worked. Revisit near-misses with a twist.

  3. Modify speculate.py with the experimental idea.

  4. git commit -m "brief description of change"

  5. Run evaluation (redirected — do NOT let output flood context):
        python speculate_eval.py > run.log 2>&1

  6. Read results:
        grep "^val_bpb:\|^bah_baseline:\|^signal_score:\|^penalty:" run.log

     If grep returns nothing, the run crashed.
     Read the stack trace:  tail -n 40 run.log
     Attempt a fix if it is trivial (typo, missing key in SIG dict, etc.).
     If the idea is fundamentally broken, log it as "crash" and move on.

  7. Log to results.tsv (do NOT commit this file).

  8. If val_bpb IMPROVED (higher than the current best):
        → KEEP: the commit already represents the new best state. Advance.

     If val_bpb is EQUAL OR WORSE:
        → DISCARD: git reset --hard HEAD~1
        → You are back to the previous best state.

  9. Loop.
```

**Timeout:** Each eval should complete in under 2 minutes (typically 10–30 seconds once data
is cached). If a run hangs beyond 5 minutes, kill it (`Ctrl+C`), treat it as a crash, and revert.

**Usage Limit rule:** Before starting each new experiment, briefly assess whether you are
approaching your usage limits (context window, token budget). If you are near the limit:
  - Finish logging the current experiment result to results.tsv.
  - Write a brief `STOPPING: near usage limit after N experiments` note to run.log.
  - Stop. Do not start a new modification cycle.
  - The human will resume with a fresh session, pointing to this same branch.

**NEVER STOP otherwise.** Once the loop begins, do not pause to ask the human whether
to continue. Do not ask "is this a good stopping point?" The human may be away and expects
autonomous progress until interrupted or until the usage limit is reached. If you run out of
obvious ideas: re-read the files, look at the per-ticker breakdown, identify the worst-performing
ticker, study what signals fire most on it, try combinations of near-misses from the log,
try more radical changes to simulate_trading(), add a new indicator type entirely.

---

## Research strategy suggestions (to get you started)

These are starting points — not constraints. Explore freely.

**Phase 1 — weight tuning (fast, low risk):**
Adjust individual values in the SIG dict. Try doubling MACD crossover weights.
Try zeroing out low-conviction signals (market_bullish, uptrend_aligned). Try
asymmetric thresholds (e.g. ENTRY_THRESHOLD=4.0, EXIT_THRESHOLD=5.5).

**Phase 2 — indicator parameters (medium risk):**
Try RSI_PERIOD=9 or 21. Try faster MACD (8/17/9). Try wider Bollinger Bands (2.5 std).
Try SMA_FAST=10 with SMA_SLOW=30.

**Phase 3 — new signals (medium risk):**
Add momentum signals (rate of change over 5/10 days). Add ATR-based volatility signals.
Add fundamental signals using the info dict (e.g. fire a bullish signal if P/E < 15,
add a bearish signal if payoutRatio > 0.9). Add a dividend yield signal (buy when yield
is elevated relative to its sector).

**Phase 4 — trading logic (high impact, high risk):**
Modify simulate_trading(). Try a 5% stop-loss. Try partial position sizing (50% cash
on entry, all-in on second consecutive entry). Try time-based exit (sell after 20 days
regardless of signals). Try only trading during bull market periods (SPY above SMA50).

**Phase 5 — signal interaction (advanced):**
Fire signals only when multiple independent indicators agree simultaneously
(AND logic rather than additive scoring). Create a "conviction tier" system.
