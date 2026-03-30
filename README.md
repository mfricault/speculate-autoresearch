# speculate-autoresearch

An autonomous LLM-driven experiment loop for optimizing stock trading signal strategies,
inspired by [Andrej Karpathy's autoresearch pattern](https://github.com/karpathy/autoresearch).

## How it works

The agent autonomously modifies `speculate.py` to maximize `val_bpb` — the average final
account value of a $1,000 portfolio simulated over one year of historical data across
8 dividend-focused tickers.

- **`speculate.py`** — the only file the agent edits: signal weights, indicator parameters, trading logic
- **`speculate_eval.py`** — locked evaluation harness; defines tickers, eval window, metric
- **`speculate_program.md`** — agent instructions (read this first)

## Metric

**`val_bpb`** — final portfolio value from a $1,000 starting budget. Higher is better.

Tested on 8 tickers (SCHD, O, JNJ, VZ, KO, HD, JPM, MCD) over the 2024 calendar year.
A buy-and-hold baseline is printed for comparison.

## Quick start

```bash
pip install -r requirements.txt

# Prime the data cache (~30 sec first run, then instant)
python speculate_eval.py
```

## Running an autoresearch session

Point an LLM agent at `speculate_program.md`. The agent will:
1. Create a dated branch (`autoresearch/<tag>`)
2. Loop: hypothesis → edit `speculate.py` → commit → eval → log → keep or revert
3. Stop when approaching usage limits and log a stopping note

## Files

| File | Role |
|---|---|
| `speculate_eval.py` | **LOCKED** — evaluation harness, metric, data cache |
| `speculate.py` | **MUTABLE** — signal weights, thresholds, trading logic |
| `speculate_program.md` | Agent instructions |
| `speculate_results.tsv` | Experiment log (auto-generated, not committed) |
| `speculate_eval_data.pkl` | Data cache (auto-generated, not committed) |
