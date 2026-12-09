# Survival-State Driven Portfolio Control

A daily risk-control layer for an ETF trading strategy (SPY, QQQ, 2015–2025). It classifies market conditions into four "survival states" and scales the position size of the strategy underneath.

The capstone results looked excellent. While re-validating them for this portfolio, I found a look-ahead bias in the trading signal. With it removed, the strategy has no edge. This repository shows the system, the bug, how it was found, and the corrected results.

**[Live dashboard](https://mgsong009.github.io/survival-portfolio-control/)** · [Original capstone report (Korean)](docs/capstone_report_original_ko.md) · 2-person team project

![Dashboard](docs/images/dashboard.png)

## Problem

Investors usually abandon a strategy after a deep loss rather than after a low return. Buy & Hold on SPY/QQQ fell more than 30% at its worst point between 2015 and 2025. The goal was a strategy that limits that drawdown while keeping a stable return.

## Method

```text
FinalPosition = AlphaPosition × RiskBudget(SurvivalState)
```

1. **Alpha signal** (teammate): volatility breakout (buy when the price crosses open + k × yesterday's range, sell at the close) + lagged momentum (previous close vs. moving average).
2. **Survival metrics** (me): market drawdown, time under water and recovery speed of the ETF, plus the fragility of the strategy's own recent returns.
3. **State classification** (me): every day is placed in one of four states, each with a risk budget.

   | State | Meaning | Risk budget |
   |---|---|---:|
   | Normal | No warning signs | 1.0 |
   | Warning | Some risk signals | 0.6 |
   | Defense | Deep loss or long time under water | 0.28 (tuned) |
   | Recovery | Leaving a risk period | 0.55 (tuned) |

4. **Sequential backtest** (me): states are updated strictly day by day using only information up to the previous day (`run_survival_system_sequential`). Fee 0.1% + slippage 0.05% per trade, 8 comparison strategies, Optuna tuning, train/test splits, rolling out-of-sample folds, ablation and cost stress tests.

## What validation found

The original breakout return only counted days that **closed above the open** (`Close >= Open`). That is unknown when the trade is entered, so the backtest was choosing winning days in hindsight. The clue was in our own ablation: removing this single filter turned the result from strongly positive to negative.

I made the filter off by default (it stays only as an ablation variant for comparison), added a test that a losing breakout day is counted as a loss, and re-ran everything on the same price data. Buy & Hold and the other baselines reproduce to the decimal, so the change is isolated to the signal.

SPY + QQQ equal-weight account ([`lookahead_comparison_account.csv`](outputs/tables/lookahead_comparison_account.csv)):

| Strategy | CAGR before → after | Max drawdown before → after | Sharpe before → after |
|---|---:|---:|---:|
| Buy & Hold | 16.2% → 16.2% | -30.9% → -30.9% | 0.86 → 0.86 |
| Alpha only | 24.2% → **-0.8%** | -6.4% → **-19.1%** | 2.85 → -0.10 |
| Drawdown rule | 22.6% → -1.1% | -5.3% → -13.2% | 2.77 → -0.52 |
| Survival System | 13.5% → **-1.3%** | -5.2% → **-17.9%** | 2.31 → -0.27 |

## Corrected results

- **The alpha signal has no edge** once look-ahead is removed, so nothing built on it beats Buy & Hold (16.2% CAGR) or simple volatility targeting (9.5% CAGR, -13.9% max drawdown).
- **The survival layer still reduces risk on the same signal**: account volatility 6.3% → 4.4% and max drawdown -19.1% → -17.9% versus Alpha only. Across 8 out-of-sample test years, mean max drawdown falls from -5.7% to -4.1% (SPY) and -6.9% to -5.0% (QQQ) ([`walkforward_report_*.csv`](outputs/tables)).
- **It does not create return**: the reduction comes with lower exposure, and the strategy loses money after costs (-1.3% CAGR, account).
- **Costs matter**: doubling trading costs moves SPY CAGR from -2.2% to -6.4% ([`cost_sensitivity_SPY.csv`](outputs/tables/cost_sensitivity_SPY.csv)).

## Team and my role

| | Work |
|---|---|
| **Me** ([@mgsong009](https://github.com/mgsong009)) | Designed and implemented the survival system on top of the alpha engine: survival metrics, 4-state classifier, risk budget, sequential backtest runner. Built the validation suite and the Vue dashboard, wrote the report. After the course: found and fixed the look-ahead bias, re-ran all experiments and made the dashboard data reproducible. |
| Teammate ([@bokhyun01](https://github.com/bokhyun01)) | Built the base alpha system (breakout + momentum signals), MySQL result storage and hyperparameter tuning. |

## Run

Dashboard (reads the saved results, no backend):

```bash
cd frontend && npm install && npm run dev
```

Experiments (downloads prices with yfinance, then rebuilds every table and the dashboard data):

```bash
pip install -r requirements.txt
python main_experiment.py
python -m pytest tests -q
```

Settings are in [`config/settings.yaml`](config/settings.yaml); set `require_bullish_breakout_close: true` to reproduce the original look-ahead results. MySQL export is optional (`DB_ENABLED=1`, see `.env.example`). Code comments are in Korean.

## Structure

```text
core/            alpha, survival metrics, state classifier, risk budget, portfolio, metrics
runtime/         backtest, experiment, rolling validation, tuning and paper-trading runners
report/          builds frontend/public/dashboard_data.json from the result tables
data/ config/ db/ state/ visualization/
tests/           behaviour and reproducibility tests
frontend/        Vue 3 + ECharts dashboard
outputs/tables/  result tables from the corrected run
```

## Limitations and next steps

- Parameters are tuned with Optuna on the full 2015–2025 period, not re-fitted per fold.
- Only two US equity ETFs were tested.
- Next step: put the survival layer on a signal with a real edge. A quick test on plain Buy & Hold with default settings did not help (SPY CAGR 13.5% → 2.1%, max drawdown -33.7% → -27.1%), so the state rules themselves need rethinking, for example a continuous risk budget instead of four fixed levels.
