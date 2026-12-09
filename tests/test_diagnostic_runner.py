import pandas as pd

from runtime.diagnostic_runner import (
    run_ablation_study,
    run_cost_sensitivity,
    run_period_regime_analysis,
    run_survival_score_ablation,
)


def _cfg() -> dict:
    return {
        "alpha": {
            "breakout_k": 0.5,
            "momentum_ma_window": 5,
            "breakout_weight": 0.5,
            "momentum_weight": 0.5,
            "require_bullish_breakout_close": True,
        },
        "portfolio": {
            "initial_capital": 1.0,
            "fee": 0.0,
            "slippage": 0.0,
            "position_lag": 1,
        },
        "baseline": {
            "trend_ma_window": 5,
            "vol_target": 0.10,
            "vol_window": 5,
            "vol_max_leverage": 1.0,
            "fixed_rebalance_weight": 0.6,
            "cppi_floor": 0.8,
            "cppi_multiplier": 3.0,
            "trailing_stop_loss": 0.10,
            "trailing_reentry_ma_window": 5,
        },
        "survival": {
            "fragility_window": 5,
            "fragility_warmup_fill": 0.5,
            "recovery_speed_window": 3,
            "sequential_warmup_days": 5,
        },
        "state_threshold": {
            "defense_dd": -0.15,
            "defense_tuw": 20,
            "defense_fragile_dd": -0.06,
            "defense_fg": 0.7,
            "warning_dd": -0.05,
            "warning_tuw": 10,
            "warning_fg": 0.6,
            "recovery_fg": 0.7,
            "recovery_dd_ratio": 0.7,
            "defense_exit_tuw": 5,
            "max_defense_days": 20,
        },
        "risk_budget": {
            "normal": 1.0,
            "warning": 0.6,
            "defense": 0.3,
            "recovery": 0.6,
        },
        "metrics": {"annualization_factor": 252},
    }


def _df() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=80)
    close = pd.Series([100 + i * 0.2 + (i % 7) for i in range(80)], index=dates)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=dates,
    )


def test_ablation_study_outputs_variants():
    table = run_ablation_study("TST", _df(), _cfg())

    assert "Variant" in table.columns
    assert "Defense_Ratio" in table.columns
    assert "Full System" in set(table["Variant"])


def test_cost_sensitivity_outputs_cost_scenarios():
    table = run_cost_sensitivity("TST", _df(), _cfg())

    assert set(table["Scenario"]) == {"Low Cost", "Base", "2x Cost", "3x Cost"}
    assert {"Fee", "Slippage", "CAGR"}.issubset(table.columns)


def test_survival_score_ablation_outputs_score_variants():
    table = run_survival_score_ablation("TST", _df(), _cfg())

    assert {"Full", "No RS", "No TUW", "No Fragility", "No log TUW", "DD only"} == set(
        table["Variant"]
    )
    assert {"Mean_Score", "Min_Score", "Max_Score"}.issubset(table.columns)


def test_period_regime_analysis_outputs_available_periods():
    table = run_period_regime_analysis("TST", _df(), _cfg())

    assert not table.empty
    assert {"Period", "Strategy", "CAGR"}.issubset(table.columns)
    assert set(table["Period"]) == {"COVID Crash"}
