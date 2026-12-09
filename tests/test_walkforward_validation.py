"""Smoke tests for run_walkforward_validation."""

import numpy as np
import pandas as pd

from core.alpha_engine import AlphaConfig, AlphaEngine
from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from core.risk_budget import RiskBudgetEngine
from core.state_classifier import StateClassifier, StateThresholdConfig
from core.survival_engine import SurvivalConfig, SurvivalEngine
from runtime.experiment_runner import run_walkforward_validation


def _engines():
    return (
        AlphaEngine(AlphaConfig(momentum_ma_window=5)),
        PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0)),
        SurvivalEngine(SurvivalConfig(fragility_window=5, recovery_speed_window=3)),
        StateClassifier(StateThresholdConfig(defense_tuw=20, warning_tuw=10)),
        RiskBudgetEngine(),
    )


def _df(n: int = 700) -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=n, freq="B")
    close = pd.Series([100.0 + i * 0.05 + 2.0 * np.sin(i / 30.0) for i in range(n)], index=dates)
    return pd.DataFrame(
        {"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99, "Close": close}
    )


def test_walkforward_validation_returns_nonempty_dataframe():
    result = run_walkforward_validation(
        "TST",
        _df(),
        *_engines(),
        train_years=1,
        test_years=1,
        trend_ma_window=5,
        vol_window=5,
        trailing_reentry_ma_window=5,
    )
    assert not result.empty


def test_walkforward_validation_has_required_columns():
    result = run_walkforward_validation(
        "TST",
        _df(),
        *_engines(),
        train_years=1,
        test_years=1,
        trend_ma_window=5,
        vol_window=5,
        trailing_reentry_ma_window=5,
    )
    required = {"Strategy", "CAGR_train", "CAGR_test", "Period", "Train_Start", "Test_End"}
    assert required.issubset(result.columns)
    assert "Survival System" in result["Strategy"].values
