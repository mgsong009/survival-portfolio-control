import pandas as pd

from core.alpha_engine import AlphaConfig, AlphaEngine
from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from core.risk_budget import RiskBudgetEngine
from core.state_classifier import StateClassifier
from core.survival_engine import SurvivalEngine
from runtime.backtest_runner import run_drawdown_rule, run_survival_system_sequential


def _volatile_breakout_df() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=5)
    return pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "High": [110.0, 130.0, 100.0, 130.0, 100.0],
            "Low": [90.0, 90.0, 90.0, 90.0, 90.0],
            "Close": [100.0, 150.0, 75.0, 150.0, 75.0],
        },
        index=dates,
    )


def _alpha_engine() -> AlphaEngine:
    return AlphaEngine(
        AlphaConfig(
            breakout_k=0.5,
            momentum_ma_window=2,
            breakout_weight=1.0,
            momentum_weight=0.0,
        )
    )


def _portfolio_engine(vol_cost_enabled: bool) -> PortfolioEngine:
    return PortfolioEngine(
        PortfolioConfig(
            fee=0.001,
            slippage=0.0,
            vol_cost_enabled=vol_cost_enabled,
            vol_cost_window=2,
            vol_cost_multiplier=10.0,
            vol_cost_min=1.0,
            vol_cost_max=10.0,
        )
    )


def test_drawdown_rule_manual_loop_applies_volatility_cost_model():
    df = _volatile_breakout_df()
    base = run_drawdown_rule(
        df,
        _alpha_engine(),
        _portfolio_engine(vol_cost_enabled=False),
        SurvivalEngine(),
    )
    vol_cost = run_drawdown_rule(
        df,
        _alpha_engine(),
        _portfolio_engine(vol_cost_enabled=True),
        SurvivalEngine(),
    )

    assert vol_cost.cost.sum() > base.cost.sum()


def test_survival_sequential_manual_loop_applies_volatility_cost_model():
    df = _volatile_breakout_df()
    base = run_survival_system_sequential(
        df,
        _alpha_engine(),
        _portfolio_engine(vol_cost_enabled=False),
        SurvivalEngine(),
        StateClassifier(),
        RiskBudgetEngine(),
        warmup_days=10,
    )
    vol_cost = run_survival_system_sequential(
        df,
        _alpha_engine(),
        _portfolio_engine(vol_cost_enabled=True),
        SurvivalEngine(),
        StateClassifier(),
        RiskBudgetEngine(),
        warmup_days=10,
    )

    assert vol_cost.portfolio.cost.sum() > base.portfolio.cost.sum()
