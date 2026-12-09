"""
test_backtest_runner_sequential.py — 순차 백테스트 단위 테스트

검증 대상: runtime/backtest_runner.py (run_survival_system_sequential)

테스트 항목:
  1. 순차 백테스트가 미래 equity를 사용하지 않는지 (look-ahead bias 방지)
     - 상태 판정에 당일까지 누적된 equity만 사용해야 하며, 다음 날 데이터가 오늘 상태에 영향을 주면 안 된다
  2. final_position = alpha_position × risk_budget (정확한 곱셈 관계)
     - 생존 상태 기반 risk_budget과 alpha_position의 곱이 최종 포지션이어야 한다
"""

import pandas as pd

from core.alpha_engine import AlphaConfig, AlphaEngine
from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from core.risk_budget import RiskBudgetConfig, RiskBudgetEngine
from core.state_classifier import StateClassifier, StateThresholdConfig
from core.survival_engine import SurvivalEngine
from runtime.backtest_runner import run_survival_system_sequential


def test_sequential_state_uses_past_market_metrics_only():
    """상태 판정이 과거 market metric만 참조하는지 검증한다 (look-ahead bias 방지).

    index 1: 전일(index 0) 데이터만 보유 → 초기 상태 Normal
    index 2: index 1까지 market 기준으로 상태 판정 → drawdown이 defense 임계(-10%)를 넘으면 Defense
    미래 행(index 3)의 데이터는 index 2 상태 판정에 포함되면 안 된다.
    """
    dates = pd.date_range("2020-01-01", periods=4)
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0],
            "High": [115.0, 115.0, 100.0, 100.0],
            "Low": [85.0, 100.0, 100.0, 100.0],
            "Close": [100.0, 89.0, 100.0, 100.0],
        },
        index=dates,
    )

    result = run_survival_system_sequential(
        df,
        AlphaEngine(
            AlphaConfig(
                breakout_k=0.5,
                momentum_ma_window=1,
                breakout_weight=1.0,
                momentum_weight=0.0,
            )
        ),
        PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0)),
        SurvivalEngine(),
        StateClassifier(
            StateThresholdConfig(
                defense_dd=-0.10,
                defense_tuw=99,
                defense_fragile_dd=-0.50,
                defense_fg=1.0,
                warning_dd=-0.05,
                warning_tuw=50,
                warning_fg=1.0,
            )
        ),
        RiskBudgetEngine(),
        warmup_days=1,
    )

    assert result.states.iloc[1] == "Normal"
    assert result.states.iloc[2] == "Defense"


def test_sequential_final_position_is_alpha_times_risk_budget():
    """final_position = alpha_position × risk_budget 관계가 성립하는지 검증한다.

    risk_budget은 상태에 따라 결정되고 alpha_position은 알파 신호에서 나온다.
    두 값의 곱이 [0, 1]로 클리핑된 값이 final_position이어야 한다.
    """
    dates = pd.date_range("2020-01-01", periods=4)
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0],
            "High": [100.0, 101.0, 101.0, 101.0],
            "Low": [100.0, 99.0, 99.0, 99.0],
            "Close": [100.0, 101.0, 101.0, 101.0],
        },
        index=dates,
    )

    result = run_survival_system_sequential(
        df,
        AlphaEngine(
            AlphaConfig(
                breakout_k=0.5,
                momentum_ma_window=1,
                breakout_weight=1.0,
                momentum_weight=0.0,
            )
        ),
        PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0)),
        SurvivalEngine(),
        StateClassifier(),
        RiskBudgetEngine(RiskBudgetConfig(normal=1.0, warning=0.6, defense=0.2, recovery=0.5)),
        warmup_days=1,
    )

    expected = (result.alpha_position * result.risk_budget).clip(0.0, 1.0)

    pd.testing.assert_series_equal(
        result.final_position,
        expected.rename("final_position"),
    )


def test_sequential_state_uses_market_drawdown_not_portfolio_drawdown():
    """Market drawdown should trigger Defense even if alpha avoided the loss."""
    dates = pd.date_range("2020-01-01", periods=5)
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 120.0, 100.0, 130.0],
            "High": [100.0, 120.0, 121.0, 130.0, 131.0],
            "Low": [100.0, 100.0, 99.0, 100.0, 130.0],
            "Close": [100.0, 120.0, 100.0, 130.0, 131.0],
        },
        index=dates,
    )

    result = run_survival_system_sequential(
        df,
        AlphaEngine(
            AlphaConfig(
                breakout_k=0.5,
                momentum_ma_window=1,
                breakout_weight=1.0,
                momentum_weight=0.0,
            )
        ),
        PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0)),
        SurvivalEngine(),
        StateClassifier(
            StateThresholdConfig(
                defense_dd=-0.10,
                defense_tuw=99,
                defense_fragile_dd=-0.50,
                defense_fg=1.0,
                warning_dd=-0.05,
                warning_tuw=50,
                warning_fg=1.0,
            )
        ),
        RiskBudgetEngine(),
        warmup_days=1,
    )

    assert result.survival_vars["market_drawdown"].iloc[2] <= -0.10
    assert result.survival_vars["portfolio_drawdown"].iloc[2] == 0.0
    assert result.states.iloc[3] == "Defense"
