"""
test_backtest_runner_alpha_components.py — Alpha-only 백테스트 수익률 계산 단위 테스트

검증 대상: runtime/backtest_runner.py (run_alpha_only)

테스트 항목:
  1. Breakout 진입가(Open + k × 전일 고저 범위) 기준 목표가→종가 수익률 사용 여부
     - 당일 Open으로 시작해 목표 돌파 시 진입 → 종가 청산 수익 반영
  2. 양봉(Close > Open) 필터 미충족 시 gross_return = 0 처리
     - Close ≤ Open이면 음봉 → 돌파 진입 무효, 당일 수익 0으로 처리
"""

import pandas as pd
import pytest

from core.alpha_engine import AlphaConfig, AlphaEngine
from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from runtime.backtest_runner import run_alpha_only


def test_alpha_only_uses_target_to_close_breakout_return_with_positive_close_filter():
    """Breakout 진입가 기준 수익률 계산과 양봉 필터를 동시에 검증한다.

    index 1: High=110, Open=100, Close=110 → 양봉, 목표가=100+0.5×(105-95)=105
              gross_return = (110 - 105) / 105 ≈ 0.0476
    index 2: High=110, Open=100, Close=90  → 음봉(Close < Open) → 필터 탈락 → 0.0
    """
    dates = pd.date_range("2020-01-01", periods=5)
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "High": [105.0, 110.0, 110.0, 100.0, 100.0],
            "Low": [95.0, 95.0, 95.0, 100.0, 100.0],
            "Close": [100.0, 110.0, 90.0, 100.0, 100.0],
        },
        index=dates,
    )
    alpha_engine = AlphaEngine(
        AlphaConfig(
            breakout_k=0.5,
            momentum_ma_window=2,
            breakout_weight=1.0,
            momentum_weight=0.0,
            require_bullish_breakout_close=True,
        )
    )
    portfolio_engine = PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0))

    result = run_alpha_only(df, alpha_engine, portfolio_engine)

    assert result.gross_returns.iloc[1] == pytest.approx((110.0 - 105.0) / 105.0)
    assert result.gross_returns.iloc[2] == 0.0

    # 기본값(필터 꺼짐)에서는 음봉 돌파일도 손실로 반영해야 한다 (look-ahead 없음).
    default_engine = AlphaEngine(
        AlphaConfig(breakout_k=0.5, momentum_ma_window=2, breakout_weight=1.0, momentum_weight=0.0)
    )
    default_result = run_alpha_only(df, default_engine, portfolio_engine)
    target_day2 = 100.0 + 0.5 * (110.0 - 95.0)
    assert default_result.gross_returns.iloc[2] == pytest.approx((90.0 - target_day2) / target_day2)


def test_alpha_only_can_disable_positive_close_filter():
    dates = pd.date_range("2020-01-01", periods=5)
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "High": [105.0, 110.0, 110.0, 100.0, 100.0],
            "Low": [95.0, 95.0, 95.0, 100.0, 100.0],
            "Close": [100.0, 110.0, 90.0, 100.0, 100.0],
        },
        index=dates,
    )
    alpha_engine = AlphaEngine(
        AlphaConfig(
            breakout_k=0.5,
            momentum_ma_window=2,
            breakout_weight=1.0,
            momentum_weight=0.0,
            require_bullish_breakout_close=False,
        )
    )
    portfolio_engine = PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0))

    result = run_alpha_only(df, alpha_engine, portfolio_engine)

    assert result.gross_returns.iloc[2] == pytest.approx((90.0 - 107.5) / 107.5)
