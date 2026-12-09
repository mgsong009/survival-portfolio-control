"""
test_portfolio_engine.py — PortfolioEngine 단위 테스트

검증 대상: core/portfolio_engine.py (PortfolioEngine, PortfolioConfig)

테스트 항목:
  1. 당일 설정 포지션이 당일 수익에 반영되지 않는지 (1영업일 지연)
  2. 포지션이 0일 때 gross_return이 항상 0인지
  3. 포지션 변경 시 거래비용(fee + slippage)이 발생하는지
  4. 포지션 변화 없을 때 거래비용이 0인지
  5. NaN 포지션 전달 시 ValueError가 즉시 발생하는지
  6. equity 시작값이 initial_capital 설정값과 동일한지
  7. run_backtest_from_gross_returns()가 외부 gross_returns를 그대로 사용하는지
"""

import pandas as pd
import pytest

from core.portfolio_engine import PortfolioConfig, PortfolioEngine


@pytest.fixture
def close_df() -> pd.DataFrame:
    """단조 상승하는 5일 종가 픽스처 (10% 복리 성장).

    Close = [100, 110, 121, 133.1, 146.41] — 매일 +10%씩 상승.
    포지션 지연·비용·수익 계산을 명확히 검증할 수 있도록 단순한 값을 사용.
    """
    dates = pd.date_range("2020-01-01", periods=5)
    return pd.DataFrame({"Close": [100.0, 110.0, 121.0, 133.1, 146.41]}, index=dates)


def test_position_lag(close_df):
    """당일 포지션은 다음 날 수익에만 반영되어야 한다 (1영업일 지연).

    index 1에서 포지션 1.0으로 진입해도 당일(index 1) 수익은 0.0이어야 하고,
    다음 날(index 2) 수익이 +10% 여야 한다.
    """
    engine = PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0))
    position = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0], index=close_df.index)
    result = engine.run_backtest(close_df, position)

    assert result.gross_returns.iloc[1] == 0.0, (
        "Current-day position must not affect same-day return"
    )
    assert result.gross_returns.iloc[2] == pytest.approx(0.1), (
        "Prior-day position should affect today's return"
    )


def test_zero_position_zero_gross_return(close_df):
    """포지션이 0이면 가격 변동과 무관하게 gross_return이 항상 0이어야 한다."""
    engine = PortfolioEngine()
    position = pd.Series(0.0, index=close_df.index)
    result = engine.run_backtest(close_df, position)

    assert (result.gross_returns.fillna(0.0) == 0.0).all(), (
        "Zero position should create zero gross return"
    )


def test_cost_on_trade(close_df):
    """포지션 변경(진입 / 축소) 시 거래비용이 양수로 발생해야 한다.

    index 1: 0 → 1.0 (전량 진입) → 비용 발생
    index 3: 1.0 → 0.5 (절반 청산) → 비용 발생
    """
    engine = PortfolioEngine()
    position = pd.Series([0.0, 1.0, 1.0, 0.5, 0.5], index=close_df.index)
    result = engine.run_backtest(close_df, position)

    assert result.cost.iloc[1] > 0.0, "Position change should create transaction cost"
    assert result.cost.iloc[3] > 0.0, "Position reduction should create transaction cost"


def test_no_cost_no_trade(close_df):
    """포지션 변화가 없으면 거래비용이 0이어야 한다."""
    engine = PortfolioEngine()
    position = pd.Series(0.0, index=close_df.index)
    result = engine.run_backtest(close_df, position)

    assert (result.cost == 0.0).all(), "Unchanged zero position should have no cost"


def test_nan_position_raises(close_df):
    """NaN 포지션이 포함된 Series를 전달하면 즉시 ValueError가 발생해야 한다.

    NaN은 '포지션 미결정' 상태이므로 백테스트에서 허용하지 않는다.
    """
    engine = PortfolioEngine()
    position = pd.Series([0.0, 1.0, None, 1.0, 1.0], index=close_df.index)

    with pytest.raises(ValueError, match="NaN"):
        engine.run_backtest(close_df, position)


def test_equity_starts_at_initial(close_df):
    """equity 첫 값이 PortfolioConfig.initial_capital과 같아야 한다."""
    engine = PortfolioEngine(PortfolioConfig(initial_capital=1.0))
    position = pd.Series(0.0, index=close_df.index)
    result = engine.run_backtest(close_df, position)

    assert result.equity.iloc[0] == pytest.approx(1.0), (
        "Initial equity should equal initial capital"
    )


def test_backtest_from_gross_returns_uses_supplied_returns(close_df):
    """run_backtest_from_gross_returns()가 외부에서 주입한 gross_returns를 그대로 사용해야 한다.

    Breakout 방식에서는 목표가→종가 수익률을 외부에서 계산해 주입하므로,
    PortfolioEngine이 해당 값을 덮어쓰지 않고 그대로 equity 계산에 반영해야 한다.
    """
    engine = PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0))
    position = pd.Series([0.0, 1.0, 0.0, 0.0, 0.0], index=close_df.index)
    gross_returns = pd.Series([0.0, 0.05, 0.0, 0.0, 0.0], index=close_df.index)

    result = engine.run_backtest_from_gross_returns(close_df, position, gross_returns)

    assert result.gross_returns.iloc[1] == pytest.approx(0.05)
    assert result.equity.iloc[1] == pytest.approx(1.05)
