import pandas as pd

from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from runtime.backtest_runner import run_cppi, run_trailing_stop


def test_cppi_position_stays_bounded():
    dates = pd.date_range("2020-01-01", periods=6)
    df = pd.DataFrame(
        {"Close": [100.0, 102.0, 101.0, 105.0, 103.0, 106.0]},
        index=dates,
    )

    result = run_cppi(
        df,
        PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0)),
        floor=0.8,
        multiplier=3.0,
        max_leverage=1.0,
    )

    assert result.result["position"].between(0.0, 1.0).all()
    assert result.equity.iloc[-1] > 0.0


def test_trailing_stop_exits_after_stop_loss():
    dates = pd.date_range("2020-01-01", periods=6)
    df = pd.DataFrame(
        {"Close": [100.0, 110.0, 95.0, 94.0, 96.0, 120.0]},
        index=dates,
    )

    result = run_trailing_stop(
        df,
        PortfolioEngine(PortfolioConfig(fee=0.0, slippage=0.0)),
        stop_loss=0.10,
        reentry_ma_window=2,
    )

    assert result.result["position"].iloc[2] == 0.0
    assert result.result["position"].iloc[-1] == 1.0
