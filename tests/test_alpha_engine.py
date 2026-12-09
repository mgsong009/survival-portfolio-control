"""
test_alpha_engine.py — AlphaEngine 단위 테스트

검증 대상: core/alpha_engine.py (AlphaEngine, AlphaConfig)

테스트 항목:
  1. 필수 OHLC 컬럼 누락 시 ValueError 발생 여부
  2. Breakout 신호가 전일(shift(1)) 고저 범위를 사용하는지 (look-ahead bias 방지)
  3. Momentum 신호가 1일 지연(shift(1))되어 생성되는지
  4. alpha_position이 [0, 1] 범위를 벗어나지 않는지
  5. alpha_position 값이 0.0 / 0.5 / 1.0 세 가지로만 이루어지는지
     (breakout 0or1, momentum 0or1 → 가중합 결과가 0, 0.5, 1만 가능)
  6. 가중치 합이 1.0이 아닐 때 ValueError 발생 여부
"""

import pandas as pd
import pytest

from core.alpha_engine import AlphaConfig, AlphaEngine


@pytest.fixture
def ohlcv_df() -> pd.DataFrame:
    """단조 상승하는 40영업일 OHLCV 기본 픽스처.

    Close가 100에서 139까지 1씩 증가하므로 모멘텀 신호가 항상 양성이다.
    High = Close + 1, Low = Close - 1 (고저 범위 고정 = 2.0).
    """
    dates = pd.date_range("2020-01-01", periods=40)
    close = pd.Series(range(100, 140), index=dates, dtype=float)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=dates,
    )
    return df


def test_required_columns(ohlcv_df):
    """필수 컬럼(Low) 누락 시 즉시 ValueError가 발생해야 한다.

    AlphaEngine은 Open/High/Low/Close 모두 필요하다.
    """
    engine = AlphaEngine()
    with pytest.raises(ValueError, match="Missing required"):
        engine.run(ohlcv_df.drop(columns=["Low"]))


def test_breakout_uses_prev_range(ohlcv_df):
    """Breakout 신호가 당일 범위가 아닌 전일 범위를 사용해야 한다.

    0번째 행의 High를 9999로 바꿔도 0번째 행 신호는 불변이어야 한다.
    (전일 범위를 shift(1)로 가져오므로 당일 High 변경이 당일 신호에 영향 없음)
    반면 1번째 행은 0번째 행 범위를 사용하므로 신호가 달라져야 한다.
    """
    engine = AlphaEngine()
    baseline = engine.compute_breakout_position(ohlcv_df)

    modified = ohlcv_df.copy()
    modified.iloc[0, modified.columns.get_loc("High")] = 9999.0
    changed = engine.compute_breakout_position(modified)

    assert baseline.iloc[0] == changed.iloc[0], "First row must not use same-day range"
    assert baseline.iloc[1] != changed.iloc[1], "Second row should react to prior-day range"


def test_lagged_momentum_shift():
    """Momentum 신호가 전일(shift(1))에 생성된 신호를 오늘 포지션으로 사용해야 한다.

    Close가 3일 이동평균을 돌파한 날짜(index 3)의 신호는 다음 날(index 4)에 반영되어야 한다.
    즉, position.iloc[3] == raw_signal.iloc[2] 이고
        position.iloc[4] == raw_signal.iloc[3] 이어야 한다.
    """
    dates = pd.date_range("2020-01-01", periods=6)
    df = pd.DataFrame(
        {
            "Open": [10, 10, 10, 10, 10, 10],
            "High": [11, 11, 11, 11, 11, 11],
            "Low": [9, 9, 9, 9, 9, 9],
            "Close": [10, 10, 10, 20, 20, 20],  # index 3부터 급등 → MA 돌파
        },
        index=dates,
    )
    engine = AlphaEngine(AlphaConfig(momentum_ma_window=3))
    position = engine.compute_lagged_momentum_position(df)

    ma = df["Close"].rolling(3).mean()
    raw_signal = df["Close"] > ma
    assert position.iloc[3] == float(raw_signal.iloc[2]), "Momentum must be lagged by one day"
    assert position.iloc[4] == float(raw_signal.iloc[3]), "Prior-day signal should apply today"


def test_alpha_position_range(ohlcv_df):
    """alpha_position은 항상 [0.0, 1.0] 범위 안에 있어야 한다."""
    result = AlphaEngine().run(ohlcv_df)
    assert result["alpha_position"].between(0.0, 1.0).all(), "Alpha must stay in [0, 1]"


def test_alpha_position_values(ohlcv_df):
    """50:50 가중합에서 alpha_position은 0.0 / 0.5 / 1.0 세 값 중 하나여야 한다.

    breakout(0 or 1) × 0.5 + momentum(0 or 1) × 0.5 이므로
    가능한 값은 0+0=0.0, 0.5+0=0.5, 0+0.5=0.5, 0.5+0.5=1.0 이다.
    """
    result = AlphaEngine().run(ohlcv_df)
    allowed = {0.0, 0.5, 1.0}
    assert set(result["alpha_position"].unique()).issubset(allowed), "Alpha must be 0, 0.5, or 1"


def test_weight_validation():
    """breakout_weight + momentum_weight ≠ 1.0 이면 ValueError가 발생해야 한다."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        AlphaEngine(AlphaConfig(breakout_weight=0.7, momentum_weight=0.7))
