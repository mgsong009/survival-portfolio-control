"""
test_survival_engine.py — SurvivalEngine 단위 테스트

검증 대상: core/survival_engine.py (SurvivalEngine, SurvivalConfig)

테스트 항목:
  1. 신고점에서 drawdown이 정확히 0.0인지
  2. drawdown이 항상 0 이하(비양수)인지
  3. 신고점 갱신 시 tuw가 0으로 리셋되는지
  4. 고점 미달 연속일 수에 따라 tuw가 1씩 증가하는지
  5. fragility가 [0, 1] 범위를 벗어나지 않는지
  6. fragility_warmup_fill 설정값이 초기 구간에 적용되는지
  7. survival_score에 NaN·무한대가 포함되지 않는지
"""

import numpy as np
import pandas as pd
import pytest

from core.survival_engine import SurvivalConfig, SurvivalEngine


@pytest.fixture
def equity() -> pd.Series:
    """상승·하락·회복을 모두 포함하는 8일 equity 픽스처.

    [1.0, 1.1, 1.0, 0.9, 1.2, 1.1, 1.0, 1.3]
    - index 1: 신고점 (1.1 > 1.0)
    - index 2~3: 하락 (1.0, 0.9 — tuw 누적)
    - index 4: 신고점 회복 (1.2 > 1.1)
    - index 5~6: 재하락 (1.1, 1.0)
    - index 7: 최종 신고점 (1.3)
    """
    dates = pd.date_range("2020-01-01", periods=8)
    return pd.Series([1.0, 1.1, 1.0, 0.9, 1.2, 1.1, 1.0, 1.3], index=dates)


def test_drawdown_at_peak_zero(equity):
    """신고점(equity >= cummax)에서 drawdown이 정확히 0.0이어야 한다."""
    drawdown = SurvivalEngine().compute_drawdown(equity)
    peaks = equity >= equity.cummax()

    assert (drawdown[peaks] == 0.0).all(), "Drawdown at peaks must be zero"


def test_drawdown_nonpositive(equity):
    """drawdown은 항상 0 이하(비양수)여야 한다.

    부동소수 오차로 미세 양수가 생길 수 있으므로 clip(upper=0)으로 처리한다.
    """
    drawdown = SurvivalEngine().compute_drawdown(equity)

    assert (drawdown <= 0.0).all(), "Drawdown must always be non-positive"


def test_tuw_resets_at_peak(equity):
    """신고점 갱신 시 tuw가 0으로 리셋되어야 한다."""
    tuw = SurvivalEngine().compute_tuw(equity)

    assert tuw.iloc[1] == 0, "New peak should reset TUW"
    assert tuw.iloc[4] == 0, "Recovered new peak should reset TUW"
    assert tuw.iloc[7] == 0, "Final new peak should reset TUW"


def test_tuw_increases_underwater(equity):
    """신고점 미달 연속일 수에 따라 tuw가 1씩 증가해야 한다."""
    tuw = SurvivalEngine().compute_tuw(equity)

    assert tuw.iloc[2] == 1, "First underwater day should have TUW 1"
    assert tuw.iloc[3] == 2, "Consecutive underwater day should increase TUW"


def test_fragility_range(equity):
    """fragility는 항상 [0.0, 1.0] 범위 안에 있어야 한다."""
    returns = equity.pct_change().fillna(0.0)
    fragility = SurvivalEngine().compute_fragility(returns)

    assert fragility.between(0.0, 1.0).all(), "Fragility must stay in [0, 1]"


def test_fragility_warmup_fill(equity):
    """rolling 윈도우 미달 구간의 fragility가 fragility_warmup_fill 설정값으로 채워져야 한다.

    window=10인데 데이터가 8개이므로 초기 구간은 모두 warmup_fill=0.25로 채워진다.
    """
    returns = equity.pct_change().fillna(0.0)
    engine = SurvivalEngine(SurvivalConfig(fragility_window=10, fragility_warmup_fill=0.25))
    fragility = engine.compute_fragility(returns)

    assert fragility.iloc[0] == pytest.approx(0.25), (
        "Warmup fragility should use configured fill value"
    )


def test_survival_score_no_nan_inf(equity):
    """survival_score에 NaN 또는 무한대가 포함되지 않아야 한다.

    분모가 0에 가까울 때 eps(1e-8) 클리핑으로 0 나누기를 방지한다.
    """
    returns = equity.pct_change().fillna(0.0)
    result = SurvivalEngine().run(equity, returns)

    assert np.isfinite(result["survival_score"]).all(), "Survival score must not contain NaN or inf"
