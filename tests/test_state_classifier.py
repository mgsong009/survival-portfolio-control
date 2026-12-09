"""
test_state_classifier.py — StateClassifier 단위 테스트

검증 대상: core/state_classifier.py (StateClassifier, StateThresholdConfig)

테스트 항목:
  1. drawdown ≤ -15% → Defense (조건 A: 심각한 손실)
  2. tuw ≥ 60일 → Defense (조건 B: 3개월 이상 신고점 미달)
  3. drawdown ≤ -6% AND fragility ≥ 70% → Defense (조건 C: 복합 위험)
  4. Defense 상태에서 recovery_speed > 0 시 Recovery 전환
  5. Recovery가 Defense보다 우선 판정되는지 (우선순위 검증)
  6. fragility가 높아도 drawdown 개선으로 Recovery 진입 가능한지
  7. fragility ≥ 60% → Warning (조건 C)
  8. 모든 조건 미충족 → Normal
  9. classify_series()가 이전 상태(prev_state)를 다음 시점에 전파하는지
"""

import pandas as pd

from core.state_classifier import StateClassifier, StateThresholdConfig


def test_defense_by_dd():
    """drawdown이 -15% 임계값에 닿으면 Defense로 분류되어야 한다."""
    state = StateClassifier().classify_one(-0.15, 0, 0.0, 0.0, "Normal")
    assert state == "Defense", "DD at defense threshold should classify as Defense"


def test_defense_by_tuw():
    """tuw가 60영업일 임계값에 닿으면 Defense로 분류되어야 한다."""
    state = StateClassifier().classify_one(0.0, 60, 0.0, 0.0, "Normal")
    assert state == "Defense", "TUW at defense threshold should classify as Defense"


def test_defense_combined():
    """drawdown ≤ -6% AND fragility ≥ 70% 복합 조건이 충족되면 Defense여야 한다."""
    state = StateClassifier().classify_one(-0.06, 0, 0.0, 0.7, "Normal")
    assert state == "Defense", "Fragile drawdown condition should classify as Defense"


def test_recovery_after_defense():
    """이전 상태 Defense에서 recovery_speed > 0이면 Recovery로 전환되어야 한다."""
    state = StateClassifier().classify_one(-0.08, 3, 0.01, 0.5, "Defense")
    assert state == "Recovery", "Improving Defense state should classify as Recovery"


def test_recovery_priority_over_defense():
    """Recovery 조건과 Defense 조건이 동시 충족될 때 Recovery가 먼저 판정되어야 한다.

    판정 우선순위: Recovery → Defense → Warning → Normal.
    """
    state = StateClassifier().classify_one(-0.08, 3, 0.01, 0.5, "Defense")
    assert state == "Recovery", "Recovery must have priority over Defense"


def test_recovery_when_drawdown_has_clearly_improved():
    """fragility가 높아도 drawdown이 Defense 임계의 70% 미만이면 Recovery 가능해야 한다.

    defense_dd=-0.15이면 0.7 배 기준 = -0.105.
    dd=-0.08은 -0.105보다 크므로 (손실이 더 적으므로) Recovery 진입 가능.
    """
    state = StateClassifier().classify_one(-0.08, 3, 0.01, 0.9, "Defense")
    assert state == "Recovery", (
        "Improved drawdown should allow Recovery even when fragility remains high"
    )


def test_warning_by_fg():
    """fragility가 60% 임계값에 닿으면 Warning으로 분류되어야 한다."""
    state = StateClassifier().classify_one(0.0, 0, 0.0, 0.6, "Normal")
    assert state == "Warning", "FG at warning threshold should classify as Warning"


def test_normal_no_conditions():
    """모든 경보 조건이 미충족이면 Normal로 분류되어야 한다."""
    state = StateClassifier().classify_one(0.0, 0, 0.0, 0.2, "Normal")
    assert state == "Normal", "No conditions should classify as Normal"


def test_prev_state_propagation():
    """classify_series()가 이전 시점 상태를 다음 시점 판정에 올바르게 전달하는지 검증한다.

    기대 전이: Normal(index 0) → Defense(index 1, dd=-0.16) → Recovery(index 2, rs=0.02 > 0)
    Recovery는 prev_state=Defense일 때만 진입 가능하므로 순차 전파가 핵심이다.
    """
    idx = pd.date_range("2020-01-01", periods=3)
    drawdown = pd.Series([0.0, -0.16, -0.05], index=idx)
    tuw = pd.Series([0, 1, 2], index=idx)
    recovery_speed = pd.Series([0.0, -0.01, 0.02], index=idx)
    fragility = pd.Series([0.2, 0.4, 0.3], index=idx)

    states = StateClassifier().classify_series(drawdown, tuw, recovery_speed, fragility)

    assert states.tolist() == ["Normal", "Defense", "Recovery"], (
        "Series classification must propagate prev_state"
    )


def test_defense_exits_to_warning_when_market_tuw_has_recovered():
    """Defense can de-escalate when market TUW clears even without positive recovery speed."""
    classifier = StateClassifier(
        StateThresholdConfig(
            defense_dd=-0.15,
            defense_tuw=60,
            defense_exit_tuw=30,
        )
    )

    state = classifier.classify_one(
        dd=-0.08,
        tuw=10,
        rs=0.0,
        fg=0.2,
        prev_state="Defense",
    )

    assert state == "Warning"
