"""
test_risk_budget.py — RiskBudgetEngine 단위 테스트

검증 대상: core/risk_budget.py (RiskBudgetEngine, RiskBudgetConfig)

테스트 항목:
  1. Normal 상태 → risk_budget = 1.0 (전액 투자)
  2. Warning 상태 → risk_budget = 0.6 (60% 투자)
  3. Defense 상태 → risk_budget = 0.2 (20% 투자, 강한 방어)
  4. Recovery 상태 → risk_budget = 0.5 (50% 투자, 단계적 복귀)
  5. 정의되지 않은 상태 문자열 전달 시 ValueError 발생 여부
  6. 상태 Series → 예산 Series 일괄 변환(map_series) 결과의 정확성 및 Series 이름
"""

import pandas as pd
import pytest

from core.risk_budget import RiskBudgetEngine


def test_normal_budget():
    """Normal 상태의 risk_budget은 1.0 (전액 투자)이어야 한다."""
    assert RiskBudgetEngine().get_budget("Normal") == 1.0


def test_warning_budget():
    """Warning 상태의 risk_budget은 0.6 (60% 투자)이어야 한다."""
    assert RiskBudgetEngine().get_budget("Warning") == 0.6


def test_defense_budget():
    """Defense 상태의 risk_budget은 0.2 (20% 투자)이어야 한다."""
    assert RiskBudgetEngine().get_budget("Defense") == 0.2


def test_recovery_budget():
    """Recovery 상태의 risk_budget은 0.5 (50% 투자)이어야 한다."""
    assert RiskBudgetEngine().get_budget("Recovery") == 0.5, "Recovery budget must be 0.5"


def test_invalid_state_raises():
    """정의되지 않은 상태 문자열 전달 시 즉시 ValueError가 발생해야 한다."""
    with pytest.raises(ValueError, match="Invalid state"):
        RiskBudgetEngine().get_budget("Unknown")


def test_series_mapping():
    """상태 Series를 일괄 변환했을 때 예산 값과 Series 이름이 정확해야 한다."""
    states = pd.Series(["Normal", "Warning", "Defense", "Recovery", "Normal"])
    budgets = RiskBudgetEngine().map_series(states)

    assert budgets.tolist() == [1.0, 0.6, 0.2, 0.5, 1.0], "State mapping is incorrect"
    assert budgets.name == "risk_budget"
