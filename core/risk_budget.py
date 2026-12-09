"""상태별 위험 예산 매핑 모듈.

StateClassifier의 상태를 위험 예산(0~1)으로 변환한다.
final_position = alpha_position × risk_budget

기본 매핑 (settings.yaml의 risk_budget 섹션에서 재정의 가능):
  Normal 1.0 / Warning 0.6 / Defense 0.2 / Recovery 0.5
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class RiskBudgetConfig:
    """상태별 위험 예산. 값은 [0, 1] 범위이며 포지션에 그대로 곱해진다."""

    normal: float = 1.0
    warning: float = 0.6
    defense: float = 0.2
    recovery: float = 0.5


class RiskBudgetEngine:
    """상태명을 위험 예산 값으로 변환하는 엔진."""

    def __init__(self, config: RiskBudgetConfig | None = None):
        self.config = config or RiskBudgetConfig()
        self._budget_map = {
            "Normal": self.config.normal,
            "Warning": self.config.warning,
            "Defense": self.config.defense,
            "Recovery": self.config.recovery,
        }

    def get_budget(self, state: str) -> float:
        """단일 상태의 위험 예산을 반환한다.

        Raises:
            ValueError: 알 수 없는 상태명인 경우.
        """
        if state not in self._budget_map:
            raise ValueError(f"Invalid state: {state}")
        return self._budget_map[state]

    def map_series(self, states: pd.Series) -> pd.Series:
        """상태 시계열을 위험 예산 시계열(name="risk_budget")로 변환한다.

        NaN은 그대로 NaN으로 남는다.

        Raises:
            ValueError: 알 수 없는 상태 값이 있는 경우.
        """
        invalid_states = sorted(set(states.dropna()) - set(self._budget_map))
        if invalid_states:
            raise ValueError(f"Invalid states: {invalid_states}")

        risk_budget = states.map(self._budget_map)
        risk_budget.name = "risk_budget"
        return risk_budget
