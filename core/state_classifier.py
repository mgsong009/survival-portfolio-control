"""포트폴리오 상태 분류 모듈.

생존 지표(drawdown, tuw, recovery_speed, fragility)로 포트폴리오를
4가지 상태로 분류한다. 상태별 위험 예산은 RiskBudgetEngine이 정한다.

 상태      | 의미                        | 기본 Risk Budget
───────────┼─────────────────────────────┼─────────────────
 Normal    | 지표 모두 양호               | 1.0
 Warning   | 위험 지표 일부 악화          | 0.6
 Defense   | 심각한 손실 또는 장기 횡보   | 0.2
 Recovery  | Warning/Defense 이후 회복 중 | 0.5

판정 우선순위: Recovery → Defense 탈출(→ Warning) → Defense → Warning → Normal
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class StateThresholdConfig:
    """StateClassifier 판정 임계값 (config/settings.yaml의 state_threshold 섹션).

    Defense (하나 이상 충족):
      dd ≤ defense_dd, tuw ≥ defense_tuw,
      또는 dd ≤ defense_fragile_dd 이면서 fg ≥ defense_fg
    Warning (하나 이상 충족):
      defense_dd < dd ≤ warning_dd, warning_tuw ≤ tuw < defense_tuw, 또는 fg ≥ warning_fg
    Recovery (모두 충족):
      이전 상태가 Warning/Defense, rs > 0, 그리고
      fg < recovery_fg 또는 dd > defense_dd × recovery_dd_ratio
      (예: -0.15 × 0.7 = -0.105 → dd가 -10.5%보다 얕으면 충족)
    Defense 탈출 (이전 상태가 Defense이고 Recovery가 아닐 때 → Warning):
      연속 Defense 일수 ≥ max_defense_days,
      또는 tuw < defense_exit_tuw 이면서 dd > defense_dd

    Attributes:
        defense_dd: Defense drawdown 임계값 (-0.15 = -15%).
        defense_tuw: Defense TUW 임계값 (영업일).
        defense_fragile_dd: Defense 복합 조건의 drawdown 임계값.
        defense_fg: Defense 복합 조건의 fragility 임계값.
        warning_dd: Warning drawdown 임계값.
        warning_tuw: Warning TUW 임계값 (영업일).
        warning_fg: Warning fragility 임계값.
        recovery_fg: Recovery 조건의 fragility 상한.
        recovery_dd_ratio: Recovery 조건에서 defense_dd에 곱하는 계수.
        defense_exit_tuw: Defense 탈출 조건의 TUW 상한 (영업일).
        max_defense_days: Defense를 강제로 탈출시키는 연속 일수.
    """

    defense_dd: float = -0.15
    defense_tuw: int = 60
    defense_fragile_dd: float = -0.06
    defense_fg: float = 0.7
    warning_dd: float = -0.05
    warning_tuw: int = 30
    warning_fg: float = 0.6
    recovery_fg: float = 0.7
    recovery_dd_ratio: float = 0.7
    defense_exit_tuw: int = 30
    max_defense_days: int = 120


class StateClassifier:
    """포트폴리오 상태 분류 엔진.

    - classify_one()   : 단일 시점 분류 (이전 상태 필요)
    - classify_series(): 시계열 순차 분류

    각 시점의 상태가 이전 상태(와 연속 Defense 일수)에 의존하므로
    벡터 연산 대신 루프로 처리한다.
    """

    VALID_STATES = ["Normal", "Warning", "Defense", "Recovery"]

    def __init__(self, config: StateThresholdConfig | None = None):
        self.config = config or StateThresholdConfig()

    def classify_one(
        self,
        dd: float,
        tuw: int,
        rs: float,
        fg: float,
        prev_state: str,
        defense_days: int = 0,
    ) -> str:
        """단일 시점의 포트폴리오 상태를 분류한다.

        판정 규칙은 StateThresholdConfig 참고. NaN 입력은 0(위험 없음)으로 간주한다.

        Args:
            dd: 현재 drawdown (0 이하, -0.12 = -12%).
            tuw: Time Under Water (영업일).
            rs: recovery_speed (양수 = 회복, 음수 = 악화).
            fg: fragility (0 = 건강, 1 = 취약).
            prev_state: 직전 시점의 상태.
            defense_days: 직전 시점까지 연속된 Defense 일수.

        Returns:
            "Normal" | "Warning" | "Defense" | "Recovery".

        Raises:
            ValueError: prev_state가 유효한 상태가 아닌 경우.
        """
        if prev_state not in self.VALID_STATES:
            raise ValueError(f"Invalid previous state: {prev_state}")

        # warmup 구간의 NaN은 '위험 없음' 기본값으로 대체
        dd = self._clean_float(dd, default=0.0)
        tuw = self._clean_int(tuw, default=0)
        rs = self._clean_float(rs, default=0.0)
        fg = self._clean_float(fg, default=0.0)
        defense_days = self._clean_int(defense_days, default=0)

        # 1) Recovery: Warning/Defense에서만 진입 (Normal/Recovery에서 재진입하면
        #    상태가 과도하게 흔들리므로 제외), drawdown이 개선 중이어야 한다.
        if (
            prev_state in ["Warning", "Defense"]
            and rs > 0
            and (
                fg < self.config.recovery_fg
                or dd > self.config.defense_dd * self.config.recovery_dd_ratio
            )
        ):
            return "Recovery"

        # 2) Defense 탈출: 너무 오래 머물렀거나, 손실·횡보가 Defense 수준 아래로
        #    내려오면 Warning으로 한 단계 완화한다.
        if prev_state == "Defense" and (
            defense_days >= self.config.max_defense_days
            or (tuw < self.config.defense_exit_tuw and dd > self.config.defense_dd)
        ):
            return "Warning"

        # 3) Defense: 심각한 손실, 장기 횡보, 또는 중간 손실 + 높은 취약성
        if (
            dd <= self.config.defense_dd
            or tuw >= self.config.defense_tuw
            or (dd <= self.config.defense_fragile_dd and fg >= self.config.defense_fg)
        ):
            return "Defense"

        # 4) Warning: 중간 손실, 중기 횡보, 또는 높은 취약성
        if (
            self.config.defense_dd < dd <= self.config.warning_dd
            or self.config.warning_tuw <= tuw < self.config.defense_tuw
            or fg >= self.config.warning_fg
        ):
            return "Warning"

        return "Normal"

    def classify_series(
        self,
        drawdown: pd.Series,
        tuw: pd.Series,
        recovery_speed: pd.Series,
        fragility: pd.Series,
    ) -> pd.Series:
        """미리 계산된 생존 지표 시계열 전체를 순차 분류한다.

        매 시점의 상태와 연속 Defense 일수를 다음 시점의 classify_one()에 넘긴다.
        입력 중 하나라도 NaN인 시점은 "Normal"로 둔다.
        (sequential 백테스트는 이 메서드 대신 classify_one()을 매 시점 호출한다.)

        Args:
            drawdown, tuw, recovery_speed, fragility: 인덱스가 같은 지표 Series.

        Returns:
            name="state"인 상태 문자열 Series.

        Raises:
            ValueError: 입력 인덱스가 서로 다른 경우.
        """
        self._validate_matching_index(drawdown, tuw, recovery_speed, fragility)

        states = []
        prev_state = "Normal"
        defense_days = 0

        for index in drawdown.index:
            if (
                pd.isna(drawdown.loc[index])
                or pd.isna(tuw.loc[index])
                or pd.isna(recovery_speed.loc[index])
                or pd.isna(fragility.loc[index])
            ):
                state = "Normal"
            else:
                state = self.classify_one(
                    dd=drawdown.loc[index],
                    tuw=tuw.loc[index],
                    rs=recovery_speed.loc[index],
                    fg=fragility.loc[index],
                    prev_state=prev_state,
                    defense_days=defense_days,
                )

            if state == "Defense":
                defense_days += 1
            else:
                defense_days = 0

            states.append(state)
            prev_state = state

        return pd.Series(states, index=drawdown.index, name="state")

    def _validate_matching_index(self, *series_list: pd.Series) -> None:
        """모든 입력 Series의 인덱스가 같지 않으면 ValueError를 발생시킨다."""
        if not series_list:
            return

        first_index = series_list[0].index
        for series in series_list[1:]:
            if not series.index.equals(first_index):
                raise ValueError("All input Series must have matching indexes")

    def _clean_float(self, value: float, default: float) -> float:
        """NaN이면 default, 아니면 float(value)를 반환한다."""
        if pd.isna(value):
            return default
        return float(value)

    def _clean_int(self, value: int, default: int) -> int:
        """NaN이면 default, 아니면 int(value)를 반환한다."""
        if pd.isna(value):
            return default
        return int(value)
