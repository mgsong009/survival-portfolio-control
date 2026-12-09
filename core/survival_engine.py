"""포트폴리오 생존 지표 계산 모듈.

'계좌가 살아남을 수 있는 상태인가'를 4가지 지표로 수치화하고
종합 점수(survival_score)로 결합한다.

 지표            | 의미                       | 좋은 쪽
─────────────────┼────────────────────────────┼──────────────
 drawdown        | 고점 대비 현재 손실 (≤ 0)  | 0에 가까움
 tuw             | 고점 미회복 경과 영업일    | 작음
 recovery_speed  | drawdown 개선 속도         | 양수
 fragility       | 최근 손실일 비율 [0, 1]    | 0에 가까움
 survival_score  | 종합 생존 점수 (≥ 0)       | 높음
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SurvivalConfig:
    """SurvivalEngine 하이퍼파라미터.

    Attributes:
        fragility_window: fragility rolling 윈도우 (영업일).
        fragility_warmup_fill: 윈도우가 차기 전 구간의 fragility 값
            (0.5 = 중립, 0 = 낙관, 1 = 비관).
        recovery_speed_window: recovery_speed 비교 시차 (영업일).
    """

    fragility_window: int = 10
    fragility_warmup_fill: float = 0.5
    recovery_speed_window: int = 5


class SurvivalEngine:
    """생존 지표 계산 엔진.

    run()은 모든 지표를 담은 DataFrame을 반환하며, compute_* 메서드는 단독으로도 쓸 수 있다.

    사용 예:
        engine = SurvivalEngine(SurvivalConfig(fragility_window=10))
        result_df = engine.run(equity_series, net_returns_series)
    """

    def __init__(self, config: SurvivalConfig | None = None):
        self.config = config or SurvivalConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        """설정값이 유효하지 않으면 ValueError를 발생시킨다."""
        if not isinstance(self.config.fragility_window, int) or self.config.fragility_window <= 0:
            raise ValueError("fragility_window must be a positive integer")

        if (
            not isinstance(self.config.recovery_speed_window, int)
            or self.config.recovery_speed_window <= 0
        ):
            raise ValueError("recovery_speed_window must be a positive integer")

        if not 0.0 <= self.config.fragility_warmup_fill <= 1.0:
            raise ValueError("fragility_warmup_fill must be between 0.0 and 1.0")

    def compute_drawdown(self, equity: pd.Series) -> pd.Series:
        """누적 고점 대비 손실률 drawdown = equity / equity.cummax() - 1.

        NaN은 0으로 채우고, 부동소수 오차로 생기는 미세 양수는 clip(upper=0)으로 제거한다.

        Returns:
            name="drawdown"인 0 이하의 Series (-0.15 = -15%).
        """
        rolling_max = equity.cummax()
        drawdown = (equity / rolling_max - 1).fillna(0.0).clip(upper=0.0)
        drawdown.name = "drawdown"
        return drawdown

    def compute_tuw(self, equity: pd.Series) -> pd.Series:
        """Time Under Water(고점 미회복 경과 영업일)를 계산한다.

        tuw[t] = 0             if equity[t] >= 이전 고점
               = tuw[t-1] + 1  otherwise
        재귀 구조라 가독성을 위해 루프로 계산한다.

        Returns:
            name="tuw"인 int Series.
        """
        tuw = pd.Series(0, index=equity.index, dtype=int)
        if len(equity) == 0:
            tuw.name = "tuw"
            return tuw

        running_peak = equity.iloc[0]
        for i in range(1, len(equity)):
            value = equity.iloc[i]
            if value >= running_peak:
                running_peak = value
                tuw.iloc[i] = 0
            else:
                tuw.iloc[i] = tuw.iloc[i - 1] + 1

        tuw.name = "tuw"
        return tuw

    def compute_recovery_speed(self, drawdown: pd.Series) -> pd.Series:
        """회복 속도 recovery_speed[t] = drawdown[t] - drawdown[t - window].

        양수 = 회복 중, 음수 = 악화 중. 과거 값만 참조하며,
        비교 대상이 없는 초기 window 구간은 0으로 채운다.

        Returns:
            name="recovery_speed"인 Series.
        """
        window = self.config.recovery_speed_window
        recovery_speed = drawdown - drawdown.shift(window)
        recovery_speed = recovery_speed.fillna(0.0)
        recovery_speed.name = "recovery_speed"
        return recovery_speed

    def compute_fragility(self, returns: pd.Series) -> pd.Series:
        """취약성 = 최근 fragility_window일 중 수익률이 음수인 날의 비율.

        윈도우가 차기 전 구간은 fragility_warmup_fill로 채운다.

        Returns:
            name="fragility"인 [0, 1] 범위 Series (0 = 건강, 1 = 매일 손실).
        """
        fragility = (returns < 0).rolling(self.config.fragility_window).mean()
        fragility = fragility.fillna(self.config.fragility_warmup_fill)
        fragility.name = "fragility"
        return fragility

    def compute_survival_score(
        self,
        drawdown: pd.Series,
        tuw: pd.Series,
        recovery_speed: pd.Series,
        fragility: pd.Series,
    ) -> pd.Series:
        """종합 생존 점수를 계산한다.

        score = max(0, (1 - |drawdown|) × (1 + max(recovery_speed, -1))
                       / (1 + log(1 + tuw) + fragility))

        - drawdown이 깊을수록, fragility가 높을수록 점수가 낮아진다.
        - tuw는 log로 넣어 장기 횡보 페널티를 완만하게 한다 (tuw=60 → 분모 ≈ 5.1).
        - recovery_speed를 -1로 하한 클리핑해 회복 항이 음수가 되지 않게 한다.

        Returns:
            name="survival_score"인 0 이상의 Series (보통 0~1).
        """
        eps = 1e-8
        denominator = 1 + np.log1p(tuw) + fragility.fillna(0.5)
        denominator = denominator.clip(lower=eps)  # 0 나누기 방지

        score = (1 - drawdown.abs()) * (1 + recovery_speed.clip(lower=-1)) / denominator
        score = score.clip(lower=0.0)
        score.name = "survival_score"
        return score

    def run(self, equity: pd.Series, returns: pd.Series) -> pd.DataFrame:
        """모든 생존 지표를 계산한다.

        Args:
            equity: 자산 곡선 (예: PortfolioBacktestResult.equity).
            returns: 일별 순수익률 (예: PortfolioBacktestResult.net_returns).
                fragility 계산에만 쓰인다.

        Returns:
            equity와 같은 인덱스의 DataFrame
            (열: drawdown, tuw, recovery_speed, fragility, survival_score).
        """
        drawdown = self.compute_drawdown(equity)
        tuw = self.compute_tuw(equity)
        recovery_speed = self.compute_recovery_speed(drawdown)
        fragility = self.compute_fragility(returns)
        survival_score = self.compute_survival_score(
            drawdown,
            tuw,
            recovery_speed,
            fragility,
        )

        return pd.DataFrame(
            {
                "drawdown": drawdown,
                "tuw": tuw,
                "recovery_speed": recovery_speed,
                "fragility": fragility,
                "survival_score": survival_score,
            },
            index=equity.index,
        )
