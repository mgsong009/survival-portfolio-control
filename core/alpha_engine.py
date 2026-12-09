"""Alpha 신호 생성 모듈.

두 신호를 가중 합산해 [0, 1] 범위의 alpha_position을 만든다.
  1. Breakout : 당일 시가 기준 변동성 돌파 여부
  2. Momentum : 이동평균 대비 종가 위치 (1일 지연)
0 = 현금 100%, 1 = 전액 매수.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class AlphaConfig:
    """AlphaEngine 하이퍼파라미터.

    Attributes:
        breakout_k: 전일 고-저 범위에 곱하는 계수. 클수록 돌파 기준이 높아진다.
        momentum_ma_window: 모멘텀 이동평균 기간 (영업일).
        breakout_weight: alpha_position에서 breakout 비중.
        momentum_weight: alpha_position에서 momentum 비중. 두 비중의 합은 1.0이어야 한다.
        require_bullish_breakout_close: True이면 양봉(Close >= Open)인 날만 breakout
            수익을 인정한다. 당일 종가는 진입 시점에 알 수 없으므로 미래 정보를 쓰는
            조건이다. 기본값은 False이며, 비교용 ablation에서만 켠다.
    """

    breakout_k: float = 0.5
    momentum_ma_window: int = 20
    breakout_weight: float = 0.5
    momentum_weight: float = 0.5
    require_bullish_breakout_close: bool = False


class AlphaEngine:
    """Alpha 신호 계산 엔진.

    run()은 breakout_position, lagged_momentum_position, alpha_position
    3개 열을 담은 DataFrame을 반환한다.

    사용 예:
        engine = AlphaEngine(AlphaConfig(breakout_k=0.5))
        result = engine.run(df)   # df는 Open/High/Low/Close 열 필요
        position = result["alpha_position"]
    """

    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close"]

    def __init__(self, config: AlphaConfig | None = None):
        self.config = config or AlphaConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        """설정값이 유효하지 않으면 ValueError를 발생시킨다."""
        total_weight = self.config.breakout_weight + self.config.momentum_weight
        if abs(total_weight - 1.0) > 1e-12:
            raise ValueError("breakout_weight and momentum_weight must sum to 1.0")

        weights = [self.config.breakout_weight, self.config.momentum_weight]
        if any(weight < 0.0 or weight > 1.0 for weight in weights):
            raise ValueError("Alpha weights must be between 0.0 and 1.0")

        if self.config.breakout_k <= 0:
            raise ValueError("breakout_k must be greater than zero")

        if (
            not isinstance(self.config.momentum_ma_window, int)
            or self.config.momentum_ma_window <= 0
        ):
            raise ValueError("momentum_ma_window must be a positive integer")

    def validate_ohlcv(self, df: pd.DataFrame) -> None:
        """필수 OHLC 열과 최소 데이터 길이(momentum_ma_window)를 확인한다.

        Raises:
            ValueError: 열이 누락됐거나 데이터가 너무 짧은 경우.
        """
        missing = [column for column in self.REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required OHLC columns: {missing}")

        if len(df) < self.config.momentum_ma_window:
            raise ValueError(
                "Data length must be at least momentum_ma_window "
                f"({self.config.momentum_ma_window})"
            )

    def compute_breakout_position(self, df: pd.DataFrame) -> pd.Series:
        """변동성 돌파 신호(0 또는 1)를 계산한다.

        당일 고가가 target = Open + breakout_k × 전일 고저범위 이상이면 1.
        target에 도달하면 당일 종가까지 보유한다고 가정하며, 진입가 기준 수익은
        runtime.backtest_runner._calculate_alpha_signal_returns에서 계산한다.

        Returns:
            name="breakout_position"인 float Series. 첫 날(전일 범위 없음)은 0.
        """
        # 전일 범위만 사용(shift(1))하므로 target은 당일 장 시작 시점에 이미 알 수 있다.
        prev_range = (df["High"] - df["Low"]).shift(1)
        target = df["Open"] + self.config.breakout_k * prev_range
        position = (df["High"] >= target).fillna(False).astype(float)
        position.name = "breakout_position"
        return position

    def compute_lagged_momentum_position(self, df: pd.DataFrame) -> pd.Series:
        """지연 모멘텀 신호(0 또는 1)를 계산한다.

        전일 종가가 이동평균 위에 있었으면 오늘 1, 아니면 0.

        Returns:
            name="lagged_momentum_position"인 float Series.
        """
        ma = df["Close"].rolling(self.config.momentum_ma_window).mean()
        raw_signal = df["Close"] > ma
        # 당일 종가로 만든 신호는 장 마감 후에야 알 수 있으므로 1일 지연(look-ahead 방지).
        position = raw_signal.shift(1).fillna(False).astype(float)
        position.name = "lagged_momentum_position"
        return position

    def combine_positions(
        self,
        breakout_position: pd.Series,
        lagged_momentum_position: pd.Series,
    ) -> pd.Series:
        """두 신호를 가중 합산하고 [0, 1]로 클리핑해 alpha_position을 만든다.

        alpha_position = breakout_weight × breakout + momentum_weight × momentum
        """
        alpha_position = (
            self.config.breakout_weight * breakout_position
            + self.config.momentum_weight * lagged_momentum_position
        ).clip(0.0, 1.0)
        alpha_position.name = "alpha_position"
        return alpha_position

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Alpha 신호 전체를 계산한다.

        Args:
            df: Open/High/Low/Close 열을 가진 일별 OHLC DataFrame.

        Returns:
            df와 같은 인덱스의 DataFrame:
              - breakout_position        : 변동성 돌파 신호 (0 또는 1)
              - lagged_momentum_position : 지연 모멘텀 신호 (0 또는 1)
              - alpha_position           : 최종 합성 포지션 [0, 1]
        """
        self.validate_ohlcv(df)
        breakout_position = self.compute_breakout_position(df)
        lagged_momentum_position = self.compute_lagged_momentum_position(df)
        alpha_position = self.combine_positions(
            breakout_position,
            lagged_momentum_position,
        )

        return pd.DataFrame(
            {
                "breakout_position": breakout_position,
                "lagged_momentum_position": lagged_momentum_position,
                "alpha_position": alpha_position,
            },
            index=df.index,
        )
