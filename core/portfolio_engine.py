"""포트폴리오 백테스트 계산 모듈.

포지션 시계열로 일별 수익률과 equity 곡선을 계산한다.
  1. position.shift(position_lag)로 실행 지연을 반영한다 (기본 lag=1).
  2. 포지션 변화량(turnover)에 비례해 거래 비용(수수료 + 슬리피지)을 차감한다.
  3. equity = initial_capital × cumprod(1 + net_return)
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class PortfolioConfig:
    """PortfolioEngine 하이퍼파라미터.

    Attributes:
        initial_capital: 초기 자본 (1.0 = 정규화).
        fee: 편도 거래 수수료율 (0.001 = 0.1%).
        slippage: 편도 슬리피지율 (0.0005 = 0.05%).
        position_lag: 신호 실행 지연(영업일). 1 = 당일 신호를 다음 영업일 수익에 적용.
        vol_cost_enabled: 변동성 기반 비용 배수 사용 여부.
        vol_cost_window: 비용 배수용 rolling 변동성 윈도우(영업일).
        vol_cost_multiplier: 비용 배수 = 1 + vol_cost_multiplier × rolling 변동성.
        vol_cost_min: 비용 배수 하한.
        vol_cost_max: 비용 배수 상한.
    """

    initial_capital: float = 1.0
    fee: float = 0.001
    slippage: float = 0.0005
    position_lag: int = 1
    vol_cost_enabled: bool = False
    vol_cost_window: int = 20
    vol_cost_multiplier: float = 1.0
    vol_cost_min: float = 0.5
    vol_cost_max: float = 3.0


@dataclass
class PortfolioBacktestResult:
    """백테스트 결과를 담는 컨테이너.

    Attributes:
        result: 날짜별 전체 계산값 DataFrame (Close, position, ..., equity).
        equity: 자산 곡선.
        net_returns: 순수익률 (gross - cost).
        gross_returns: 비용 차감 전 수익률.
        turnover: 포지션 변화 절댓값.
        cost: 거래 비용.
    """

    result: pd.DataFrame
    equity: pd.Series
    net_returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series
    cost: pd.Series


class PortfolioEngine:
    """포트폴리오 백테스트 엔진.

    실행 방법:
      - run_backtest()                   : 포지션 시계열 기반 표준 백테스트
      - run_buy_and_hold()               : 100% 포지션 고정 매수보유
      - run_backtest_from_gross_returns(): 외부에서 계산한 gross_return 기반
                                           (sequential 방식에서 사용)
    """

    REQUIRED_COLUMNS = ["Close"]

    def __init__(self, config: PortfolioConfig | None = None):
        self.config = config or PortfolioConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        """설정값이 유효하지 않으면 ValueError를 발생시킨다."""
        if self.config.fee < 0:
            raise ValueError("fee must be greater than or equal to zero")

        if self.config.slippage < 0:
            raise ValueError("slippage must be greater than or equal to zero")

        if self.config.initial_capital <= 0:
            raise ValueError("initial_capital must be greater than zero")

        if not isinstance(self.config.position_lag, int) or self.config.position_lag < 1:
            raise ValueError("position_lag must be an integer greater than or equal to 1")

        if not isinstance(self.config.vol_cost_window, int) or self.config.vol_cost_window < 1:
            raise ValueError("vol_cost_window must be a positive integer")

        if self.config.vol_cost_multiplier < 0:
            raise ValueError("vol_cost_multiplier must be greater than or equal to zero")

        if self.config.vol_cost_min <= 0 or self.config.vol_cost_max <= 0:
            raise ValueError("vol_cost_min/max must be greater than zero")

        if self.config.vol_cost_min > self.config.vol_cost_max:
            raise ValueError("vol_cost_min must be less than or equal to vol_cost_max")

    def validate_inputs(self, df: pd.DataFrame, position: pd.Series) -> None:
        """Close 열 존재, 포지션 NaN 여부, 인덱스 일치, [0, 1] 범위를 확인한다.

        Raises:
            ValueError: 조건을 하나라도 위반한 경우.
        """
        missing = [column for column in self.REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if position.isna().any():
            raise ValueError("position contains NaN values")

        if not position.index.equals(df.index):
            raise ValueError("position index must match df index")

        if not position.between(0.0, 1.0).all():
            raise ValueError("position values must be between 0.0 and 1.0")

    def calculate_asset_returns(self, df: pd.DataFrame) -> pd.Series:
        """종가 기준 일별 자산 수익률을 계산한다. 첫 날은 NaN."""
        asset_returns = df["Close"].pct_change()
        asset_returns.name = "asset_return"
        return asset_returns

    def calculate_effective_position(self, position: pd.Series) -> pd.Series:
        """신호를 position_lag일 지연시킨 실제 보유 포지션을 반환한다.

        t일 종가로 정한 포지션은 t일 수익률(t-1 → t 종가)을 얻을 수 없으므로,
        shift로 t+lag일 수익률부터 적용해 look-ahead bias를 막는다. 초기 구간은 0.
        """
        effective_position = position.shift(self.config.position_lag).fillna(0.0)
        effective_position.name = "effective_position"
        return effective_position

    def calculate_turnover(self, position: pd.Series) -> pd.Series:
        """포지션 변화 절댓값(턴오버)을 계산한다.

        첫 날은 현금에서 진입하는 거래이므로 abs(position[0])로 둔다.
        """
        turnover = position.diff().abs()
        if len(turnover) > 0:
            turnover.iloc[0] = abs(position.iloc[0])
        turnover.name = "turnover"
        return turnover

    def calculate_cost(
        self,
        turnover: pd.Series,
        asset_returns: pd.Series | None = None,
    ) -> pd.Series:
        """거래 비용 = 턴오버 × (fee + slippage) (편도 기준).

        vol_cost_enabled이고 asset_returns가 주어지면 비용에
        clip(1 + vol_cost_multiplier × rolling_std, vol_cost_min, vol_cost_max)를 곱한다.

        Returns:
            name="cost"인 Series.
        """
        base_cost = turnover * (self.config.fee + self.config.slippage)

        if not self.config.vol_cost_enabled or asset_returns is None:
            base_cost.name = "cost"
            return base_cost

        rolling_vol = asset_returns.rolling(self.config.vol_cost_window).std().fillna(0.0)
        vol_multiplier = 1.0 + self.config.vol_cost_multiplier * rolling_vol
        vol_multiplier = vol_multiplier.clip(
            lower=self.config.vol_cost_min,
            upper=self.config.vol_cost_max,
        )

        cost = base_cost * vol_multiplier
        cost.name = "cost"
        return cost

    def run_backtest(self, df: pd.DataFrame, position: pd.Series) -> PortfolioBacktestResult:
        """표준 백테스트: 지연된 포지션을 종가 수익률에 적용한다.

        gross_return = effective_position × asset_return
        net_return   = gross_return - cost
        equity       = initial_capital × cumprod(1 + net_return)

        Args:
            df: Close 열을 가진 가격 DataFrame.
            position: df와 같은 인덱스의 목표 포지션 [0, 1].

        Returns:
            PortfolioBacktestResult.
        """
        self.validate_inputs(df, position)

        asset_returns = self.calculate_asset_returns(df)
        effective_position = self.calculate_effective_position(position)
        gross_returns = effective_position * asset_returns
        gross_returns.name = "gross_return"

        turnover = self.calculate_turnover(position)
        cost = self.calculate_cost(turnover, asset_returns=asset_returns)

        net_returns = (gross_returns - cost).fillna(0.0)
        net_returns.name = "net_return"

        equity = self.config.initial_capital * (1 + net_returns).cumprod()
        equity.name = "equity"

        result = pd.DataFrame(
            {
                "Close": df["Close"],
                "position": position,
                "effective_position": effective_position,
                "asset_return": asset_returns,
                "gross_return": gross_returns,
                "turnover": turnover,
                "cost": cost,
                "net_return": net_returns,
                "equity": equity,
            },
            index=df.index,
        )

        return PortfolioBacktestResult(
            result=result,
            equity=equity,
            net_returns=net_returns,
            gross_returns=gross_returns,
            turnover=turnover,
            cost=cost,
        )

    def run_buy_and_hold(self, df: pd.DataFrame) -> PortfolioBacktestResult:
        """매매 없이 100% 포지션을 유지하는 Buy & Hold 전략."""
        position = pd.Series(1.0, index=df.index, name="position")
        return self.run_backtest(df, position)

    def run_backtest_from_gross_returns(
        self,
        df: pd.DataFrame,
        position: pd.Series,
        gross_returns: pd.Series,
    ) -> PortfolioBacktestResult:
        """외부에서 계산한 gross_return으로 백테스트한다.

        sequential 방식에서 시점별 risk_budget을 반영한 gross_return을 받는다.
        position lag는 호출측에서 이미 반영했으므로 다시 적용하지 않는다.

        Args:
            df: Close 열을 가진 가격 DataFrame.
            position: 실제 보유 포지션 [0, 1] (턴오버/비용 계산용).
            gross_returns: df와 같은 인덱스의 비용 차감 전 수익률 (NaN 불가).

        Returns:
            PortfolioBacktestResult. effective_position 열은 position과 같다.
        """
        self.validate_inputs(df, position)

        if gross_returns.isna().any():
            raise ValueError("gross_returns contains NaN values")

        if not gross_returns.index.equals(df.index):
            raise ValueError("gross_returns index must match df index")

        asset_returns = self.calculate_asset_returns(df)
        gross_returns = gross_returns.astype(float).copy()
        gross_returns.name = "gross_return"

        turnover = self.calculate_turnover(position)
        cost = self.calculate_cost(turnover, asset_returns=asset_returns)

        net_returns = (gross_returns - cost).fillna(0.0)
        net_returns.name = "net_return"

        equity = self.config.initial_capital * (1 + net_returns).cumprod()
        equity.name = "equity"

        result = pd.DataFrame(
            {
                "Close": df["Close"],
                "position": position,
                "effective_position": position,  # 이미 lag 반영됨
                "asset_return": asset_returns,
                "gross_return": gross_returns,
                "turnover": turnover,
                "cost": cost,
                "net_return": net_returns,
                "equity": equity,
            },
            index=df.index,
        )

        return PortfolioBacktestResult(
            result=result,
            equity=equity,
            net_returns=net_returns,
            gross_returns=gross_returns,
            turnover=turnover,
            cost=cost,
        )
