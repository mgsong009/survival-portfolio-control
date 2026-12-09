"""
backtest_runner.py — 전략별 백테스트 실행 모듈

비교 실험에 사용되는 기준선 전략과 Alpha 기반 전략을 각각 실행하는 함수를 제공한다.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
전략별 비교표

 전략                 | 위험 관리 방식          | Alpha 사용 | Sequential
──────────────────────┼─────────────────────────┼────────────┼──────────
 Buy & Hold           | 없음 (포지션 고정)      | ✗          | -
 Trend Filter         | 이동평균 필터           | ✗          | -
 Vol Target           | 변동성 타깃팅           | ✗          | -
 CPPI                 | 고정 floor 대비 cushion | ✗          | ✓
 Trailing Stop        | 고점 대비 손절          | ✗          | -
 Fixed Rebalance      | 고정 비중(현금 포함)    | ✗          | -
 Alpha only           | 없음                    | ✓          | ✗
 DD Rule              | drawdown 임계값 기반    | ✓          | ✓
 Survival System      | 4-상태 기반 동적 제어   | ✓          | ✓  ← 핵심
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

공식 Survival System 실행 경로는 run_survival_system_sequential() 이다.
매 시점 t 에서 t-1 까지의 정보만으로 상태를 판정하므로 look-ahead bias 가 없다.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.alpha_engine import AlphaEngine
from core.portfolio_engine import PortfolioBacktestResult, PortfolioEngine
from core.risk_budget import RiskBudgetEngine
from core.state_classifier import StateClassifier
from core.survival_engine import SurvivalEngine


@dataclass
class SurvivalBacktestResult:
    """Survival System 백테스트의 전체 결과를 담는 컨테이너.

    Attributes:
        portfolio      : PortfolioEngine 결과 (equity, net_returns, result DataFrame 포함).
        survival_vars  : 날짜별 생존 지표 DataFrame
                         (열: market_drawdown, market_tuw, market_recovery_speed,
                         portfolio_drawdown, portfolio_tuw, portfolio_recovery_speed,
                         fragility, survival_score).
        states         : 날짜별 포트폴리오 상태 Series
                         (값: "Normal" / "Warning" / "Defense" / "Recovery").
        risk_budget    : 날짜별 위험 예산 Series (0.0 ~ 1.0).
        alpha_position : 위험 조정 전 Alpha 신호 포지션 (0.0 ~ 1.0).
        final_position : risk_budget 적용 후 최종 포지션 (0.0 ~ 1.0).

    연결 관계:
        final_position = alpha_position × risk_budget (각 날짜별 원소곱)
        portfolio.equity 는 final_position 으로 실행한 결과다.
    """

    portfolio: PortfolioBacktestResult
    survival_vars: pd.DataFrame
    states: pd.Series
    risk_budget: pd.Series
    alpha_position: pd.Series
    final_position: pd.Series


def _cost_multiplier_series(
    portfolio_engine: PortfolioEngine,
    asset_returns: pd.Series,
) -> pd.Series:
    """PortfolioEngine 과 동일한 변동성 연동 비용 배수를 날짜별로 계산한다.

    vol_cost_enabled 가 꺼져 있으면 모든 날짜에 1.0 을 반환한다.
    수동 루프 전략(CPPI, DD Rule, Survival System)이 엔진과 같은 비용 모델을 쓰도록 한다.
    """
    cfg = portfolio_engine.config
    if not cfg.vol_cost_enabled:
        return pd.Series(1.0, index=asset_returns.index)

    rolling_vol = asset_returns.rolling(cfg.vol_cost_window).std().fillna(0.0)
    return (1.0 + cfg.vol_cost_multiplier * rolling_vol).clip(
        lower=cfg.vol_cost_min,
        upper=cfg.vol_cost_max,
    )


def _turnover_cost(
    portfolio_engine: PortfolioEngine,
    turnover: float,
    cost_multiplier: float = 1.0,
) -> float:
    """거래 비용 = turnover × (fee + slippage) × cost_multiplier."""
    return float(
        turnover
        * (portfolio_engine.config.fee + portfolio_engine.config.slippage)
        * cost_multiplier
    )


# ─────────────────────────────────────────────────────────────────────────────
# 전략 1: Buy & Hold — 기준선 (baseline)
# ─────────────────────────────────────────────────────────────────────────────


def run_buy_and_hold(
    df: pd.DataFrame,
    portfolio_engine: PortfolioEngine,
) -> PortfolioBacktestResult:
    """포지션 100% 고정 매수보유 전략 (비교 기준선).

    모든 거래일에 position = 1.0 이며, 비용은 첫 진입 시 1회(fee + slippage)만 발생한다.

    Returns:
        PortfolioBacktestResult
    """
    return portfolio_engine.run_buy_and_hold(df)


# ─────────────────────────────────────────────────────────────────────────────
# 추가 Baselines: Trend Filter / Vol Target / Fixed Rebalance / CPPI / Trailing Stop
# ─────────────────────────────────────────────────────────────────────────────


def run_trend_filter(
    df: pd.DataFrame,
    portfolio_engine: PortfolioEngine,
    ma_window: int = 50,
) -> PortfolioBacktestResult:
    """이동평균 추세 필터 베이스라인.

    Close 가 ma_window 이동평균 위면 1, 아니면 0. 실행은 PortfolioEngine 의
    position_lag 로 1일 지연된다.

    Args:
        ma_window: 이동평균 기간(영업일).

    Returns:
        PortfolioBacktestResult
    """
    ma = df["Close"].rolling(ma_window).mean()
    position = (df["Close"] > ma).astype(float).fillna(0.0)
    position.name = "trend_filter_position"
    return portfolio_engine.run_backtest(df, position)


def run_volatility_targeting(
    df: pd.DataFrame,
    portfolio_engine: PortfolioEngine,
    target_vol: float = 0.10,
    vol_window: int = 20,
    annualization_factor: int = 252,
    max_leverage: float = 1.0,
) -> PortfolioBacktestResult:
    """변동성 타깃팅 베이스라인.

    position = clip(target_vol / 연율화 rolling_vol, 0, max_leverage).
    rolling_vol 이 0 이거나 계산 불가한 초기 구간은 포지션 0 으로 둔다.

    Args:
        target_vol: 목표 연 변동성.
        vol_window: rolling 표준편차 기간(영업일).
        annualization_factor: 연율화 계수.
        max_leverage: 포지션 상한.

    Returns:
        PortfolioBacktestResult
    """
    returns = df["Close"].pct_change()
    rolling_vol = returns.rolling(vol_window).std() * (annualization_factor**0.5)

    raw_position = (target_vol / rolling_vol).replace([float("inf"), -float("inf")], 0.0)
    position = raw_position.clip(lower=0.0, upper=max_leverage).fillna(0.0)
    position.name = "vol_target_position"
    return portfolio_engine.run_backtest(df, position)


def run_fixed_rebalance(
    df: pd.DataFrame,
    portfolio_engine: PortfolioEngine,
    fixed_weight: float = 0.6,
) -> PortfolioBacktestResult:
    """고정 비중 베이스라인 (단일 자산 + 현금).

    항상 fixed_weight 만큼 투자하고 나머지는 현금으로 유지한다.

    Raises:
        ValueError: fixed_weight 가 [0, 1] 범위를 벗어날 때.
    """
    if fixed_weight < 0.0 or fixed_weight > 1.0:
        raise ValueError("fixed_weight must be between 0 and 1")

    position = pd.Series(float(fixed_weight), index=df.index, name="fixed_rebalance_position")
    return portfolio_engine.run_backtest(df, position)


def run_cppi(
    df: pd.DataFrame,
    portfolio_engine: PortfolioEngine,
    floor: float = 0.8,
    multiplier: float = 3.0,
    max_leverage: float = 1.0,
) -> PortfolioBacktestResult:
    """CPPI 베이스라인: 고정 자본 floor 대비 cushion 에 비례해 노출을 정한다.

    매 시점 직전까지의 equity 로 포지션을 정하는 순차 루프로 계산한다.
        cushion  = max(equity - initial_capital × floor, 0) / equity
        position = clip(multiplier × cushion, 0, max_leverage)
    비용은 PortfolioEngine 과 같은 모델(_turnover_cost)을 사용한다.

    Raises:
        ValueError: floor, multiplier, max_leverage 가 허용 범위를 벗어날 때.
    """
    if floor < 0.0 or floor >= 1.0:
        raise ValueError("floor must be between 0.0 and 1.0")
    if multiplier <= 0.0:
        raise ValueError("multiplier must be greater than 0.0")
    if max_leverage <= 0.0:
        raise ValueError("max_leverage must be greater than 0.0")

    asset_returns = portfolio_engine.calculate_asset_returns(df).fillna(0.0)
    cost_multipliers = _cost_multiplier_series(portfolio_engine, asset_returns)
    positions = []
    gross_returns = []
    turnovers = []
    costs = []
    net_returns = []
    equities = []

    current_equity = portfolio_engine.config.initial_capital
    floor_value = portfolio_engine.config.initial_capital * floor
    prev_position = 0.0

    for index in df.index:
        cushion = max(current_equity - floor_value, 0.0) / current_equity
        position = min(max(multiplier * cushion, 0.0), max_leverage)
        gross_return = float(position * asset_returns.loc[index])
        turnover = abs(position - prev_position)
        cost = _turnover_cost(portfolio_engine, turnover, float(cost_multipliers.loc[index]))
        net_return = gross_return - cost
        current_equity *= 1 + net_return

        positions.append(position)
        gross_returns.append(gross_return)
        turnovers.append(turnover)
        costs.append(cost)
        net_returns.append(net_return)
        equities.append(current_equity)
        prev_position = position

    position = pd.Series(positions, index=df.index, name="cppi_position")
    gross_return = pd.Series(gross_returns, index=df.index, name="gross_return")
    turnover = pd.Series(turnovers, index=df.index, name="turnover")
    cost = pd.Series(costs, index=df.index, name="cost")
    net_return = pd.Series(net_returns, index=df.index, name="net_return")
    equity = pd.Series(equities, index=df.index, name="equity")
    result = pd.DataFrame(
        {
            "Close": df["Close"],
            "position": position,
            "effective_position": position,
            "asset_return": asset_returns,
            "gross_return": gross_return,
            "turnover": turnover,
            "cost": cost,
            "net_return": net_return,
            "equity": equity,
        },
        index=df.index,
    )
    return PortfolioBacktestResult(result, equity, net_return, gross_return, turnover, cost)


def run_trailing_stop(
    df: pd.DataFrame,
    portfolio_engine: PortfolioEngine,
    stop_loss: float = 0.10,
    reentry_ma_window: int = 20,
) -> PortfolioBacktestResult:
    """Trailing stop 베이스라인 (이동평균 재진입).

    종가가 누적 고점 대비 stop_loss 이상 하락하면 청산하고, 이후 종가가
    reentry_ma_window 이동평균 이상으로 회복하면 재진입한다.
    실행은 PortfolioEngine 의 position_lag 로 1일 지연된다.

    Raises:
        ValueError: stop_loss 가 (0, 1) 밖이거나 reentry_ma_window 가 양수가 아닐 때.
    """
    if stop_loss <= 0.0 or stop_loss >= 1.0:
        raise ValueError("stop_loss must be between 0.0 and 1.0")
    if reentry_ma_window <= 0:
        raise ValueError("reentry_ma_window must be positive")

    close = df["Close"]
    running_peak = close.cummax()
    trailing_dd = close / running_peak - 1.0
    reentry_ma = close.rolling(reentry_ma_window).mean()

    in_market = True
    positions = []
    for index in df.index:
        if in_market and trailing_dd.loc[index] <= -stop_loss:
            in_market = False
        elif not in_market and close.loc[index] >= reentry_ma.loc[index]:
            in_market = True
        positions.append(1.0 if in_market else 0.0)

    position = pd.Series(positions, index=df.index, name="trailing_stop_position")
    return portfolio_engine.run_backtest(df, position)


# ─────────────────────────────────────────────────────────────────────────────
# 전략 2: Alpha Only — 위험 관리 없는 순수 Alpha
# ─────────────────────────────────────────────────────────────────────────────


def run_alpha_only(
    df: pd.DataFrame,
    alpha_engine: AlphaEngine,
    portfolio_engine: PortfolioEngine,
) -> PortfolioBacktestResult:
    """위험 예산 없이 Alpha 신호만 사용하는 전략 (risk_budget = 1.0 고정).

    수익률은 _calculate_alpha_signal_returns() 의 breakout(target-to-close) +
    momentum(close-to-close) 성분으로 계산한다.

    Returns:
        PortfolioBacktestResult
    """
    alpha_result = alpha_engine.run(df)
    return _run_alpha_component_backtest(df, alpha_engine, portfolio_engine, alpha_result)


# ─────────────────────────────────────────────────────────────────────────────
# 전략 3: DD Rule — 단순 drawdown 임계값 기반 위험 제어
# ─────────────────────────────────────────────────────────────────────────────


def run_drawdown_rule(
    df: pd.DataFrame,
    alpha_engine: AlphaEngine,
    portfolio_engine: PortfolioEngine,
    survival_engine: SurvivalEngine,
) -> PortfolioBacktestResult:
    """포트폴리오 drawdown 임계값만으로 위험 예산을 정하는 비교 전략.

    매 시점 직전까지의 누적 equity 로 drawdown 을 계산하는 순차 루프이므로
    look-ahead bias 가 없다.

    위험 예산 결정 규칙 (3단계):
        drawdown ≤ -10%  →  risk_budget = 0.2  (강한 방어)
        drawdown ≤ -3%   →  risk_budget = 0.6  (경계)
        그 외             →  risk_budget = 1.0  (정상)

    Survival System과의 차이:
        - 상태 메모리(prev_state) 없음 — 현재 drawdown만으로 판단
        - TUW, fragility, recovery_speed 미사용
        - Recovery 개념 없음 (손실 줄면 즉시 normal로 복귀)

    Note:
        survival_engine 은 다른 전략과 인터페이스를 맞추기 위한 인자이며 사용하지 않는다.
    """
    alpha_result = alpha_engine.run(df)
    alpha_signal_returns = _calculate_alpha_signal_returns(df, alpha_engine, alpha_result)
    asset_returns = portfolio_engine.calculate_asset_returns(df)
    cost_multipliers = _cost_multiplier_series(portfolio_engine, asset_returns)

    positions = []
    gross_returns = []
    turnovers = []
    costs = []
    net_returns = []
    equities = []

    current_equity = portfolio_engine.config.initial_capital
    running_peak = current_equity  # 누적 고점 추적 (drawdown 계산용)
    prev_position = 0.0  # 직전 포지션 (turnover 계산용)

    for index in df.index:
        # ── 현재 drawdown 계산 ─────────────────────────────────────────
        # running_peak에 대한 현재 equity의 하락률 (0 이하)
        drawdown = min(current_equity / running_peak - 1, 0.0)

        # ── 3단계 drawdown 규칙으로 risk_budget 결정 ───────────────────
        if drawdown <= -0.10:
            risk_budget = 0.2  # 고점 대비 -10% 이상 하락 → 강한 방어
        elif drawdown <= -0.03:
            risk_budget = 0.6  # 고점 대비 -3% ~ -10% → 경계
        else:
            risk_budget = 1.0  # 소폭 하락 또는 신고점 → 정상

        # ── 포지션 및 수익 계산 ────────────────────────────────────────
        raw_position = float(alpha_result.loc[index, "alpha_position"] * risk_budget)
        position = min(max(raw_position, 0.0), 1.0)  # [0, 1] 클리핑

        # gross_return: 위험예산 반영 Alpha 수익 (포지션 1단위 × risk_budget × alpha수익)
        gross_return = float(risk_budget * alpha_signal_returns.loc[index])

        turnover = abs(position - prev_position)  # 거래량 = 포지션 변화 절댓값
        cost = _turnover_cost(portfolio_engine, turnover, float(cost_multipliers.loc[index]))
        net_return = gross_return - cost
        current_equity = current_equity * (1 + net_return)

        # 신고점 갱신 시 running_peak 업데이트
        running_peak = max(running_peak, current_equity)

        positions.append(position)
        gross_returns.append(gross_return)
        turnovers.append(turnover)
        costs.append(cost)
        net_returns.append(net_return)
        equities.append(current_equity)
        prev_position = position

    # ── Series 조립 ────────────────────────────────────────────────────
    position = pd.Series(positions, index=df.index, name="final_position")
    gross_return = pd.Series(gross_returns, index=df.index, name="gross_return")
    turnover = pd.Series(turnovers, index=df.index, name="turnover")
    cost = pd.Series(costs, index=df.index, name="cost")
    net_return = pd.Series(net_returns, index=df.index, name="net_return")
    equity = pd.Series(equities, index=df.index, name="equity")
    result = pd.DataFrame(
        {
            "Close": df["Close"],
            "position": position,
            "effective_position": position,
            "asset_return": asset_returns,
            "gross_return": gross_return,
            "turnover": turnover,
            "cost": cost,
            "net_return": net_return,
            "equity": equity,
        },
        index=df.index,
    )
    return PortfolioBacktestResult(
        result=result,
        equity=equity,
        net_returns=net_return,
        gross_returns=gross_return,
        turnover=turnover,
        cost=cost,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 전략 4: Survival System Sequential — 공식 버전 (핵심 알고리즘)
# ─────────────────────────────────────────────────────────────────────────────


def run_survival_system_sequential(
    df: pd.DataFrame,
    alpha_engine: AlphaEngine,
    portfolio_engine: PortfolioEngine,
    survival_engine: SurvivalEngine,
    state_classifier: StateClassifier,
    risk_budget_engine: RiskBudgetEngine,
    warmup_days: int = 30,
) -> SurvivalBacktestResult:
    """생존 상태 기반 동적 포지션 제어 전략 — 본 연구의 공식 실행 경로.

    매 영업일 t 의 상태를 t-1 까지 누적된 지표로만 판정하는 순차 백테스트로,
    실전 거래와 같은 정보 흐름을 따른다 (look-ahead bias 없음).

    한 시점 t 의 처리 흐름:
        [1] 상태 판정: warmup 구간(i < warmup_days)은 "Normal",
            이후에는 classify_one(market_dd[t-1], market_tuw[t-1],
            market_rs[t-1], fragility[t-1], prev_state, defense_days).
        [2] risk_budget = get_budget(state),
            final_position = clip(alpha_position[t] × risk_budget, 0, 1).
        [3] gross_return = risk_budget × alpha_signal_return[t]
            cost         = |final_position[t] - final_position[t-1]|
                           × (fee + slippage) × cost_multiplier[t]
            net_return   = gross_return - cost
        [4] equity[t] = equity[t-1] × (1 + net_return)
        [5] t+1 판정에 쓸 지표 갱신:
            - market_*    : 종가 기반 시장 equity 의 drawdown / TUW / recovery speed
            - portfolio_* : 전략 equity 의 drawdown / TUW / recovery speed (기록용)
            - fragility   : 최근 fragility_window 개 net_return 중 음수 비율
            - survival_score = (1-|dd|) × (1+max(rs,-1)) / (1+log1p(tuw)+fg)

    Args:
        warmup_days: 상태를 "Normal" 로 고정하는 초기 기간(영업일). 기본값 30 은
            fragility_window(10)과 recovery_speed_window(5)를 충분히 덮는다.

    Returns:
        SurvivalBacktestResult (portfolio, survival_vars, states, risk_budget,
        alpha_position, final_position)

    Raises:
        ValueError: warmup_days 가 음수일 때.
    """
    if warmup_days < 0:
        raise ValueError("warmup_days must be greater than or equal to zero")

    # ── 사전 계산: Alpha 신호 및 Alpha 수익률 ────────────────────────────────
    alpha_result = alpha_engine.run(df)
    alpha_position = alpha_result["alpha_position"]
    # 포지션 1 단위당 Alpha 수익률 (breakout: target-to-close, momentum: close-to-close)
    alpha_signal_returns = _calculate_alpha_signal_returns(df, alpha_engine, alpha_result)
    asset_returns = portfolio_engine.calculate_asset_returns(df)
    cost_multipliers = _cost_multiplier_series(portfolio_engine, asset_returns)

    # ── 시계열 누적 저장 리스트 ────────────────────────────────────────────────
    states = []
    risk_budgets = []
    final_positions = []
    gross_returns = []
    turnovers = []
    costs = []
    net_returns = []
    equities = []
    market_drawdowns = []
    market_tuws = []
    market_recovery_speeds = []
    portfolio_drawdowns = []
    portfolio_tuws = []
    portfolio_recovery_speeds = []
    fragilities = []
    survival_scores = []

    # ── 초기 상태 변수 ─────────────────────────────────────────────────────────
    prev_state = "Normal"  # 첫 시점 이전 상태 (기본 Normal)
    prev_position = 0.0  # 첫 시점 이전 포지션 (미보유)
    current_equity = portfolio_engine.config.initial_capital
    market_running_peak = None
    market_tuw = 0
    portfolio_running_peak = None
    portfolio_tuw = 0
    defense_days_count = 0
    first_market_close = float(df["Close"].iloc[0])

    # 설정값을 지역 변수로 캐싱 (루프 내 속성 접근 최소화)
    recovery_window = survival_engine.config.recovery_speed_window  # 기본 5
    fragility_window = survival_engine.config.fragility_window  # 기본 10
    fragility_warmup_fill = survival_engine.config.fragility_warmup_fill  # 기본 0.5
    recent_net_returns: deque[float] = deque(maxlen=fragility_window)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 메인 시계열 루프: 각 영업일을 순차 처리
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    for i, index in enumerate(df.index):
        # ────────────────────────────────────────────────────────────────────
        # [단계 1] 상태 판정
        # ────────────────────────────────────────────────────────────────────
        if i < warmup_days or i == 0:
            # warmup 구간은 Normal 고정 (i == 0 은 직전 지표가 없으므로 항상 warmup)
            state = "Normal"
        else:
            # 리스트의 마지막 원소 = t-1 시점 지표 → t 시점 상태 판정
            state = state_classifier.classify_one(
                dd=market_drawdowns[-1],
                tuw=market_tuws[-1],
                rs=market_recovery_speeds[-1],
                fg=fragilities[-1],
                prev_state=prev_state,
                defense_days=defense_days_count,
            )

        # ────────────────────────────────────────────────────────────────────
        # [단계 2] 위험 예산 및 포지션 결정
        # ────────────────────────────────────────────────────────────────────
        risk_budget = risk_budget_engine.get_budget(state)

        # final_position = alpha_position[t] × risk_budget[t]
        raw_position = float(alpha_position.loc[index] * risk_budget)
        final_position = min(max(raw_position, 0.0), 1.0)  # [0,1] 범위 보장

        # ────────────────────────────────────────────────────────────────────
        # [단계 3] 수익 및 비용 계산
        # ────────────────────────────────────────────────────────────────────
        # risk_budget 비율만큼 Alpha 수익을 스케일링한다
        # (예: Defense 예산 0.2 → 0.2 × alpha_signal_return, 나머지는 현금)
        gross_return = float(risk_budget * alpha_signal_returns.loc[index])

        # 비용은 PortfolioEngine.run_backtest() 와 같은 모델 (turnover 기준)
        turnover = abs(final_position - prev_position)
        cost = _turnover_cost(portfolio_engine, turnover, float(cost_multipliers.loc[index]))
        net_return = gross_return - cost

        # ────────────────────────────────────────────────────────────────────
        # [단계 4] Equity 업데이트
        # ────────────────────────────────────────────────────────────────────
        current_equity = current_equity * (1 + net_return)

        # ────────────────────────────────────────────────────────────────────
        # [단계 5-a] 시장 TUW(Time Under Water) 업데이트
        # 시장 equity = initial_capital × Close[t] / Close[0] (Buy&Hold 기준선)
        # ────────────────────────────────────────────────────────────────────
        market_equity = (
            portfolio_engine.config.initial_capital
            if first_market_close == 0
            else portfolio_engine.config.initial_capital
            * float(df["Close"].loc[index])
            / first_market_close
        )

        if market_running_peak is None:
            # 첫 시점: 기준 고점 초기화, TUW = 0
            market_running_peak = market_equity
            market_tuw = 0
        elif market_equity >= market_running_peak:
            # 신고점 갱신 → TUW 0으로 초기화
            market_running_peak = market_equity
            market_tuw = 0
        else:
            # 고점 미갱신 → 수면 아래 경과일 +1
            market_tuw += 1

        # ────────────────────────────────────────────────────────────────────
        # [단계 5-b] 시장 Drawdown 계산 (running peak 대비, 항상 0 이하)
        # ────────────────────────────────────────────────────────────────────
        market_drawdown = min(market_equity / market_running_peak - 1, 0.0)

        # ────────────────────────────────────────────────────────────────────
        # [단계 5-c] Recovery Speed = drawdown[t] - drawdown[t - recovery_window]
        # 양수면 회복 중, 음수면 악화 중. 데이터가 부족한 초기 구간은 0.
        # ────────────────────────────────────────────────────────────────────
        if len(market_drawdowns) >= recovery_window:
            market_recovery_speed = market_drawdown - market_drawdowns[-recovery_window]
        else:
            market_recovery_speed = 0.0

        # 전략 자체 equity 기준 지표 (상태 판정에는 쓰지 않고 survival_vars 에 기록)
        if portfolio_running_peak is None:
            portfolio_running_peak = current_equity
            portfolio_tuw = 0
        elif current_equity >= portfolio_running_peak:
            portfolio_running_peak = current_equity
            portfolio_tuw = 0
        else:
            portfolio_tuw += 1

        portfolio_drawdown = min(current_equity / portfolio_running_peak - 1, 0.0)
        if len(portfolio_drawdowns) >= recovery_window:
            portfolio_recovery_speed = portfolio_drawdown - portfolio_drawdowns[-recovery_window]
        else:
            portfolio_recovery_speed = 0.0

        # ────────────────────────────────────────────────────────────────────
        # [단계 5-d] Fragility = 최근 fragility_window 개 net_return 중 음수 비율
        # 데이터가 부족한 초기 구간은 fragility_warmup_fill 사용
        # ────────────────────────────────────────────────────────────────────
        recent_net_returns.append(net_return)
        if len(recent_net_returns) >= fragility_window:
            fragility = sum(ret < 0 for ret in recent_net_returns) / fragility_window
        else:
            fragility = fragility_warmup_fill

        # ────────────────────────────────────────────────────────────────────
        # [단계 5-e] Survival Score 계산
        # ────────────────────────────────────────────────────────────────────
        # max(0, (1-|dd|) × (1+max(rs,-1)) / (1+log1p(tuw)+fg))
        # 분자는 drawdown 이 작고 회복 중일수록, 분모는 TUW·fragility 가 클수록 커진다.
        # log1p(tuw) 로 장기 횡보 페널티를 완만하게 하고, 1e-8 로 0 나누기를 막는다.
        denominator = 1 + np.log1p(market_tuw) + fragility
        survival_score = max(
            0.0,
            (1 - abs(market_drawdown))
            * (1 + max(market_recovery_speed, -1))
            / max(denominator, 1e-8),
        )

        # ────────────────────────────────────────────────────────────────────
        # [저장] 현재 시점 결과 기록 및 다음 시점용 상태 갱신
        # ────────────────────────────────────────────────────────────────────
        states.append(state)
        risk_budgets.append(risk_budget)
        final_positions.append(final_position)
        gross_returns.append(gross_return)
        turnovers.append(turnover)
        costs.append(cost)
        net_returns.append(net_return)
        equities.append(current_equity)
        market_drawdowns.append(market_drawdown)
        market_tuws.append(market_tuw)
        market_recovery_speeds.append(market_recovery_speed)
        portfolio_drawdowns.append(portfolio_drawdown)
        portfolio_tuws.append(portfolio_tuw)
        portfolio_recovery_speeds.append(portfolio_recovery_speed)
        fragilities.append(fragility)
        survival_scores.append(survival_score)

        prev_state = state
        if state == "Defense":
            defense_days_count += 1
        else:
            defense_days_count = 0
        prev_position = final_position

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 결과 Series / DataFrame 조립
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    state_series = pd.Series(states, index=df.index, name="state")
    risk_budget = pd.Series(risk_budgets, index=df.index, name="risk_budget")
    final_position = pd.Series(final_positions, index=df.index, name="final_position")
    gross_return = pd.Series(gross_returns, index=df.index, name="gross_return")
    turnover = pd.Series(turnovers, index=df.index, name="turnover")
    cost = pd.Series(costs, index=df.index, name="cost")
    net_return = pd.Series(net_returns, index=df.index, name="net_return")
    equity = pd.Series(equities, index=df.index, name="equity")

    portfolio_result = pd.DataFrame(
        {
            "Close": df["Close"],
            "position": final_position,
            "effective_position": final_position,  # sequential이므로 lag 이미 반영됨
            "asset_return": asset_returns,
            "gross_return": gross_return,
            "turnover": turnover,
            "cost": cost,
            "net_return": net_return,
            "equity": equity,
        },
        index=df.index,
    )
    portfolio = PortfolioBacktestResult(
        result=portfolio_result,
        equity=equity,
        net_returns=net_return,
        gross_returns=gross_return,
        turnover=turnover,
        cost=cost,
    )
    survival_vars = pd.DataFrame(
        {
            "market_drawdown": pd.Series(
                market_drawdowns,
                index=df.index,
                name="market_drawdown",
            ),
            "market_tuw": pd.Series(
                market_tuws,
                index=df.index,
                name="market_tuw",
                dtype=int,
            ),
            "market_recovery_speed": pd.Series(
                market_recovery_speeds,
                index=df.index,
                name="market_recovery_speed",
            ),
            "portfolio_drawdown": pd.Series(
                portfolio_drawdowns,
                index=df.index,
                name="portfolio_drawdown",
            ),
            "portfolio_tuw": pd.Series(
                portfolio_tuws,
                index=df.index,
                name="portfolio_tuw",
                dtype=int,
            ),
            "portfolio_recovery_speed": pd.Series(
                portfolio_recovery_speeds,
                index=df.index,
                name="portfolio_recovery_speed",
            ),
            "fragility": pd.Series(fragilities, index=df.index, name="fragility"),
            "survival_score": pd.Series(
                survival_scores,
                index=df.index,
                name="survival_score",
            ),
        },
        index=df.index,
    )

    return SurvivalBacktestResult(
        portfolio=portfolio,
        survival_vars=survival_vars,
        states=state_series,
        risk_budget=risk_budget,
        alpha_position=alpha_position,
        final_position=final_position,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 내부 헬퍼 함수 (공개 API 아님)
# ─────────────────────────────────────────────────────────────────────────────


def _run_alpha_component_backtest(
    df: pd.DataFrame,
    alpha_engine: AlphaEngine,
    portfolio_engine: PortfolioEngine,
    alpha_result: pd.DataFrame,
    risk_budget: pd.Series | None = None,
    position_name: str = "alpha_position",
) -> PortfolioBacktestResult:
    """Alpha 신호에 risk_budget을 곱한 포트폴리오 백테스트를 실행하는 내부 함수.

    run_alpha_only() 에서 사용한다.

    Args:
        risk_budget : None 이면 1.0 (전액 사용)으로 처리한다.
        position_name: 결과 DataFrame의 포지션 열 이름.

    내부 동작:
        1. alpha_position × risk_budget → position
        2. _calculate_alpha_component_gross_returns() → gross_return
        3. portfolio_engine.run_backtest_from_gross_returns() → PortfolioBacktestResult
    """
    if risk_budget is None:
        # risk_budget 미지정 시 전액 사용 (Alpha only 전략)
        risk_budget = pd.Series(1.0, index=df.index, name="risk_budget")

    if not risk_budget.index.equals(df.index):
        raise ValueError("risk_budget index must match df index")

    position = (alpha_result["alpha_position"] * risk_budget).clip(0.0, 1.0)
    position.name = position_name
    gross_returns = _calculate_alpha_component_gross_returns(
        df,
        alpha_engine,
        alpha_result,
        risk_budget,
    )

    # run_backtest_from_gross_returns: lag 미적용 경로
    # (gross_return 계산 시 이미 Alpha 신호의 지연이 반영되어 있음)
    return portfolio_engine.run_backtest_from_gross_returns(df, position, gross_returns)


def _calculate_alpha_component_gross_returns(
    df: pd.DataFrame,
    alpha_engine: AlphaEngine,
    alpha_result: pd.DataFrame,
    risk_budget: pd.Series,
) -> pd.Series:
    """risk_budget을 반영한 gross_return을 계산하는 내부 함수.

    gross_return = risk_budget × alpha_signal_return
    """
    alpha_signal_returns = _calculate_alpha_signal_returns(df, alpha_engine, alpha_result)
    gross_returns = risk_budget * alpha_signal_returns
    gross_returns.name = "gross_return"
    return gross_returns.fillna(0.0)


def _calculate_alpha_signal_returns(
    df: pd.DataFrame,
    alpha_engine: AlphaEngine,
    alpha_result: pd.DataFrame,
) -> pd.Series:
    """포지션 1단위당 발생하는 Alpha 신호 수익률을 계산한다.

    Alpha 는 Breakout 과 Momentum 두 성분의 가중합이며, 성분별로 수익 계산 방식이 다르다.

    Breakout (target 가격 진입 → 종가 청산 가정):
        target          = Open + breakout_k × (전일 High - 전일 Low)
        breakout_return = (Close - target) / target
        breakout_position > 0 (이미 High ≥ target 을 반영)일 때만 인정하며,
        require_bullish_breakout_close 가 켜져 있으면 음봉(Close < Open)은 0 으로 처리한다.
        이 조건은 당일 종가를 미리 아는 look-ahead 이므로 기본값은 꺼져 있다.

    Momentum:
        momentum_return = lagged_momentum_position × Close.pct_change()
        AlphaEngine 에서 이미 1일 지연된 신호이므로 같은 행에 그대로 곱한다.

    Returns:
        alpha_signal_return = breakout_weight × breakout_return
                              + momentum_weight × momentum_return (NaN 은 0)
    """
    cfg = alpha_engine.config

    # ── Breakout 수익률 계산 ──────────────────────────────────────────────
    prev_range = (df["High"] - df["Low"]).shift(1)  # 전일 고-저 범위
    target = df["Open"] + cfg.breakout_k * prev_range  # 오늘의 진입 목표가

    # breakout_position > 0 은 이미 High >= target 조건을 포함한다.
    # 양봉 필터는 ablation 을 위해 설정으로 분리되어 있다.
    buy_signal = alpha_result["breakout_position"] > 0.0
    if cfg.require_bullish_breakout_close:
        buy_signal = buy_signal & (df["Close"] >= df["Open"])
    # 목표가(target) 대비 종가(Close)의 수익률
    breakout_return = ((df["Close"] - target) / target).where(buy_signal, 0.0)
    breakout_return = breakout_return.fillna(0.0)

    # ── Momentum 수익률 계산 ──────────────────────────────────────────────
    # AlphaEngine에서 shift(1)로 이미 지연된 신호 → 동일 행에 적용
    asset_returns = df["Close"].pct_change().fillna(0.0)
    momentum_return = alpha_result["lagged_momentum_position"] * asset_returns

    # ── 가중 합산 ──────────────────────────────────────────────────────────
    alpha_signal_returns = (
        cfg.breakout_weight * breakout_return + cfg.momentum_weight * momentum_return
    )
    alpha_signal_returns.name = "alpha_signal_return"
    return alpha_signal_returns.fillna(0.0)
