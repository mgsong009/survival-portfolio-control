"""포트폴리오 성과 지표 계산 모듈.

전략 비교용 성과 지표와 유의성 검정을 계산하는 순수 함수 모음.
각 함수는 pandas Series를 받아 스칼라 값을 반환한다.

 지표            | 단위    | 좋은 방향 | 설명
─────────────────┼─────────┼───────────┼──────────────────────────────
 CAGR            | 연간 % | 높을수록  | 연평균 성장률
 Volatility      | 연간 % | 낮을수록  | 수익률 표준편차 (연환산)
 Sharpe          | 배수   | 높을수록  | 위험 대비 초과 수익
 Max Drawdown    | %      | 0에 가깝  | 누적 최대 손실률 (음수)
 Max TUW         | 영업일 | 낮을수록  | 최장 신고점 미달 기간
 Calmar          | 배수   | 높을수록  | CAGR / |MDD|
 Worst 20d Loss  | %      | 0에 가깝  | 최악의 20영업일 누적 손실
 Final Equity    | 배수   | 높을수록  | 최종 자산 (초기=1.0)

annualization_factor 기본값 252 = 미국 연간 영업일 수.
"""

import math

import numpy as np
import pandas as pd


def calculate_cagr(equity: pd.Series, annualization_factor: int = 252) -> float:
    """연평균 성장률(CAGR)을 계산한다.

    CAGR = (end / start)^(1 / n_years) - 1,  n_years = len(equity) / annualization_factor
    예: 3년간 1.0 → 1.8 이면 CAGR ≈ 0.216.

    Returns:
        CAGR. equity가 비었거나 start/end가 0 이하이면 NaN.
    """
    equity = equity.dropna()
    if len(equity) == 0:
        return np.nan

    start = equity.iloc[0]
    end = equity.iloc[-1]
    if start <= 0 or end <= 0:
        return np.nan

    n_years = len(equity) / annualization_factor
    if n_years <= 0:
        return np.nan

    return float((end / start) ** (1 / n_years) - 1)


def calculate_volatility(returns: pd.Series, annualization_factor: int = 252) -> float:
    """연환산 변동성 = std(일별 수익률) × √annualization_factor.

    Returns:
        연환산 변동성. returns가 비었으면 0.0, 표준편차가 NaN(표본 1개)이면 NaN.
    """
    returns = returns.dropna()
    if len(returns) == 0:
        return 0.0

    volatility = returns.std() * math.sqrt(annualization_factor)
    return _finite_or_nan(volatility)


def calculate_sharpe(
    returns: pd.Series,
    annualization_factor: int = 252,
    risk_free_rate: float = 0.0,
) -> float:
    """연환산 Sharpe 비율을 계산한다.

    sharpe = (mean(returns) - risk_free_rate / annualization_factor)
             / std(returns) × √annualization_factor

    Returns:
        Sharpe 비율. returns가 비었거나 변동성이 0/NaN이면 0.0.
    """
    returns = returns.dropna()
    if len(returns) == 0:
        return 0.0

    std = returns.std()
    if std == 0 or pd.isna(std):
        return 0.0

    daily_risk_free_rate = risk_free_rate / annualization_factor
    sharpe = (returns.mean() - daily_risk_free_rate) / std * math.sqrt(annualization_factor)
    return _finite_or_zero(sharpe)


def calculate_max_drawdown(equity: pd.Series) -> float:
    """최대 낙폭(MDD) = min(equity / equity.cummax() - 1).

    Returns:
        0 이하의 값 (예: -0.34 = -34%). 데이터가 비었으면 NaN.
    """
    equity = equity.dropna()
    if len(equity) == 0:
        return np.nan

    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1
    return _finite_or_nan(drawdown.min())


def calculate_max_tuw(equity: pd.Series) -> int:
    """최대 Time Under Water(고점 미회복 최장 연속 기간)를 계산한다.

    Returns:
        고점 아래에 머문 최장 연속 영업일 수. 데이터가 비었으면 0.
    """
    equity = equity.dropna()
    if len(equity) == 0:
        return 0

    running_max = equity.cummax()
    max_tuw = 0
    current_tuw = 0

    # running_max는 equity.cummax()이므로 길이가 항상 같다.
    for value, peak in zip(equity, running_max, strict=True):
        if value >= peak:
            current_tuw = 0
        else:
            current_tuw += 1
            max_tuw = max(max_tuw, current_tuw)

    return int(max_tuw)


def calculate_calmar(cagr: float, max_drawdown: float) -> float:
    """Calmar 비율 = CAGR / |MDD| (예: CAGR 5%, MDD -10% → 0.5).

    Returns:
        Calmar 비율. 입력이 NaN이거나 MDD가 0이면 NaN.
    """
    if pd.isna(cagr) or pd.isna(max_drawdown) or max_drawdown == 0:
        return np.nan

    calmar = cagr / abs(max_drawdown)
    return _finite_or_nan(calmar)


def calculate_worst_rolling_loss(returns: pd.Series, window: int = 20) -> float:
    """window일 복리 누적 수익률 중 최솟값(단기 꼬리 위험)을 계산한다.

    rolling_cum = ∏(1 + r_i) - 1 (window일), worst_loss = min(rolling_cum)
    단순 합산 대신 복리를 쓴다 (예: -5%, -5% → -9.75%).

    Returns:
        최악의 window일 누적 수익률. returns가 비었거나 window보다 짧으면 NaN.
    """
    returns = returns.fillna(0.0)
    if len(returns) == 0:
        return np.nan

    rolling_cumulative = (
        (1 + returns)
        .rolling(window)
        .apply(
            lambda values: values.prod() - 1,
            raw=True,
        )
    )
    worst_loss = rolling_cumulative.min()
    return _finite_or_nan(worst_loss)


def summarize_performance(
    equity: pd.Series,
    returns: pd.Series,
    annualization_factor: int = 252,
    strategy_name: str = "",
) -> dict:
    """모든 성과 지표를 하나의 dict로 취합한다.

    Args:
        equity: 자산 곡선. NaN은 제외한다.
        returns: 일별 순수익률. NaN은 0(수익 없음)으로 처리한다.
        annualization_factor: 연환산 계수.
        strategy_name: 결과 dict에 그대로 담을 전략 이름.

    Returns:
        {
            "strategy_name": str,
            "cagr": float,
            "volatility": float,
            "sharpe": float,
            "max_drawdown": float,   # 음수
            "max_tuw": int,
            "calmar": float,
            "worst_20d_loss": float, # 음수
            "final_equity": float,
        }
    """
    clean_equity = equity.dropna()
    clean_returns = returns.fillna(0.0)

    cagr = calculate_cagr(clean_equity, annualization_factor)
    volatility = calculate_volatility(clean_returns, annualization_factor)
    sharpe = calculate_sharpe(clean_returns, annualization_factor)
    max_drawdown = calculate_max_drawdown(clean_equity)
    max_tuw = calculate_max_tuw(clean_equity)
    calmar = calculate_calmar(cagr, max_drawdown)
    worst_20d_loss = calculate_worst_rolling_loss(clean_returns, window=20)

    final_equity = np.nan
    if len(clean_equity) > 0:
        final_equity = _finite_or_nan(clean_equity.iloc[-1])

    return {
        "strategy_name": strategy_name,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "max_tuw": max_tuw,
        "calmar": calmar,
        "worst_20d_loss": worst_20d_loss,
        "final_equity": final_equity,
    }


def permutation_test_mean_diff(
    returns_a: pd.Series,
    returns_b: pd.Series,
    n_iter: int = 2000,
    seed: int | None = 42,
) -> float:
    """평균 수익률 차이에 대한 paired permutation test(sign-flip).

    H0: mean(returns_a - returns_b) == 0. 일별 차이의 부호를 무작위로 뒤집어
    귀무분포를 만든다.

    Returns:
        양측 p-value. 유효한 차이가 없으면 NaN.
    """
    diff = (returns_a - returns_b).dropna()
    if len(diff) == 0:
        return np.nan

    rng = np.random.default_rng(seed)
    observed = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_iter, len(diff)))
    simulated = (signs * diff.to_numpy()).mean(axis=1)
    p_value = (np.abs(simulated) >= abs(observed)).mean()
    return float(p_value)


def block_bootstrap_mean_diff(
    returns_a: pd.Series,
    returns_b: pd.Series,
    block_size: int = 20,
    n_iter: int = 2000,
    seed: int | None = 42,
) -> float:
    """평균 수익률 차이에 대한 circular block bootstrap 검정.

    H0: mean(returns_a - returns_b) == 0. 길이 block_size의 연속 구간을
    복원 추출해 자기상관을 보존한다.

    Returns:
        양측 p-value. 유효한 차이가 없으면 NaN.

    Raises:
        ValueError: block_size가 0 이하인 경우.
    """
    diff = (returns_a - returns_b).dropna().to_numpy()
    n = len(diff)
    if n == 0:
        return np.nan

    rng = np.random.default_rng(seed)
    observed = diff.mean()

    if block_size <= 0:
        raise ValueError("block_size must be greater than zero")

    n_blocks = int(math.ceil(n / block_size))
    indices = np.arange(n)

    simulated = []
    for _ in range(n_iter):
        starts = rng.choice(indices, size=n_blocks, replace=True)
        sample = []
        for start in starts:
            end = start + block_size
            if end <= n:
                sample.append(diff[start:end])
            else:
                # 끝을 넘는 블록은 처음으로 되감아 채운다 (circular).
                wrap = end - n
                sample.append(np.concatenate([diff[start:], diff[:wrap]]))
        resampled = np.concatenate(sample)[:n]
        simulated.append(resampled.mean())

    simulated = np.asarray(simulated)
    p_value = (np.abs(simulated) >= abs(observed)).mean()
    return float(p_value)


def _finite_or_zero(value: float) -> float:
    """NaN/무한대이면 0.0, 아니면 float을 반환한다 (Sharpe 등 비율 지표용)."""
    if pd.isna(value) or np.isinf(value):
        return 0.0
    return float(value)


def _finite_or_nan(value: float) -> float:
    """NaN/무한대이면 NaN, 아니면 float을 반환한다 ('계산 불가'를 드러내는 지표용)."""
    if pd.isna(value) or np.isinf(value):
        return np.nan
    return float(value)
