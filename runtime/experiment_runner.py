"""
experiment_runner.py — 실험 통합 실행 및 결과 비교 모듈

실험 실행:
  run_experiment()             : 단일 심볼에 대해 STRATEGY_ORDER 의 전 전략을 일괄 실행
  compare_strategies()         : 성과 지표를 전략별 비교표로 변환
  run_significance_tests()     : 기준 전략 대비 평균 수익률 차이의 유의성 검정

검증:
  run_train_test_validation()  : 단일 split_date 기준 Train/Test 분리 검증
  run_all_split_validations()  : 여러 split_date 에 대해 반복 검증
  run_walkforward_validation() : 롤링 Train/Test 윈도우 검증
  build_overfitting_report()   : Train vs Test 지표 비교 리포트 생성

결과 저장:
  save_results() : CSV 파일로 저장 + 콘솔 출력
"""

import os

import pandas as pd

from core.metrics import (
    block_bootstrap_mean_diff,
    permutation_test_mean_diff,
    summarize_performance,
)
from runtime.backtest_runner import (
    run_alpha_only,
    run_buy_and_hold,
    run_cppi,
    run_drawdown_rule,
    run_fixed_rebalance,
    run_survival_system_sequential,
    run_trailing_stop,
    run_trend_filter,
    run_volatility_targeting,
)

# 비교표·검정 결과의 전략 행 순서
STRATEGY_ORDER = [
    "Buy&Hold",
    "Trend Filter",
    "Vol Target",
    "CPPI",
    "Trailing Stop",
    "Fixed Rebalance",
    "Alpha only",
    "DD Rule",
    "Survival System",
]


def run_experiment(
    symbol: str,
    df: pd.DataFrame,
    alpha_engine,
    portfolio_engine,
    survival_engine,
    state_classifier,
    risk_budget_engine,
    annualization_factor: int = 252,
    sequential_warmup_days: int = 30,
    trend_ma_window: int = 50,
    vol_target: float = 0.10,
    vol_window: int = 20,
    vol_max_leverage: float = 1.0,
    fixed_rebalance_weight: float = 0.6,
    cppi_floor: float = 0.8,
    cppi_multiplier: float = 3.0,
    trailing_stop_loss: float = 0.10,
    trailing_reentry_ma_window: int = 20,
) -> dict:
    """단일 심볼에 대해 STRATEGY_ORDER 의 모든 전략을 실행하고 결과 dict 를 반환한다.

    Args:
        symbol: 결과에 기록할 심볼 이름.
        df: OHLCV DataFrame (DatetimeIndex).
        alpha_engine ~ risk_budget_engine: config.app_config.build_engines() 가 만든 엔진.
        annualization_factor: 성과 지표 연율화 계수.
        sequential_warmup_days: Survival System 의 상태 판정 warmup 기간.
        trend_ma_window ~ trailing_reentry_ma_window: 기준선 전략 파라미터.

    Returns:
        {
          "symbol": str,
          "<전략명>": summarize_performance() 지표 dict (STRATEGY_ORDER 의 각 전략),
          "strategy_returns": {전략명: net_returns Series},
          "backtest_results": {전략명: 백테스트 결과 객체},
          "survival_detail": SurvivalBacktestResult,
        }
    """
    buy_and_hold = run_buy_and_hold(df, portfolio_engine)
    trend_filter = run_trend_filter(df, portfolio_engine, ma_window=trend_ma_window)
    vol_targeting = run_volatility_targeting(
        df,
        portfolio_engine,
        target_vol=vol_target,
        vol_window=vol_window,
        annualization_factor=annualization_factor,
        max_leverage=vol_max_leverage,
    )
    fixed_rebalance = run_fixed_rebalance(
        df,
        portfolio_engine,
        fixed_weight=fixed_rebalance_weight,
    )
    cppi = run_cppi(
        df,
        portfolio_engine,
        floor=cppi_floor,
        multiplier=cppi_multiplier,
        max_leverage=vol_max_leverage,
    )
    trailing_stop = run_trailing_stop(
        df,
        portfolio_engine,
        stop_loss=trailing_stop_loss,
        reentry_ma_window=trailing_reentry_ma_window,
    )
    alpha_only = run_alpha_only(df, alpha_engine, portfolio_engine)
    drawdown_rule = run_drawdown_rule(df, alpha_engine, portfolio_engine, survival_engine)
    survival_system = run_survival_system_sequential(
        df,
        alpha_engine,
        portfolio_engine,
        survival_engine,
        state_classifier,
        risk_budget_engine,
        warmup_days=sequential_warmup_days,
    )

    return {
        "symbol": symbol,
        "Buy&Hold": summarize_performance(
            buy_and_hold.equity,
            buy_and_hold.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Buy&Hold",
        ),
        "Trend Filter": summarize_performance(
            trend_filter.equity,
            trend_filter.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Trend Filter",
        ),
        "Vol Target": summarize_performance(
            vol_targeting.equity,
            vol_targeting.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Vol Target",
        ),
        "Fixed Rebalance": summarize_performance(
            fixed_rebalance.equity,
            fixed_rebalance.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Fixed Rebalance",
        ),
        "CPPI": summarize_performance(
            cppi.equity,
            cppi.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="CPPI",
        ),
        "Trailing Stop": summarize_performance(
            trailing_stop.equity,
            trailing_stop.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Trailing Stop",
        ),
        "Alpha only": summarize_performance(
            alpha_only.equity,
            alpha_only.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Alpha only",
        ),
        "DD Rule": summarize_performance(
            drawdown_rule.equity,
            drawdown_rule.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="DD Rule",
        ),
        "Survival System": summarize_performance(
            survival_system.portfolio.equity,
            survival_system.portfolio.net_returns,
            annualization_factor=annualization_factor,
            strategy_name="Survival System",
        ),
        "strategy_returns": {
            "Buy&Hold": buy_and_hold.net_returns,
            "Trend Filter": trend_filter.net_returns,
            "Vol Target": vol_targeting.net_returns,
            "CPPI": cppi.net_returns,
            "Trailing Stop": trailing_stop.net_returns,
            "Fixed Rebalance": fixed_rebalance.net_returns,
            "Alpha only": alpha_only.net_returns,
            "DD Rule": drawdown_rule.net_returns,
            "Survival System": survival_system.portfolio.net_returns,
        },
        # 시각화(save_plots)가 equity·state·position 을 재실행 없이 쓰도록 원본 결과를 보관
        "backtest_results": {
            "Buy&Hold": buy_and_hold,
            "Trend Filter": trend_filter,
            "Vol Target": vol_targeting,
            "Fixed Rebalance": fixed_rebalance,
            "CPPI": cppi,
            "Trailing Stop": trailing_stop,
            "Alpha only": alpha_only,
            "DD Rule": drawdown_rule,
            "Survival System": survival_system,
        },
        "survival_detail": survival_system,
    }


def run_significance_tests(
    strategy_returns: dict[str, pd.Series],
    method: str = "permutation",
    n_iter: int = 2000,
    block_size: int = 20,
    compare_to: str = "Survival System",
    seed: int | None = 42,
) -> pd.DataFrame:
    """compare_to 전략 대비 각 전략의 평균 일간 수익률 차이 유의성을 검정한다.

    Args:
        strategy_returns: {전략명: net_returns Series} (run_experiment 의 "strategy_returns").
        method: "permutation" 또는 "block_bootstrap".
        n_iter: 재표본 반복 횟수.
        block_size: block bootstrap 블록 길이 (permutation 에서는 무시).
        compare_to: 기준 전략 이름.
        seed: 재현성을 위한 난수 시드.

    Returns:
        DataFrame (열: Strategy, Compare_To, Mean_Diff, P_Value, Method, N_Iter, Block_Size).
        Mean_Diff = mean(전략 수익률 - 기준 전략 수익률).

    Raises:
        ValueError: compare_to 가 없거나 method 가 지원되지 않을 때.
    """
    if compare_to not in strategy_returns:
        raise ValueError(f"compare_to strategy not found: {compare_to}")

    rows = []
    base_returns = strategy_returns[compare_to]

    for strategy in STRATEGY_ORDER:
        if strategy == compare_to:
            continue
        if strategy not in strategy_returns:
            continue

        returns = strategy_returns[strategy]
        diff = (returns - base_returns).dropna()
        mean_diff = float(diff.mean()) if len(diff) else float("nan")

        if method == "permutation":
            p_value = permutation_test_mean_diff(returns, base_returns, n_iter=n_iter, seed=seed)
        elif method == "block_bootstrap":
            p_value = block_bootstrap_mean_diff(
                returns,
                base_returns,
                block_size=block_size,
                n_iter=n_iter,
                seed=seed,
            )
        else:
            raise ValueError("method must be 'permutation' or 'block_bootstrap'")

        rows.append(
            {
                "Strategy": strategy,
                "Compare_To": compare_to,
                "Mean_Diff": mean_diff,
                "P_Value": p_value,
                "Method": method,
                "N_Iter": n_iter,
                "Block_Size": block_size if method == "block_bootstrap" else None,
            }
        )

    return pd.DataFrame(rows)


def compare_strategies(results: dict) -> pd.DataFrame:
    """run_experiment() 결과를 전략별 지표 비교 DataFrame으로 변환한다.

    Returns:
        행: STRATEGY_ORDER 순서의 전략
        열: Strategy, CAGR, Volatility, Sharpe, MDD, Max_TUW, Calmar, Worst_20d, Final_Equity
    """
    rows = []
    for strategy in STRATEGY_ORDER:
        metrics = results[strategy]
        rows.append(
            {
                "Strategy": strategy,
                "CAGR": _round_or_nan(metrics["cagr"], 4),
                "Volatility": _round_or_nan(metrics["volatility"], 4),
                "Sharpe": _round_or_nan(metrics["sharpe"], 2),
                "MDD": _round_or_nan(metrics["max_drawdown"], 4),
                "Max_TUW": int(metrics["max_tuw"]),
                "Calmar": _round_or_nan(metrics["calmar"], 2),
                "Worst_20d": _round_or_nan(metrics["worst_20d_loss"], 4),
                "Final_Equity": _round_or_nan(metrics["final_equity"], 4),
            }
        )

    return pd.DataFrame(rows)


def format_results_for_display(table: pd.DataFrame) -> pd.DataFrame:
    """콘솔 출력용으로 Calmar 열을 문자열로 포맷팅한다 (inf 처리 포함)."""
    display_table = table.copy()
    if "Calmar" in display_table.columns:
        display_table["Calmar"] = display_table["Calmar"].map(_format_calmar_display)
    return display_table


def run_multi_symbol_experiment(
    symbols: list[str],
    data_dict: dict[str, pd.DataFrame],
    alpha_engine,
    portfolio_engine,
    survival_engine,
    state_classifier,
    risk_budget_engine,
    annualization_factor: int = 252,
    sequential_warmup_days: int = 30,
) -> dict[str, pd.DataFrame]:
    """여러 심볼에 대해 run_experiment() 를 실행하고 비교표를 모아 반환한다.

    기준선 전략 파라미터는 run_experiment() 기본값을 사용한다.

    Returns:
        {symbol: compare_strategies DataFrame}
    """
    results = {}
    for symbol in symbols:
        experiment = run_experiment(
            symbol,
            data_dict[symbol],
            alpha_engine,
            portfolio_engine,
            survival_engine,
            state_classifier,
            risk_budget_engine,
            annualization_factor=annualization_factor,
            sequential_warmup_days=sequential_warmup_days,
        )
        results[symbol] = compare_strategies(experiment)
    return results


def save_results(results_dict: dict, output_dir: str = "outputs/tables") -> None:
    """심볼별 결과를 output_dir/results_{symbol}.csv 로 저장하고 콘솔에도 출력한다.

    Args:
        results_dict: {symbol: 비교표 DataFrame 또는 run_experiment() 결과 dict}.
        output_dir: CSV 저장 디렉터리 (없으면 생성).
    """
    os.makedirs(output_dir, exist_ok=True)

    for symbol, results in results_dict.items():
        table = results if isinstance(results, pd.DataFrame) else compare_strategies(results)
        output_path = os.path.join(output_dir, f"results_{symbol}.csv")
        table.to_csv(output_path, index=False)
        print(f"{symbol} results saved: {output_path}")
        print(format_results_for_display(table).to_string(index=False))


def run_train_test_validation(
    symbol: str,
    df: pd.DataFrame,
    split_date: str,
    alpha_engine,
    portfolio_engine,
    survival_engine,
    state_classifier,
    risk_budget_engine,
    annualization_factor: int = 252,
    sequential_warmup_days: int = 30,
    trend_ma_window: int = 50,
    vol_target: float = 0.10,
    vol_window: int = 20,
    vol_max_leverage: float = 1.0,
    fixed_rebalance_weight: float = 0.6,
    cppi_floor: float = 0.8,
    cppi_multiplier: float = 3.0,
    trailing_stop_loss: float = 0.10,
    trailing_reentry_ma_window: int = 20,
) -> dict[str, pd.DataFrame]:
    """split_date 기준으로 Train/Test 를 나누어 각각 독립적으로 실험을 실행한다.

    Train: df.index <= split_date, Test: df.index > split_date.
    두 구간은 각자 초기 자본·warmup 부터 새로 시작한다. 나머지 인자는 run_experiment() 와 같다.

    Returns:
        {"train": compare_strategies DataFrame, "test": compare_strategies DataFrame}

    Raises:
        ValueError: Train 또는 Test 구간이 비어 있을 때.
    """
    train_df = df.loc[df.index <= split_date]
    test_df = df.loc[df.index > split_date]

    if train_df.empty:
        raise ValueError(f"Train set is empty (split_date={split_date})")
    if test_df.empty:
        raise ValueError(f"Test set is empty (split_date={split_date})")

    train_results = run_experiment(
        symbol,
        train_df,
        alpha_engine,
        portfolio_engine,
        survival_engine,
        state_classifier,
        risk_budget_engine,
        annualization_factor=annualization_factor,
        sequential_warmup_days=sequential_warmup_days,
        trend_ma_window=trend_ma_window,
        vol_target=vol_target,
        vol_window=vol_window,
        vol_max_leverage=vol_max_leverage,
        fixed_rebalance_weight=fixed_rebalance_weight,
        cppi_floor=cppi_floor,
        cppi_multiplier=cppi_multiplier,
        trailing_stop_loss=trailing_stop_loss,
        trailing_reentry_ma_window=trailing_reentry_ma_window,
    )
    test_results = run_experiment(
        symbol,
        test_df,
        alpha_engine,
        portfolio_engine,
        survival_engine,
        state_classifier,
        risk_budget_engine,
        annualization_factor=annualization_factor,
        sequential_warmup_days=sequential_warmup_days,
        trend_ma_window=trend_ma_window,
        vol_target=vol_target,
        vol_window=vol_window,
        vol_max_leverage=vol_max_leverage,
        fixed_rebalance_weight=fixed_rebalance_weight,
        cppi_floor=cppi_floor,
        cppi_multiplier=cppi_multiplier,
        trailing_stop_loss=trailing_stop_loss,
        trailing_reentry_ma_window=trailing_reentry_ma_window,
    )

    return {
        "train": compare_strategies(train_results),
        "test": compare_strategies(test_results),
    }


def build_overfitting_report(
    train_table: pd.DataFrame,
    test_table: pd.DataFrame,
) -> pd.DataFrame:
    """전략별 Train/Test 주요 지표를 한 행에 나란히 배치한 과적합 리포트를 만든다.

    Returns:
        DataFrame (열: Strategy, CAGR_train, CAGR_test, Sharpe_train, Sharpe_test, ...).
    """
    metrics = ["CAGR", "Sharpe", "MDD", "Max_TUW", "Calmar", "Final_Equity"]
    rows = []
    for strategy in STRATEGY_ORDER:
        train_row = train_table[train_table["Strategy"] == strategy].iloc[0]
        test_row = test_table[test_table["Strategy"] == strategy].iloc[0]
        row: dict = {"Strategy": strategy}
        for metric in metrics:
            row[f"{metric}_train"] = train_row[metric]
            row[f"{metric}_test"] = test_row[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def run_walkforward_validation(
    symbol: str,
    df: pd.DataFrame,
    alpha_engine,
    portfolio_engine,
    survival_engine,
    state_classifier,
    risk_budget_engine,
    train_years: int = 3,
    test_years: int = 1,
    annualization_factor: int = 252,
    sequential_warmup_days: int = 30,
    trend_ma_window: int = 50,
    vol_target: float = 0.10,
    vol_window: int = 20,
    vol_max_leverage: float = 1.0,
    fixed_rebalance_weight: float = 0.6,
    cppi_floor: float = 0.8,
    cppi_multiplier: float = 3.0,
    trailing_stop_loss: float = 0.10,
    trailing_reentry_ma_window: int = 20,
) -> pd.DataFrame:
    """워크포워드(롤링) Train/Test 검증을 수행한다.

    [start, start + train_years) 를 Train, 바로 뒤 test_years 를 Test 로 평가한 뒤
    윈도우 시작점을 test_years 만큼 앞으로 옮겨 반복한다. Test 시작일이 데이터 끝을
    넘으면 종료하며, 마지막 Test 구간은 데이터 끝에서 잘릴 수 있다.

    Returns:
        build_overfitting_report() 행에 Period, Train_Start, Train_End, Test_Start,
        Test_End 열을 붙여 모든 윈도우를 이어 붙인 DataFrame (윈도우가 없으면 빈 DataFrame).
    """
    results = []
    start_date = df.index.min()
    end_date = df.index.max()

    current_train_start = start_date
    while True:
        # 윈도우 경계 (양 끝 포함): Train 종료 다음 날부터 Test 시작
        train_end = current_train_start + pd.DateOffset(years=train_years) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(years=test_years) - pd.Timedelta(days=1)

        if test_start > end_date or train_end > end_date:
            break

        train_df = df.loc[(df.index >= current_train_start) & (df.index <= train_end)]
        test_df = df.loc[(df.index >= test_start) & (df.index <= test_end)]

        if train_df.empty or test_df.empty:
            break

        train_res = run_experiment(
            symbol,
            train_df,
            alpha_engine,
            portfolio_engine,
            survival_engine,
            state_classifier,
            risk_budget_engine,
            annualization_factor,
            sequential_warmup_days,
            trend_ma_window=trend_ma_window,
            vol_target=vol_target,
            vol_window=vol_window,
            vol_max_leverage=vol_max_leverage,
            fixed_rebalance_weight=fixed_rebalance_weight,
            cppi_floor=cppi_floor,
            cppi_multiplier=cppi_multiplier,
            trailing_stop_loss=trailing_stop_loss,
            trailing_reentry_ma_window=trailing_reentry_ma_window,
        )
        test_res = run_experiment(
            symbol,
            test_df,
            alpha_engine,
            portfolio_engine,
            survival_engine,
            state_classifier,
            risk_budget_engine,
            annualization_factor,
            sequential_warmup_days,
            trend_ma_window=trend_ma_window,
            vol_target=vol_target,
            vol_window=vol_window,
            vol_max_leverage=vol_max_leverage,
            fixed_rebalance_weight=fixed_rebalance_weight,
            cppi_floor=cppi_floor,
            cppi_multiplier=cppi_multiplier,
            trailing_stop_loss=trailing_stop_loss,
            trailing_reentry_ma_window=trailing_reentry_ma_window,
        )

        train_table = compare_strategies(train_res)
        test_table = compare_strategies(test_res)

        period_label = f"{current_train_start.year}-{test_end.year}"

        report = build_overfitting_report(train_table, test_table)
        report["Period"] = period_label
        report["Train_Start"] = current_train_start.strftime("%Y-%m-%d")
        report["Train_End"] = train_end.strftime("%Y-%m-%d")
        report["Test_Start"] = test_start.strftime("%Y-%m-%d")
        report["Test_End"] = min(test_end, end_date).strftime("%Y-%m-%d")

        results.append(report)

        # 다음 윈도우: test_years 만큼 이동 (Train 구간은 겹칠 수 있음)
        current_train_start = current_train_start + pd.DateOffset(years=test_years)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


def run_all_split_validations(
    symbol: str,
    split_dates: list[str],
    df: pd.DataFrame,
    alpha_engine,
    portfolio_engine,
    survival_engine,
    state_classifier,
    risk_budget_engine,
    annualization_factor: int = 252,
    sequential_warmup_days: int = 30,
    trend_ma_window: int = 50,
    vol_target: float = 0.10,
    vol_window: int = 20,
    vol_max_leverage: float = 1.0,
    fixed_rebalance_weight: float = 0.6,
    cppi_floor: float = 0.8,
    cppi_multiplier: float = 3.0,
    trailing_stop_loss: float = 0.10,
    trailing_reentry_ma_window: int = 20,
) -> dict[str, dict]:
    """여러 split_date 에 대해 run_train_test_validation() 을 반복 실행한다.

    Returns:
        {
            "2020-12-31": {"train": DataFrame, "test": DataFrame, "report": DataFrame},
            "2021-12-31": {...},
        }
    """
    results = {}
    for split_date in split_dates:
        validation = run_train_test_validation(
            symbol=symbol,
            df=df,
            split_date=split_date,
            alpha_engine=alpha_engine,
            portfolio_engine=portfolio_engine,
            survival_engine=survival_engine,
            state_classifier=state_classifier,
            risk_budget_engine=risk_budget_engine,
            annualization_factor=annualization_factor,
            sequential_warmup_days=sequential_warmup_days,
            trend_ma_window=trend_ma_window,
            vol_target=vol_target,
            vol_window=vol_window,
            vol_max_leverage=vol_max_leverage,
            fixed_rebalance_weight=fixed_rebalance_weight,
            cppi_floor=cppi_floor,
            cppi_multiplier=cppi_multiplier,
            trailing_stop_loss=trailing_stop_loss,
            trailing_reentry_ma_window=trailing_reentry_ma_window,
        )
        report = build_overfitting_report(
            train_table=validation["train"],
            test_table=validation["test"],
        )
        results[split_date] = {
            "train": validation["train"],
            "test": validation["test"],
            "report": report,
        }
    return results


def _round_or_nan(value: float, digits: int) -> float:
    """NaN 이면 그대로, 아니면 digits 자리로 반올림한다."""
    if pd.isna(value):
        return value
    return round(float(value), digits)


def _format_calmar_display(value: float) -> str:
    """Calmar 값을 콘솔 출력용 문자열로 변환한다 (inf/nan 처리 포함)."""
    if pd.isna(value):
        return "N/A"

    value = float(value)
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return f"{value:.2f}"
