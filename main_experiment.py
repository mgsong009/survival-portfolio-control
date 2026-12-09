"""
main_experiment.py — 전체 비교 실험 및 검증 진입점

settings.yaml에 정의된 모든 심볼에 대해 전체 전략(Buy&Hold, Trend Filter, Vol Target,
CPPI, Trailing Stop, Fixed Rebalance, Alpha only, DD Rule, Survival System)을 비교하고,
설정에 따라 아래 단계를 순서대로 실행한다.

  1. Optuna 튜닝 (tuning.enabled)       : walkforward 기반 목적함수로 최적 파라미터 탐색 후 cfg에 반영
  2. 심볼별 전체 기간 실험               : 비교표, 그래프, 유의성 검정(significance.enabled),
                                          진단(ablation / cost sensitivity / period / survival score)
  3. 계좌 단위 집계 (심볼 2개 이상)      : 심볼별 수익률을 동일 가중 평균
  4. Train/Test 분리 검증 (data.split_dates)
  5. Walkforward 검증 (data.walkforward)
  6. Parameter Sweep (data.sweep.enabled)
  7. 대시보드 데이터 생성                : frontend/public/dashboard_data.json 갱신

DB_ENABLED=1 환경변수를 설정하면 결과를 MySQL에도 저장한다 (config/db_config.py 참고).

사용법:
  python main_experiment.py

출력물 (outputs/tables, outputs/figures):
  tables/results_{symbol}.csv                        : 전체 기간 비교표
  tables/significance_{symbol}.csv                   : 유의성 검정
  tables/ablation_{symbol}.csv, cost_sensitivity_{symbol}.csv,
  tables/period_analysis_{symbol}.csv, survival_score_ablation_{symbol}.csv
  tables/account_results.csv                         : 계좌 단위 집계
  tables/train_{start}to{split}_{symbol}.csv, test_{split+1}to{end}_{symbol}.csv,
  tables/overfitting_report_{split}split_{symbol}.csv
  tables/walkforward_report_{symbol}.csv
  tables/sweep_{param_path}_{symbol}.csv
  tables/tuning_trials.csv, tuning_best.json, tuning_recommended_ranges.csv
  figures/summary_{symbol}.png, equity/drawdown/states/position/tuw_{symbol}.png
  figures/account_{metric}.png, tuning_corr_heatmap.png
  frontend/public/dashboard_data.json                : 대시보드 데이터 (report/build_dashboard_data.py)
"""

import json
import os

import matplotlib
import pandas as pd
from dotenv import load_dotenv

matplotlib.use("Agg")

from config.app_config import build_engines, build_symbol_data_config, load_settings
from config.db_config import get_db_config
from core.metrics import summarize_performance
from data.dataset_builder import DatasetBuilder
from db.db_writer import (
    get_connection,
    insert_experiment,
    insert_significance_tests,
    insert_strategy_results,
    insert_sweep_results,
    insert_tuning_best,
    insert_tuning_trials,
    insert_walkforward_reports,
)
from main_backtest import save_plots
from report.build_dashboard_data import build_dashboard_data
from runtime.diagnostic_runner import (
    run_ablation_study,
    run_cost_sensitivity,
    run_period_regime_analysis,
    run_survival_score_ablation,
)
from runtime.experiment_runner import (
    compare_strategies,
    format_results_for_display,
    run_all_split_validations,
    run_experiment,
    run_significance_tests,
    run_walkforward_validation,
    save_results,
)
from runtime.hyperparameter_tuning import (
    build_correlation_heatmap,
    recommend_param_ranges,
    run_optuna_tuning,
)
from runtime.parameter_sweep import run_parameter_sweep
from visualization.plot_account_summary import plot_account_summary
from visualization.plot_summary import plot_summary

# 대시보드가 읽는 정적 JSON (frontend/public 은 빌드 시 그대로 복사된다)
DASHBOARD_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "frontend", "public", "dashboard_data.json"
)


def _strategy_kwargs(cfg: dict, baseline_cfg: dict) -> dict:
    """run_experiment / split / walkforward 검증에 공통으로 넘기는 키워드 인자."""
    return {
        "annualization_factor": cfg["metrics"]["annualization_factor"],
        "sequential_warmup_days": cfg["survival"].get("sequential_warmup_days", 30),
        "trend_ma_window": baseline_cfg.get("trend_ma_window", 50),
        "vol_target": baseline_cfg.get("vol_target", 0.10),
        "vol_window": baseline_cfg.get("vol_window", 20),
        "vol_max_leverage": baseline_cfg.get("vol_max_leverage", 1.0),
        "fixed_rebalance_weight": baseline_cfg.get("fixed_rebalance_weight", 0.6),
        "cppi_floor": baseline_cfg.get("cppi_floor", 0.8),
        "cppi_multiplier": baseline_cfg.get("cppi_multiplier", 3.0),
        "trailing_stop_loss": baseline_cfg.get("trailing_stop_loss", 0.10),
        "trailing_reentry_ma_window": baseline_cfg.get("trailing_reentry_ma_window", 20),
    }


def _engine_kwargs(cfg: dict) -> dict:
    """build_engines() 결과를 키워드 인자 dict로 반환한다 (호출마다 새 인스턴스)."""
    (
        alpha_engine,
        portfolio_engine,
        survival_engine,
        state_classifier,
        risk_budget_engine,
    ) = build_engines(cfg)
    return {
        "alpha_engine": alpha_engine,
        "portfolio_engine": portfolio_engine,
        "survival_engine": survival_engine,
        "state_classifier": state_classifier,
        "risk_budget_engine": risk_budget_engine,
    }


def _print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f" {title}")
    print(f"{'=' * 60}")


def _run_tuning(
    cfg, tuning_cfg, symbols, data_dict, data_config, table_dir, figure_dir, db_conn
) -> None:
    """Optuna 튜닝 결과를 저장하고, 최적 파라미터를 cfg에 직접 반영한다."""
    trials_df, best_row = run_optuna_tuning(symbols, data_dict, cfg, tuning_cfg)

    trials_path = os.path.join(table_dir, "tuning_trials.csv")
    best_path = os.path.join(table_dir, "tuning_best.json")
    trials_df.to_csv(trials_path, index=False)
    with open(best_path, "w", encoding="utf-8") as file:
        file.write(json.dumps(best_row, ensure_ascii=True, indent=2))

    heatmap_path = os.path.join(figure_dir, "tuning_corr_heatmap.png")
    build_correlation_heatmap(trials_df, heatmap_path)

    ranges = recommend_param_ranges(trials_df, top_frac=0.2)
    ranges_path = os.path.join(table_dir, "tuning_recommended_ranges.csv")
    if not ranges.empty:
        ranges.to_csv(ranges_path, index=False)

    if db_conn is not None:
        # 튜닝 결과는 특정 심볼에 속하지 않으므로 symbol="TUNING"으로 별도 experiment 행을 만든다
        tuning_exp_id = insert_experiment(
            db_conn,
            symbol="TUNING",
            data_start=data_config.start,
            data_end=data_config.end,
            annualization_factor=cfg["metrics"]["annualization_factor"],
            config=cfg,
        )
        insert_tuning_trials(db_conn, tuning_exp_id, trials_df)
        insert_tuning_best(db_conn, tuning_exp_id, best_row)

    # "survival.fragility_window" 같은 점 경로를 따라 cfg를 덮어쓴다
    if best_row.get("Params_JSON"):
        best_params = json.loads(best_row["Params_JSON"])
        for path, value in best_params.items():
            keys = path.split(".")
            target = cfg
            for key in keys[:-1]:
                target = target.setdefault(key, {})
            target[keys[-1]] = value


def _run_symbol_experiments(
    cfg,
    section_cfgs,
    symbols,
    data_dict,
    data_config,
    table_dir,
    figure_dir,
    db_conn,
):
    """심볼별 전체 기간 실험, 유의성 검정, 진단을 실행한다.

    Returns:
        (table_results, account_strategy_returns, experiment_id)
        experiment_id는 마지막 심볼의 DB experiment id (DB 미사용 시 None).
    """
    baseline_cfg = section_cfgs["baseline"]
    significance_cfg = section_cfgs["significance"]
    diagnostics_cfg = section_cfgs["diagnostics"]

    table_results = {}
    account_strategy_returns: dict[str, list[pd.Series]] = {}
    experiment_id = None

    for symbol in symbols:
        df = data_dict[symbol]
        # 심볼별로 엔진을 새로 생성 (상태 공유 방지)
        results = run_experiment(
            symbol, df, *build_engines(cfg), **_strategy_kwargs(cfg, baseline_cfg)
        )
        for strategy, returns in results["strategy_returns"].items():
            account_strategy_returns.setdefault(strategy, []).append(returns)
        table = compare_strategies(results)
        table_results[symbol] = table
        plot_summary(table, figure_dir, symbol)

        if db_conn is not None:
            experiment_id = insert_experiment(
                db_conn,
                symbol=symbol,
                data_start=data_config.start,
                data_end=data_config.end,
                annualization_factor=cfg["metrics"]["annualization_factor"],
                config=cfg,
            )
            insert_strategy_results(db_conn, experiment_id, table)

        # run_experiment()가 반환한 backtest_results로 그래프 저장 (전략 재실행 없음)
        backtest_results = results["backtest_results"]
        save_plots(
            symbol,
            figure_dir,
            backtest_results["Buy&Hold"],
            backtest_results["Alpha only"],
            backtest_results["DD Rule"],
            backtest_results["Survival System"],
        )

        print(f"=== {symbol} Experiment Results ({data_config.start} ~ {data_config.end}) ===")
        print(format_results_for_display(table).to_string(index=False))

        if significance_cfg.get("enabled", False):
            sig_table = run_significance_tests(
                results["strategy_returns"],
                method=significance_cfg.get("method", "permutation"),
                n_iter=significance_cfg.get("n_iter", 2000),
                block_size=significance_cfg.get("block_size", 20),
                compare_to=significance_cfg.get("compare_to", "Survival System"),
                seed=significance_cfg.get("seed", 42),
            )
            sig_path = os.path.join(table_dir, f"significance_{symbol}.csv")
            sig_table.to_csv(sig_path, index=False)
            print(f"[Significance] Saved: {sig_path}")
            if db_conn is not None:
                insert_significance_tests(db_conn, experiment_id, sig_table)

        if diagnostics_cfg.get("enabled", True):
            diagnostics = {
                f"ablation_{symbol}.csv": run_ablation_study(symbol, df, cfg),
                f"cost_sensitivity_{symbol}.csv": run_cost_sensitivity(symbol, df, cfg),
                f"period_analysis_{symbol}.csv": run_period_regime_analysis(symbol, df, cfg),
                f"survival_score_ablation_{symbol}.csv": run_survival_score_ablation(
                    symbol, df, cfg
                ),
            }
            for filename, diagnostic_table in diagnostics.items():
                if diagnostic_table.empty:
                    continue
                diagnostic_path = os.path.join(table_dir, filename)
                diagnostic_table.to_csv(diagnostic_path, index=False)
                print(f"[Diagnostics] Saved: {diagnostic_path}")

    return table_results, account_strategy_returns, experiment_id


def _save_account_results(cfg, account_strategy_returns, table_dir, figure_dir) -> None:
    """심볼별 일간 수익률을 동일 가중 평균하여 계좌 단위 성과표를 저장한다."""
    account_rows = []
    for strategy, series_list in account_strategy_returns.items():
        # 거래일이 다른 심볼은 해당 날짜 수익률을 0으로 본다
        aligned = pd.concat(series_list, axis=1).fillna(0.0)
        account_returns = aligned.mean(axis=1)
        account_equity = cfg["portfolio"]["initial_capital"] * (1 + account_returns).cumprod()

        metrics = summarize_performance(
            account_equity,
            account_returns,
            annualization_factor=cfg["metrics"]["annualization_factor"],
            strategy_name=strategy,
        )
        account_rows.append(
            {
                "Strategy": strategy,
                "CAGR": metrics["cagr"],
                "Volatility": metrics["volatility"],
                "Sharpe": metrics["sharpe"],
                "MDD": metrics["max_drawdown"],
                "Max_TUW": metrics["max_tuw"],
                "Calmar": metrics["calmar"],
                "Worst_20d": metrics["worst_20d_loss"],
                "Final_Equity": metrics["final_equity"],
            }
        )

    account_table = pd.DataFrame(account_rows)
    account_table_path = os.path.join(table_dir, "account_results.csv")
    account_table.to_csv(account_table_path, index=False)
    plot_account_summary(account_table, figure_dir)
    print(f"\n[Account-level] Saved: {account_table_path}")


def _run_split_validations(cfg, baseline_cfg, symbols, data_dict, split_dates, table_dir) -> None:
    """split_dates 기준 Train/Test 분리 검증 결과를 출력하고 CSV로 저장한다."""
    _print_section("TRAIN/TEST VALIDATION RESULTS")
    for symbol in symbols:
        df = data_dict[symbol]
        data_start_year = df.index[0].year
        data_end_year = df.index[-1].year

        all_validations = run_all_split_validations(
            symbol=symbol,
            split_dates=split_dates,
            df=df,
            **_engine_kwargs(cfg),
            **_strategy_kwargs(cfg, baseline_cfg),
        )

        # Split 레이블: 2개이면 A/B, 그 외이면 1/2/3...
        split_labels = (
            {
                split_dates[0]: "A",
                split_dates[1]: "B",
            }
            if len(split_dates) == 2
            else {d: str(i + 1) for i, d in enumerate(split_dates)}
        )

        for split_date, val in all_validations.items():
            train_end_year = int(split_date[:4])
            test_start_year = train_end_year + 1
            label = split_labels.get(split_date, split_date[:4])

            print(
                f"\n---- Split {label}: Train {data_start_year}-{train_end_year} / Test {test_start_year}-{data_end_year} ({symbol}) ----"
            )
            print(f"\n[Train {data_start_year}~{train_end_year}]")
            print(format_results_for_display(val["train"]).to_string(index=False))
            print(f"\n[Test {test_start_year}~{data_end_year}]")
            print(format_results_for_display(val["test"]).to_string(index=False))
            print("\n[Overfitting Report]")
            print(val["report"].to_string(index=False))

            train_file = f"train_{data_start_year}to{train_end_year}_{symbol}.csv"
            test_file = f"test_{test_start_year}to{data_end_year}_{symbol}.csv"
            report_file = f"overfitting_report_{train_end_year}split_{symbol}.csv"

            train_path = os.path.join(table_dir, train_file)
            test_path = os.path.join(table_dir, test_file)
            report_path = os.path.join(table_dir, report_file)
            val["train"].to_csv(train_path, index=False)
            val["test"].to_csv(test_path, index=False)
            val["report"].to_csv(report_path, index=False)
            print(f"Saved: {train_path}, {test_path}, {report_path}")


def _run_walkforward(
    cfg, baseline_cfg, symbols, data_dict, walkforward_cfg, table_dir, db_conn, experiment_id
) -> None:
    """심볼별 walkforward 검증 리포트를 출력하고 CSV(및 DB)로 저장한다."""
    _print_section("WALKFORWARD VALIDATION RESULTS")
    train_years = walkforward_cfg.get("train_years", 3)
    test_years = walkforward_cfg.get("test_years", 1)

    for symbol in symbols:
        wf_report = run_walkforward_validation(
            symbol=symbol,
            df=data_dict[symbol],
            **_engine_kwargs(cfg),
            train_years=train_years,
            test_years=test_years,
            **_strategy_kwargs(cfg, baseline_cfg),
        )

        if not wf_report.empty:
            print(f"[Walkforward Report - {symbol}] (Train: {train_years}y, Test: {test_years}y)")
            print(format_results_for_display(wf_report).to_string(index=False))

            wf_path = os.path.join(table_dir, f"walkforward_report_{symbol}.csv")
            wf_report.to_csv(wf_path, index=False)
            print(f"Saved Walkforward report: {wf_path}")
            if db_conn is not None:
                insert_walkforward_reports(db_conn, experiment_id, wf_report)


def _run_sweeps(cfg, symbols, data_dict, sweep_cfg, table_dir, db_conn, experiment_id) -> None:
    """설정된 파라미터별 sweep 결과를 출력하고 CSV(및 DB)로 저장한다."""
    _print_section("PARAMETER SWEEP RESULTS")
    params_to_sweep = sweep_cfg.get("parameters", [])

    for symbol in symbols:
        df = data_dict[symbol]
        for param in params_to_sweep:
            param_path = param["path"]
            param_values = param["values"]

            print(f"\nSweeping {param_path} for {symbol}...")
            sweep_result = run_parameter_sweep(
                symbol=symbol,
                df=df,
                base_cfg=cfg,
                param_path=param_path,
                param_values=param_values,
            )

            print(format_results_for_display(sweep_result).to_string(index=False))

            sweep_file = f"sweep_{param_path.replace('.', '_')}_{symbol}.csv"
            sweep_path = os.path.join(table_dir, sweep_file)
            sweep_result.to_csv(sweep_path, index=False)
            print(f"Saved Sweep report: {sweep_path}")
            if db_conn is not None:
                insert_sweep_results(db_conn, experiment_id, sweep_result)


def main():
    """CLI 진입점. YAML 설정을 읽어 전체 실험 파이프라인을 실행한다."""
    load_dotenv()
    cfg = load_settings("config/settings.yaml")
    figure_dir = cfg["output"]["figure_dir"]
    table_dir = cfg["output"]["table_dir"]
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)

    symbols = cfg["data"]["symbols"]
    # 섹션 dict는 튜닝 전에 꺼내 둔다 (튜닝이 새로 만든 섹션은 기본값으로 처리됨)
    section_cfgs = {
        "baseline": cfg.get("baseline", {}),
        "significance": cfg.get("significance", {}),
        "diagnostics": cfg.get("diagnostics", {}),
    }
    tuning_cfg = cfg.get("tuning", {})
    db_enabled = os.getenv("DB_ENABLED", "0") == "1"
    # 모든 심볼을 한 번에 다운로드/캐싱 (반복 네트워크 요청 방지)
    data_config = build_symbol_data_config(cfg, symbols)
    data_dict = DatasetBuilder(data_config).get_all()

    db_conn = get_connection(get_db_config()) if db_enabled else None

    # 튜닝이 켜져 있으면 이후 모든 실험은 튜닝된 cfg로 실행된다
    if tuning_cfg.get("enabled", False):
        _run_tuning(
            cfg, tuning_cfg, symbols, data_dict, data_config, table_dir, figure_dir, db_conn
        )

    table_results, account_strategy_returns, experiment_id = _run_symbol_experiments(
        cfg, section_cfgs, symbols, data_dict, data_config, table_dir, figure_dir, db_conn
    )
    save_results(table_results, output_dir=table_dir)

    if len(symbols) > 1 and account_strategy_returns:
        _save_account_results(cfg, account_strategy_returns, table_dir, figure_dir)

    split_dates = cfg["data"].get("split_dates", [])
    if split_dates:
        _run_split_validations(
            cfg, section_cfgs["baseline"], symbols, data_dict, split_dates, table_dir
        )

    # 주의: walkforward/sweep 결과는 DB에서 마지막 심볼의 experiment_id에 연결된다
    walkforward_cfg = cfg["data"].get("walkforward", {})
    if walkforward_cfg:
        _run_walkforward(
            cfg,
            section_cfgs["baseline"],
            symbols,
            data_dict,
            walkforward_cfg,
            table_dir,
            db_conn,
            experiment_id,
        )

    sweep_cfg = cfg["data"].get("sweep", {})
    if sweep_cfg.get("enabled", False):
        _run_sweeps(cfg, symbols, data_dict, sweep_cfg, table_dir, db_conn, experiment_id)

    if db_conn is not None:
        db_conn.close()

    # 대시보드 JSON 을 이번 실행 결과(튜닝된 cfg, 방금 저장한 CSV)로 갱신한다
    _print_section("DASHBOARD DATA")
    build_dashboard_data(cfg, data_dict, table_dir, DASHBOARD_DATA_PATH)

    print(f"\nComplete: processed {len(symbols)} symbols")


if __name__ == "__main__":
    main()
