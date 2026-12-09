"""
main_backtest.py — 단일 심볼 백테스트 진입점

CLI에서 실행하는 단일 심볼 백테스트 스크립트.
run_experiment()로 전체 전략(베이스라인 포함)을 실행해 비교표를 콘솔에 출력하고
CSV로 저장한다. 시계열 그래프는 핵심 4전략(Buy&Hold, Alpha only, DD Rule,
Survival System)만 비교한다.

사용법:
  python main_backtest.py                     # 기본: SPY, settings.yaml 기간
  python main_backtest.py --symbol QQQ        # QQQ로 변경
  python main_backtest.py --start 2020-01-01  # 시작 날짜 오버라이드
  python main_backtest.py --config path.yaml  # 설정 파일 경로 변경

출력물:
  outputs/tables/results_{symbol}.csv
  outputs/figures/equity_{symbol}.png
  outputs/figures/drawdown_{symbol}.png
  outputs/figures/states_{symbol}.png
  outputs/figures/position_{symbol}.png
  outputs/figures/tuw_{symbol}.png
  outputs/figures/summary_{symbol}.png
"""

import argparse
import os

from config.app_config import build_engines, load_settings, load_symbol_data
from runtime.experiment_runner import (
    compare_strategies,
    format_results_for_display,
    run_experiment,
    save_results,
)
from visualization.plot_drawdown import plot_drawdown_comparison
from visualization.plot_equity import plot_equity_comparison
from visualization.plot_position import plot_position_comparison
from visualization.plot_states import plot_state_timeline
from visualization.plot_summary import plot_summary
from visualization.plot_tuw import plot_tuw_comparison


def save_plots(
    symbol: str, figure_dir: str, buy_and_hold, alpha_only, drawdown_rule, survival_system
) -> None:
    """핵심 4전략의 시계열 그래프 5종을 생성하고 figure_dir에 저장한다.

    생성 그래프:
      equity_{symbol}.png   : 4전략 자산 곡선 비교
      drawdown_{symbol}.png : 4전략 최대손실률 비교
      states_{symbol}.png   : Survival System 상태 타임라인
      position_{symbol}.png : Alpha 포지션 vs 최종 포지션 비교
      tuw_{symbol}.png      : 4전략 Time Under Water 비교
      (summary는 main()에서 별도 저장)
    """
    equity_dict = {
        "Buy&Hold": buy_and_hold.equity,
        "Alpha only": alpha_only.equity,
        "DD Rule": drawdown_rule.equity,
        "Survival System": survival_system.portfolio.equity,
    }
    plot_equity_comparison(equity_dict, symbol, figure_dir)
    plot_drawdown_comparison(equity_dict, symbol, figure_dir)
    plot_state_timeline(
        survival_system.portfolio.equity, survival_system.states, symbol, figure_dir
    )
    plot_position_comparison(
        survival_system.alpha_position,
        survival_system.final_position,
        survival_system.states,
        symbol,
        figure_dir,
    )
    plot_tuw_comparison(equity_dict, symbol, figure_dir)


def main():
    """CLI 진입점. 인자를 파싱하고 전체 백테스트 파이프라인을 실행한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    figure_dir = cfg["output"]["figure_dir"]
    table_dir = cfg["output"]["table_dir"]
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)

    # 데이터 로드 및 엔진 초기화
    df, data_config = load_symbol_data(cfg, args.symbol, args.start, args.end)
    alpha_engine, portfolio_engine, survival_engine, state_classifier, risk_budget_engine = (
        build_engines(cfg)
    )

    # 성과 지표 계산 및 출력
    results = run_experiment(
        args.symbol,
        df,
        alpha_engine,
        portfolio_engine,
        survival_engine,
        state_classifier,
        risk_budget_engine,
        annualization_factor=cfg["metrics"]["annualization_factor"],
        sequential_warmup_days=cfg["survival"].get("sequential_warmup_days", 30),
    )
    table = compare_strategies(results)

    print(f"=== {args.symbol} Backtest Results ({data_config.start} ~ {data_config.end}) ===")
    print(format_results_for_display(table).to_string(index=False))
    save_results({args.symbol: table}, output_dir=table_dir)
    plot_summary(table, figure_dir, args.symbol)

    # run_experiment()가 반환한 backtest_results로 그래프 저장 (전략 재실행 없음)
    backtest_results = results["backtest_results"]
    save_plots(
        args.symbol,
        figure_dir,
        backtest_results["Buy&Hold"],
        backtest_results["Alpha only"],
        backtest_results["DD Rule"],
        backtest_results["Survival System"],
    )

    print("Complete: results saved under outputs/")


if __name__ == "__main__":
    main()
