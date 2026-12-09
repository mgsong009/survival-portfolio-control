"""
plot_summary.py — 성과 지표 요약 막대 그래프 모듈

전략별 주요 지표(CAGR, MDD, Sharpe, Max_TUW)를
2×2 서브플롯 막대 그래프로 요약한다.

run_experiment() 결과의 dict 또는 compare_strategies() 결과의 DataFrame을
모두 입력으로 받을 수 있다.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd


def plot_summary(results_dict: dict, output_dir: str, symbol: str) -> None:
    """전략별 성과 지표를 2×2 막대 그래프로 요약하여 저장한다.

    Args:
        results_dict : run_experiment() 반환 dict 또는 compare_strategies() DataFrame.
        output_dir   : 저장 디렉토리.
        symbol       : 티커 심볼.

    출력 파일: {output_dir}/summary_{symbol}.png
    """
    table = _coerce_results_table(results_dict)
    os.makedirs(output_dir, exist_ok=True)

    metrics = [
        ("CAGR", "CAGR"),
        ("MDD", "Max Drawdown"),
        ("Sharpe", "Sharpe Ratio"),
        ("Max_TUW", "Max TUW"),
    ]
    # 색상 수보다 전략이 많으면 matplotlib이 색상을 순환 적용한다
    colors = ["gray", "tab:blue", "tab:orange", "tab:green"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for ax, (column, title) in zip(axes, metrics, strict=True):
        ax.bar(table["Strategy"], table[column], color=colors[: len(table)])
        ax.set_title(f"{symbol} - {title}")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    output_path = os.path.join(output_dir, f"summary_{symbol}.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _coerce_results_table(results_dict: dict) -> pd.DataFrame:
    """입력이 DataFrame이면 그대로, dict이면 표준 형식으로 변환한다.

    run_experiment()의 결과 dict와 compare_strategies()의 DataFrame을
    모두 지원하기 위한 호환 처리 함수.
    """
    if isinstance(results_dict, pd.DataFrame):
        return results_dict.copy()

    rows = []
    for strategy, metrics in results_dict.items():
        # 메타 키("symbol", "survival_detail") 건너뜀
        if strategy in {"symbol", "survival_detail"}:
            continue
        if not isinstance(metrics, dict):
            continue

        rows.append(
            {
                "Strategy": strategy,
                # 키 이름이 소문자(run_experiment 결과) 또는 대문자(compare 결과)일 수 있음
                "CAGR": metrics.get("cagr", metrics.get("CAGR")),
                "MDD": metrics.get("max_drawdown", metrics.get("MDD")),
                "Sharpe": metrics.get("sharpe", metrics.get("Sharpe")),
                "Max_TUW": metrics.get("max_tuw", metrics.get("Max_TUW")),
            }
        )

    return pd.DataFrame(rows)
