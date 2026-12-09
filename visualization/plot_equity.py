"""
plot_equity.py — 자산 곡선(Equity Curve) 비교 그래프 모듈

4가지 전략의 누적 자산 곡선을 하나의 그래프에 겹쳐 그린다.
범례에 최종 수익률(%)을 함께 표시하여 한눈에 비교할 수 있게 한다.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

# 전략별 고정 색상 (다른 그래프와 일관성 유지)
COLORS = {
    "Buy&Hold": "gray",
    "Alpha only": "blue",
    "DD Rule": "orange",
    "Survival System": "green",
}


def plot_equity_comparison(
    equity_dict: dict[str, pd.Series],
    symbol: str,
    save_path: str = "outputs/figures",
) -> None:
    """4전략 자산 곡선을 비교하는 그래프를 저장한다.

    Args:
        equity_dict : {"전략명": equity Series} 딕셔너리.
        symbol      : 티커 심볼 (그래프 제목에 사용).
        save_path   : 그래프 저장 디렉토리.

    출력 파일: {save_path}/equity_{symbol}.png
    """
    os.makedirs(save_path, exist_ok=True)

    plt.figure(figsize=(14, 8))
    for name, equity in equity_dict.items():
        # 최종 수익률을 범례에 포함하여 결과를 직관적으로 보여줌
        final_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
        label = f"{name} ({final_return:.1f}%)"
        plt.plot(equity.index, equity.values, label=label, color=COLORS.get(name))

    plt.title(f"{symbol} - Equity Curve Comparison")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"equity_{symbol}.png"), dpi=150)
    plt.close()
