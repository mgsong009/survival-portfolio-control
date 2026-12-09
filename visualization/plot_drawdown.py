"""
plot_drawdown.py — 최대손실률(Drawdown) 비교 그래프 모듈

4가지 전략의 drawdown 시계열을 비교한다.
Survival System은 영역을 채워(fill_between) 방어 효과를 시각적으로 강조한다.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "Buy&Hold": "gray",
    "Alpha only": "blue",
    "DD Rule": "orange",
    "Survival System": "green",
}


def plot_drawdown_comparison(
    equity_dict: dict[str, pd.Series],
    symbol: str,
    save_path: str = "outputs/figures",
) -> None:
    """4전략 drawdown 시계열을 비교하는 그래프를 저장한다.

    Survival System의 drawdown 영역을 fill_between으로 음영 처리하여
    손실 방어 특성을 강조한다.

    출력 파일: {save_path}/drawdown_{symbol}.png
    """
    os.makedirs(save_path, exist_ok=True)

    plt.figure(figsize=(14, 8))
    for name, equity in equity_dict.items():
        drawdown = equity / equity.cummax() - 1
        color = COLORS.get(name)
        plt.plot(drawdown.index, drawdown.values, label=name, color=color)
        if name == "Survival System":
            # Survival System만 영역 채우기로 손실 구간을 강조
            plt.fill_between(
                drawdown.index,
                drawdown.values,
                0,
                color=color,
                alpha=0.15,
            )

    plt.title(f"{symbol} - Drawdown Comparison")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.ylim(top=0)  # y축 최대값을 0으로 고정 (음수 영역만 표시)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"drawdown_{symbol}.png"), dpi=150)
    plt.close()
