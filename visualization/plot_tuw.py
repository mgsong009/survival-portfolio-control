"""
plot_tuw.py — Time Under Water(TUW) 비교 그래프 모듈

4가지 전략의 TUW(신고점 미경신 연속 기간) 시계열을 비교한다.
TUW가 낮을수록 빠르게 손실에서 회복하는 전략이다.

TUW 계산은 각 전략의 equity에서 직접 수행한다(SurvivalEngine 불필요).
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


def plot_tuw_comparison(
    equity_dict: dict[str, pd.Series],
    symbol: str,
    save_path: str = "outputs/figures",
) -> None:
    """4전략의 TUW 시계열을 비교하는 그래프를 저장한다.

    출력 파일: {save_path}/tuw_{symbol}.png
    """
    os.makedirs(save_path, exist_ok=True)

    plt.figure(figsize=(14, 8))
    for name, equity in equity_dict.items():
        tuw = _calculate_tuw(equity)
        plt.plot(tuw.index, tuw.values, label=name, color=COLORS.get(name))

    plt.title(f"{symbol} - Time Under Water Comparison")
    plt.xlabel("Date")
    plt.ylabel("TUW")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"tuw_{symbol}.png"), dpi=150)
    plt.close()


def _calculate_tuw(equity: pd.Series) -> pd.Series:
    """equity 시계열에서 TUW를 계산한다.

    SurvivalEngine.compute_tuw()와 동일한 로직.
    시각화 모듈이 core에 의존하지 않도록 독립 구현됨.
    """
    tuw = pd.Series(0, index=equity.index, dtype=int)
    if len(equity) == 0:
        return tuw

    running_peak = equity.iloc[0]
    for i in range(1, len(equity)):
        if equity.iloc[i] >= running_peak:
            running_peak = equity.iloc[i]
            tuw.iloc[i] = 0
        else:
            tuw.iloc[i] = tuw.iloc[i - 1] + 1
    return tuw
