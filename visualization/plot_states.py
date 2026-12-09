"""
plot_states.py — 상태 타임라인 그래프 모듈

두 개의 서브플롯으로 구성된다:
  위 패널: Survival System의 equity 곡선
  아래 패널: 날짜별 상태를 컬러 영역으로 표시한 타임라인

equity 곡선과 상태 변화를 나란히 보여주어
언제 어떤 상태로 전환되었는지 직관적으로 파악할 수 있다.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

STATE_COLORS = {
    "Normal": "lightgreen",
    "Warning": "yellow",
    "Defense": "lightcoral",
    "Recovery": "lightskyblue",
}


def plot_state_timeline(
    equity: pd.Series,
    states: pd.Series,
    symbol: str,
    save_path: str = "outputs/figures",
) -> None:
    """Equity 곡선 아래에 상태 타임라인을 그린다.

    Args:
        equity    : Survival System equity Series.
        states    : 날짜별 상태 Series (Normal/Warning/Defense/Recovery).
        symbol    : 티커 심볼.
        save_path : 저장 경로.

    출력 파일: {save_path}/states_{symbol}.png
    """
    os.makedirs(save_path, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # 위 패널: Survival System equity 곡선
    axes[0].plot(equity.index, equity.values, color="green", label="Equity")
    axes[0].set_title(f"{symbol} - State Timeline")
    axes[0].set_ylabel("Equity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 아래 패널: 상태 타임라인 (각 상태를 색상으로 구분)
    for state, color in STATE_COLORS.items():
        mask = states == state
        axes[1].fill_between(
            states.index,
            0,
            1,
            where=mask.values,
            color=color,
            alpha=0.7,
            step="post",
            label=state,
        )

    axes[1].set_ylim(0, 1)
    axes[1].set_yticks([])  # y축 눈금 불필요 (범주형 영역)
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("State")
    axes[1].legend(loc="upper left", ncol=4)
    axes[1].grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"states_{symbol}.png"), dpi=150)
    plt.close()
