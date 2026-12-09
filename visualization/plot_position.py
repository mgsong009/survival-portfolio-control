"""
plot_position.py — 포지션 비교 그래프 모듈

두 개의 서브플롯으로 구성된다:
  위 패널: Alpha 신호 원본 포지션 (위험 조정 전)
  아래 패널: 위험 예산 적용 후 최종 포지션 + 상태 배경색

상태 배경색(fill_between)으로 각 시점의 상태를 직관적으로 확인할 수 있다.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

# 상태별 배경색 (StateClassifier의 4가지 상태와 대응)
STATE_COLORS = {
    "Normal": "lightgreen",
    "Warning": "yellow",
    "Defense": "lightcoral",
    "Recovery": "lightskyblue",
}


def plot_position_comparison(
    alpha_position: pd.Series,
    final_position: pd.Series,
    states: pd.Series,
    symbol: str,
    save_path: str = "outputs/figures",
) -> None:
    """Alpha 포지션 vs 최종 포지션을 상태 배경과 함께 그린다.

    Args:
        alpha_position : 위험 조정 전 Alpha 신호 포지션.
        final_position : risk_budget 적용 후 최종 포지션.
        states         : 날짜별 상태 Series.
        symbol         : 티커 심볼.
        save_path      : 저장 경로.

    출력 파일: {save_path}/position_{symbol}.png
    """
    os.makedirs(save_path, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # 위 패널: Alpha 원본 포지션 (위험 관리 미적용)
    axes[0].plot(alpha_position.index, alpha_position.values, color="blue", label="Alpha Position")
    axes[0].set_title(f"{symbol} - Position Comparison")
    axes[0].set_ylabel("Alpha")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 아래 패널: 상태 배경 + 최종 포지션
    for state, color in STATE_COLORS.items():
        mask = states == state
        # Defense는 더 진하게(alpha=0.18), 나머지는 연하게(alpha=0.08)
        alpha = 0.18 if state == "Defense" else 0.08
        axes[1].fill_between(
            states.index,
            0,
            1,
            where=mask.values,
            color=color,
            alpha=alpha,
            step="post",
        )

    axes[1].plot(final_position.index, final_position.values, color="green", label="Final Position")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Final")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"position_{symbol}.png"), dpi=150)
    plt.close()
