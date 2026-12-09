"""
test_experiment_runner.py — 실험 결과 표시 형식 단위 테스트

검증 대상: runtime/experiment_runner.py (format_results_for_display)

테스트 항목:
  1. Calmar 비율이 NaN일 때 표 출력 시 "N/A" 문자열로 변환되는지
     - Flat 전략처럼 MDD=0인 경우 Calmar 계산 불가(0 나누기) → NaN
     - 결과 DataFrame에 NaN이 그대로 남으면 표 가독성이 떨어지므로 "N/A"로 치환해야 한다
"""

import pandas as pd

from runtime.experiment_runner import format_results_for_display


def test_format_results_for_display_calmar_nan_as_na():
    """Calmar 열에 NaN이 있으면 출력 표에서 "N/A" 문자열로 변환되어야 한다."""
    table = pd.DataFrame(
        {
            "Strategy": ["Flat"],
            "Calmar": [float("nan")],
        }
    )

    display = format_results_for_display(table)

    assert display["Calmar"].iloc[0] == "N/A"
