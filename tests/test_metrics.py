"""
test_metrics.py — 성과 지표 계산 단위 테스트

검증 대상: core/metrics.py (calculate_worst_rolling_loss)

테스트 항목:
  1. 최악 N일 누적 손실이 단순 합산이 아닌 복리(compounded) 계산을 사용하는지
     - 매일 -1% × 20일이면 단순 합산 = -20%이지만 복리 = 0.99^20 - 1 ≈ -18.21%
     - calculate_worst_rolling_loss는 복리 방식으로 계산해야 한다
"""

import pandas as pd
import pytest

from core.metrics import calculate_worst_rolling_loss


def test_worst_rolling_loss_uses_compounded_returns():
    """최악 20일 누적 손실이 복리 계산 결과(0.99^20 - 1)와 일치해야 한다.

    단순 합산(-0.01 × 20 = -0.20)과 복리(0.99^20 - 1 ≈ -0.1821)는 다르다.
    실제 수익률 계산에서는 복리가 정확하므로 복리 결과여야 한다.
    """
    returns = pd.Series([-0.01] * 20)

    result = calculate_worst_rolling_loss(returns, window=20)

    assert result == pytest.approx((0.99**20) - 1)
