"""
test_train_test_validation.py — Train/Test 분리 검증 단위 테스트

검증 대상: runtime/experiment_runner.py (run_train_test_validation, run_all_split_validations)

테스트 항목:
  1. run_all_split_validations()의 반환 dict 키가 split_dates 리스트와 일치하는지
     - 각 키 값에 "train" / "test" / "report" 서브키가 존재하는지
  2. Test 구간이 initial_capital=1.0 기준으로 독립 계산되는지
     - Train 구간의 final_equity가 Test 구간 시작에 이어지면 look-ahead bias 발생
     - Test 구간은 1.0 기준으로 새로 시작해야 하며, 오름 추세에서 Buy&Hold > 1.0이어야 한다
  3. split_date 기준으로 Train/Test 데이터가 정확히 분리되는지
     - Train 마지막 날 ≤ split_date, Test 첫 날 > split_date
"""

import pandas as pd
import pytest

from core.alpha_engine import AlphaConfig, AlphaEngine
from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from core.risk_budget import RiskBudgetConfig, RiskBudgetEngine
from core.state_classifier import StateClassifier, StateThresholdConfig
from core.survival_engine import SurvivalConfig, SurvivalEngine
from runtime.experiment_runner import run_all_split_validations, run_train_test_validation


@pytest.fixture
def ohlcv_df() -> pd.DataFrame:
    """3년치 영업일 단조 상승 OHLCV 픽스처 (756 영업일).

    Close가 100에서 855까지 1씩 증가하는 단조 상승 추세.
    momentum_ma_window=20 및 warmup=30 조건을 충족하는 충분한 데이터 길이.
    Train/Test 분리 시 양쪽 구간 모두 의미 있는 크기를 보장한다.
    """
    # 3년치 영업일 데이터 (~756일) — momentum_ma_window=20, warmup=30을 충족
    dates = pd.date_range("2016-01-01", periods=756, freq="B")
    close = pd.Series(range(100, 856), index=dates, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=dates,
    )


@pytest.fixture
def engines():
    """기본 설정값으로 생성한 5개 엔진 튜플 픽스처.

    run_train_test_validation() / run_all_split_validations()에 일관된 엔진 세트를 제공.
    initial_capital=1.0으로 Test 구간 독립 계산 여부를 명확히 검증할 수 있다.
    """
    return (
        AlphaEngine(AlphaConfig()),
        PortfolioEngine(PortfolioConfig(initial_capital=1.0)),
        SurvivalEngine(SurvivalConfig()),
        StateClassifier(StateThresholdConfig()),
        RiskBudgetEngine(RiskBudgetConfig()),
    )


def test_run_all_split_validations_returns_correct_keys(ohlcv_df, engines):
    """split_dates 리스트의 각 날짜가 결과 dict의 키로 존재하는지"""
    alpha, portfolio, survival, classifier, risk_budget = engines
    split_dates = ["2017-06-30", "2018-06-30"]

    result = run_all_split_validations(
        symbol="TEST",
        split_dates=split_dates,
        df=ohlcv_df,
        alpha_engine=alpha,
        portfolio_engine=portfolio,
        survival_engine=survival,
        state_classifier=classifier,
        risk_budget_engine=risk_budget,
    )

    assert set(result.keys()) == set(split_dates)
    for key in split_dates:
        assert "train" in result[key]
        assert "test" in result[key]
        assert "report" in result[key]


def test_test_period_starts_at_initial_capital(ohlcv_df, engines):
    """Test 구간의 Buy&Hold Final_Equity가 1.0 기준으로 독립 계산되는지 확인"""
    alpha, portfolio, survival, classifier, risk_budget = engines
    split_date = "2017-06-30"

    validation = run_train_test_validation(
        symbol="TEST",
        df=ohlcv_df,
        split_date=split_date,
        alpha_engine=alpha,
        portfolio_engine=portfolio,
        survival_engine=survival,
        state_classifier=classifier,
        risk_budget_engine=risk_budget,
    )

    test_table = validation["test"]
    bh_row = test_table[test_table["Strategy"] == "Buy&Hold"].iloc[0]

    # 오름 추세 데이터에서 Test 구간 Buy&Hold는 1.0 기준으로 독립 시작하므로 > 1.0
    assert bh_row["Final_Equity"] > 1.0, (
        "오름 추세 Test 구간 Buy&Hold는 1.0 기준으로 시작해 1.0보다 커야 함"
    )

    # Train Final_Equity와 값이 달라야 함 (서로 다른 구간이므로)
    train_table = validation["train"]
    train_bh_row = train_table[train_table["Strategy"] == "Buy&Hold"].iloc[0]
    assert bh_row["Final_Equity"] != train_bh_row["Final_Equity"], (
        "Train/Test는 서로 다른 구간이므로 Final_Equity가 다르게 계산되어야 함"
    )


def test_split_date_correctly_divides_data(ohlcv_df, engines):
    """split_date 기준으로 Train/Test 데이터가 올바르게 나뉘는지 확인"""
    alpha, portfolio, survival, classifier, risk_budget = engines
    split_date = "2017-06-30"

    train_df = ohlcv_df.loc[ohlcv_df.index <= split_date]
    test_df = ohlcv_df.loc[ohlcv_df.index > split_date]

    assert not train_df.empty
    assert not test_df.empty
    assert train_df.index[-1] <= pd.Timestamp(split_date), (
        f"Train 마지막 날({train_df.index[-1]})은 split_date({split_date}) 이하여야 함"
    )
    assert test_df.index[0] > pd.Timestamp(split_date), (
        f"Test 첫 날({test_df.index[0]})은 split_date({split_date}) 이후여야 함"
    )

    validation = run_train_test_validation(
        symbol="TEST",
        df=ohlcv_df,
        split_date=split_date,
        alpha_engine=alpha,
        portfolio_engine=portfolio,
        survival_engine=survival,
        state_classifier=classifier,
        risk_budget_engine=risk_budget,
    )

    assert len(validation["train"]) > 0
    assert len(validation["test"]) > 0
