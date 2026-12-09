"""
test_state_store_paper_runner.py — StateStore / PaperTradingRunner 단위 테스트

검증 대상:
  - state/state_store.py (StateStore)
  - runtime/paper_trading_runner.py (PaperTradingRunner)

테스트 항목:
  1. StateStore 초기 로드 시 기본값 {"last_state": "Normal", "last_equity": 1.0}을 반환하는지
     - 파일이 없을 때 기본값을 반환하고, update() 후 JSON에 영속화되는지
  2. PaperTradingRunner.run_once()가 주문 없이 정상 실행되는지
     - 최신 데이터 다운로드를 monkeypatch로 대체하여 외부 의존성 제거
     - 결과 dict에 symbol / state / final_position 키가 존재하고 범위가 유효한지
     - 실행 후 paper_trading_log.csv가 생성되고 state가 StateStore에 저장되는지
"""

import os

import pandas as pd

from core.alpha_engine import AlphaEngine
from core.risk_budget import RiskBudgetEngine
from core.state_classifier import StateClassifier
from core.survival_engine import SurvivalEngine
from runtime.paper_trading_runner import PaperTradingRunner
from state.state_store import StateStore


def test_state_store_default_and_update(tmp_path):
    """StateStore가 기본값 로드 → update → JSON 영속화 → 재로드를 올바르게 수행하는지 검증한다.

    tmp_path를 사용해 테스트마다 독립적인 임시 파일 경로를 생성한다.
    """
    path = tmp_path / "state.json"
    store = StateStore(str(path))

    assert store.load() == {"last_state": "Normal", "last_equity": 1.0}

    store.update("Warning", 1.25)

    loaded = store.load()
    assert loaded["last_state"] == "Warning"
    assert loaded["last_equity"] == 1.25
    assert "last_update" in loaded
    assert store.get_previous_state() == "Warning"


def test_paper_trading_runner_run_once_without_orders(tmp_path, monkeypatch):
    """PaperTradingRunner.run_once()가 외부 주문 없이 정상 실행되고 결과를 기록하는지 검증한다.

    _download_latest_data()를 오버라이드하여 실제 API 호출 없이 테스트한다.
    실행 후 log CSV 파일이 생성되고 StateStore에 최신 상태가 저장되어야 한다.
    """
    state_path = tmp_path / "state.json"
    store = StateStore(str(state_path))
    store.update("Warning", 1.0)

    log_path = "outputs/logs/paper_trading_log.csv"
    if os.path.exists(log_path):
        os.remove(log_path)

    dates = pd.date_range("2024-01-01", periods=80)
    close = pd.Series([100 + i * 0.2 for i in range(80)], index=dates)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=dates,
    )

    class TestRunner(PaperTradingRunner):
        def _download_latest_data(self):
            return df.tail(60)

    runner = TestRunner(
        "SPY",
        AlphaEngine(),
        SurvivalEngine(),
        StateClassifier(),
        RiskBudgetEngine(),
        store,
    )

    result = runner.run_once()

    assert result["symbol"] == "SPY"
    assert result["state"] in ["Normal", "Warning", "Defense", "Recovery"]
    assert 0.0 <= result["final_position"] <= 1.0
    assert os.path.exists(log_path)
    assert store.get_previous_state() == result["state"]
