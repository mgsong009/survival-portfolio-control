"""
test_dashboard_builder.py — 대시보드 JSON 생성 단위 테스트

검증 대상: report/build_dashboard_data.py (build_dashboard_data)

테스트 항목:
  1. 합성 가격으로 main_experiment 와 같은 CSV 를 만든 뒤 JSON 을 생성하면
     - KPI 가 results_{symbol}.csv / account_results.csv 의 Survival System 행과 같고
     - 재실행한 equity 의 마지막 값이 CSV 의 Final_Equity 와 같으며
     - Account 에는 상태 시계열이 없고, 튜닝 CSV 가 없으면 tuning 키가 없어야 한다
  2. 저장된 파일은 NaN 없이 표준 JSON 으로 읽혀야 한다
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from config.app_config import build_engines, load_settings
from main_experiment import _save_account_results, _strategy_kwargs
from report.build_dashboard_data import build_dashboard_data
from runtime.experiment_runner import compare_strategies, run_experiment, save_results

SETTINGS = os.path.join(os.path.dirname(__file__), "..", "config", "settings.yaml")


def _prices(seed: int, n_days: int = 320) -> pd.DataFrame:
    """시드 고정 합성 OHLCV."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n_days)))
    open_ = close * np.exp(rng.normal(0, 0.004, n_days))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n_days)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n_days)))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1_000_000},
        index=dates,
    )


def test_build_dashboard_data_matches_result_tables(tmp_path):
    """KPI·equity 가 CSV 와 일치하고, 근거 없는 항목은 비어 있어야 한다."""
    cfg = load_settings(SETTINGS)
    cfg["data"]["symbols"] = ["SPY", "QQQ"]
    data_dict = {"SPY": _prices(1), "QQQ": _prices(2)}
    table_dir = str(tmp_path / "tables")
    os.makedirs(table_dir)

    tables = {}
    account_returns: dict[str, list[pd.Series]] = {}
    for symbol, df in data_dict.items():
        results = run_experiment(
            symbol, df, *build_engines(cfg), **_strategy_kwargs(cfg, cfg["baseline"])
        )
        tables[symbol] = compare_strategies(results)
        for strategy, returns in results["strategy_returns"].items():
            account_returns.setdefault(strategy, []).append(returns)
    save_results(tables, output_dir=table_dir)
    _save_account_results(cfg, account_returns, table_dir, str(tmp_path / "figures"))

    out_path = str(tmp_path / "dashboard_data.json")
    data = build_dashboard_data(cfg, data_dict, table_dir, out_path)

    for symbol in ["SPY", "QQQ"]:
        row = tables[symbol].set_index("Strategy").loc["Survival System"]
        kpis = data["symbols"][symbol]["kpis"]
        assert kpis["CAGR"] == round(row["CAGR"] * 100, 2)
        assert kpis["MDD"] == round(row["MDD"] * 100, 2)
        assert data["symbols"][symbol]["series"]["equity"][-1] == round(row["Final_Equity"], 4)
        assert sum(data["symbols"][symbol]["state_dist"].values()) == pytest.approx(100.0, abs=0.05)

    account = pd.read_csv(os.path.join(table_dir, "account_results.csv"))
    account_row = account.set_index("Strategy").loc["Survival System"]
    assert data["symbols"]["Account"]["kpis"]["Sharpe"] == round(account_row["Sharpe"], 2)
    assert (
        abs(data["symbols"]["Account"]["series"]["equity"][-1] - account_row["Final_Equity"]) < 1e-4
    )
    assert "states" not in data["symbols"]["Account"]["series"]
    assert "tuning" not in data
    assert data["walkforward"] == {}
    assert len(data["dates"]) == len(data["symbols"]["SPY"]["series"]["equity"])

    with open(out_path, encoding="utf-8") as file:
        text = file.read()
    # 브라우저 JSON.parse 는 NaN/Infinity 를 받지 않는다
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["meta"]["n_days"] == 320
