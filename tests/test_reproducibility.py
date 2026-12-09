"""
test_reproducibility.py — 전체 파이프라인 재현성 검증 테스트

검증 대상: runtime/experiment_runner.py (run_experiment, compare_strategies)
           config/app_config.py (load_settings, build_engines)
           data/dataset_builder.py (DatasetBuilder)

테스트 항목:
  1. SPY / QQQ 캐시 데이터로 실험을 재실행했을 때 EXPECTED_RESULTS 테이블과 수치가 일치하는지
     - 4개 전략 (Buy&Hold / Alpha only / DD Rule / Survival System) 모두 검증
     - 캐시 파일이 없으면 pytest.skip()으로 건너뜀 (CI 환경에서 네트워크 없이도 통과)
     - pd.testing.assert_frame_equal()로 열 단위 정밀 비교 수행

주의:
  캐시 데이터(outputs/data_cache/{symbol}_{start}_{end}.csv)가 존재해야 실행된다.
  캐시 파일 생성은 main.py 또는 DatasetBuilder.get() 첫 실행 시 자동으로 수행된다.
"""

from pathlib import Path

import pandas as pd
import pytest

from config.app_config import build_engines, load_settings
from data.dataset_builder import DataConfig, DatasetBuilder
from runtime.experiment_runner import compare_strategies, run_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_RESULTS = {
    "SPY": [
        {
            "Strategy": "Buy&Hold",
            "CAGR": 0.1354,
            "Volatility": 0.1779,
            "Sharpe": 0.80,
            "MDD": -0.3372,
            "Max_TUW": 488,
            "Calmar": 0.40,
            "Worst_20d": -0.3099,
            "Final_Equity": 4.0273,
        },
        {
            "Strategy": "Trend Filter",
            "CAGR": 0.0446,
            "Volatility": 0.1061,
            "Sharpe": 0.46,
            "MDD": -0.2400,
            "Max_TUW": 718,
            "Calmar": 0.19,
            "Worst_20d": -0.1082,
            "Final_Equity": 1.6143,
        },
        {
            "Strategy": "Vol Target",
            "CAGR": 0.0880,
            "Volatility": 0.1014,
            "Sharpe": 0.88,
            "MDD": -0.1322,
            "Max_TUW": 414,
            "Calmar": 0.67,
            "Worst_20d": -0.1062,
            "Final_Equity": 2.5221,
        },
        {
            "Strategy": "CPPI",
            "CAGR": 0.1205,
            "Volatility": 0.1684,
            "Sharpe": 0.76,
            "MDD": -0.3360,
            "Max_TUW": 488,
            "Calmar": 0.36,
            "Worst_20d": -0.3119,
            "Final_Equity": 3.4818,
        },
        {
            "Strategy": "Trailing Stop",
            "CAGR": 0.0671,
            "Volatility": 0.1296,
            "Sharpe": 0.57,
            "MDD": -0.3558,
            "Max_TUW": 1001,
            "Calmar": 0.19,
            "Worst_20d": -0.1221,
            "Final_Equity": 2.0390,
        },
        {
            "Strategy": "Fixed Rebalance",
            "CAGR": 0.0833,
            "Volatility": 0.1067,
            "Sharpe": 0.80,
            "MDD": -0.2130,
            "Max_TUW": 480,
            "Calmar": 0.39,
            "Worst_20d": -0.1938,
            "Final_Equity": 2.4056,
        },
        {
            "Strategy": "Alpha only",
            "CAGR": 0.0068,
            "Volatility": 0.0608,
            "Sharpe": 0.14,
            "MDD": -0.1829,
            "Max_TUW": 2087,
            "Calmar": 0.04,
            "Worst_20d": -0.0534,
            "Final_Equity": 1.0775,
        },
        {
            "Strategy": "DD Rule",
            "CAGR": -0.0094,
            "Volatility": 0.0202,
            "Sharpe": -0.46,
            "MDD": -0.1146,
            "Max_TUW": 2725,
            "Calmar": -0.08,
            "Worst_20d": -0.0231,
            "Final_Equity": 0.9018,
        },
        {
            "Strategy": "Survival System",
            "CAGR": -0.0191,
            "Volatility": 0.0366,
            "Sharpe": -0.51,
            "MDD": -0.2063,
            "Max_TUW": 2729,
            "Calmar": -0.09,
            "Worst_20d": -0.0310,
            "Final_Equity": 0.8091,
        },
    ],
    "QQQ": [
        {
            "Strategy": "Buy&Hold",
            "CAGR": 0.1866,
            "Volatility": 0.2198,
            "Sharpe": 0.89,
            "MDD": -0.3512,
            "Max_TUW": 493,
            "Calmar": 0.53,
            "Worst_20d": -0.2785,
            "Final_Equity": 6.5351,
        },
        {
            "Strategy": "Trend Filter",
            "CAGR": 0.0913,
            "Volatility": 0.1395,
            "Sharpe": 0.70,
            "MDD": -0.2114,
            "Max_TUW": 697,
            "Calmar": 0.43,
            "Worst_20d": -0.1396,
            "Final_Equity": 2.6080,
        },
        {
            "Strategy": "Vol Target",
            "CAGR": 0.1016,
            "Volatility": 0.1076,
            "Sharpe": 0.95,
            "MDD": -0.1541,
            "Max_TUW": 391,
            "Calmar": 0.66,
            "Worst_20d": -0.0878,
            "Final_Equity": 2.8899,
        },
        {
            "Strategy": "CPPI",
            "CAGR": 0.1732,
            "Volatility": 0.2122,
            "Sharpe": 0.86,
            "MDD": -0.3512,
            "Max_TUW": 493,
            "Calmar": 0.49,
            "Worst_20d": -0.2785,
            "Final_Equity": 5.7635,
        },
        {
            "Strategy": "Trailing Stop",
            "CAGR": 0.0696,
            "Volatility": 0.1567,
            "Sharpe": 0.51,
            "MDD": -0.2970,
            "Max_TUW": 908,
            "Calmar": 0.23,
            "Worst_20d": -0.1336,
            "Final_Equity": 2.0931,
        },
        {
            "Strategy": "Fixed Rebalance",
            "CAGR": 0.1146,
            "Volatility": 0.1319,
            "Sharpe": 0.89,
            "MDD": -0.2204,
            "Max_TUW": 477,
            "Calmar": 0.52,
            "Worst_20d": -0.1725,
            "Final_Equity": 3.2879,
        },
        {
            "Strategy": "Alpha only",
            "CAGR": 0.0746,
            "Volatility": 0.0799,
            "Sharpe": 0.94,
            "MDD": -0.1027,
            "Max_TUW": 247,
            "Calmar": 0.73,
            "Worst_20d": -0.0680,
            "Final_Equity": 2.2032,
        },
        {
            "Strategy": "DD Rule",
            "CAGR": 0.0592,
            "Volatility": 0.0667,
            "Sharpe": 0.90,
            "MDD": -0.0756,
            "Max_TUW": 276,
            "Calmar": 0.78,
            "Worst_20d": -0.0472,
            "Final_Equity": 1.8802,
        },
        {
            "Strategy": "Survival System",
            "CAGR": 0.0131,
            "Volatility": 0.0517,
            "Sharpe": 0.28,
            "MDD": -0.0951,
            "Max_TUW": 1345,
            "Calmar": 0.14,
            "Worst_20d": -0.0480,
            "Final_Equity": 1.1529,
        },
    ],
}


@pytest.mark.parametrize("symbol", ["SPY", "QQQ"])
def test_cached_spy_qqq_results_are_reproducible(symbol):
    """캐시된 SPY/QQQ 데이터로 실험을 재실행했을 때 EXPECTED_RESULTS와 수치가 일치해야 한다.

    캐시 파일이 없으면 자동으로 skip하여 CI 환경에서 네트워크 의존 없이도 통과한다.
    수치 정밀도 기준은 pd.testing.assert_frame_equal() 기본값(소수점 5자리)을 따른다.
    """
    cfg = load_settings(str(PROJECT_ROOT / "config" / "settings.yaml"))
    cache_dir = PROJECT_ROOT / "outputs" / "data_cache"
    cache_path = cache_dir / f"{symbol}_{cfg['data']['start']}_{cfg['data']['end']}.csv"
    if not cache_path.exists():
        pytest.skip(f"Missing cached fixture: {cache_path}")

    data_config = DataConfig(
        symbols=[symbol],
        start=cfg["data"]["start"],
        end=cfg["data"]["end"],
        cache_dir=str(cache_dir),
    )
    df = DatasetBuilder(data_config).get(symbol)
    engines = build_engines(cfg)

    results = run_experiment(
        symbol,
        df,
        *engines,
        annualization_factor=cfg["metrics"]["annualization_factor"],
        sequential_warmup_days=cfg["survival"]["sequential_warmup_days"],
    )
    actual = compare_strategies(results)
    expected = pd.DataFrame(EXPECTED_RESULTS[symbol])

    pd.testing.assert_frame_equal(actual, expected)
