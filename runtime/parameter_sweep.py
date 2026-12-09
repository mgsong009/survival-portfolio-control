"""
parameter_sweep.py — 파라미터 민감도 분석(스윕) 모듈

하나의 설정 파라미터(예: survival.fragility_window)를 주어진 값들로 바꿔가며
전 전략 실험을 반복 실행하고, 성과 지표가 얼마나 안정적인지 확인한다.
"""

import copy
from typing import Any

import pandas as pd

from config.app_config import build_engines
from runtime.experiment_runner import compare_strategies, run_experiment


def update_config(cfg: dict, param_path: str, value: Any) -> dict:
    """cfg 를 깊은 복사한 뒤 '.' 으로 구분된 param_path 의 값을 value 로 바꿔 반환한다.

    예: update_config(cfg, "survival.fragility_window", 15)
    """
    new_cfg = copy.deepcopy(cfg)
    keys = param_path.split(".")
    target = new_cfg
    for key in keys[:-1]:
        if key not in target:
            target[key] = {}
        target = target[key]
    target[keys[-1]] = value
    return new_cfg


def run_parameter_sweep(
    symbol: str,
    df: pd.DataFrame,
    base_cfg: dict,
    param_path: str,
    param_values: list,
) -> pd.DataFrame:
    """param_path 를 param_values 의 각 값으로 바꿔 run_experiment() 를 반복 실행한다.

    기준선 전략 파라미터는 run_experiment() 기본값을 사용한다.

    Returns:
        DataFrame (열: Param_Name, Param_Value, Strategy, 이후 compare_strategies() 지표).
    """
    rows = []

    for param_value in param_values:
        cfg = update_config(base_cfg, param_path, param_value)

        alpha_engine, portfolio_engine, survival_engine, state_classifier, risk_budget_engine = (
            build_engines(cfg)
        )

        results = run_experiment(
            symbol=symbol,
            df=df,
            alpha_engine=alpha_engine,
            portfolio_engine=portfolio_engine,
            survival_engine=survival_engine,
            state_classifier=state_classifier,
            risk_budget_engine=risk_budget_engine,
            annualization_factor=cfg["metrics"]["annualization_factor"],
            sequential_warmup_days=cfg["survival"].get("sequential_warmup_days", 30),
        )

        table = compare_strategies(results)

        for _, row in table.iterrows():
            row_dict = row.to_dict()
            row_dict["Param_Name"] = param_path
            row_dict["Param_Value"] = param_value
            rows.append(row_dict)

    sweep_df = pd.DataFrame(rows)
    # 식별 열(Param_Name, Param_Value, Strategy)을 앞으로 이동
    cols = ["Param_Name", "Param_Value", "Strategy"] + [
        c for c in sweep_df.columns if c not in ["Param_Name", "Param_Value", "Strategy"]
    ]
    return sweep_df[cols]
