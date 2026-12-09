"""
diagnostic_runner.py — 보고서 방어용 진단 실험 모듈

Survival System 에 대한 ablation, 거래 비용 민감도, 시장 국면별 성과,
Survival Score 수식 변형 비교를 수행한다.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from config.app_config import build_engines
from runtime.experiment_runner import compare_strategies, run_experiment


def _set_path(cfg: dict, path: str, value) -> dict:
    """cfg 를 깊은 복사한 뒤 '.' 으로 구분된 path 의 값을 value 로 바꿔 반환한다."""
    new_cfg = copy.deepcopy(cfg)
    target = new_cfg
    keys = path.split(".")
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value
    return new_cfg


def _run_experiment_from_cfg(
    symbol: str,
    df: pd.DataFrame,
    cfg: dict,
    sequential_warmup_days: int,
) -> dict:
    """cfg 로 엔진과 기준선 파라미터를 구성해 run_experiment() 를 실행한다."""
    engines = build_engines(cfg)
    return run_experiment(
        symbol,
        df,
        *engines,
        annualization_factor=cfg["metrics"]["annualization_factor"],
        sequential_warmup_days=sequential_warmup_days,
        trend_ma_window=cfg["baseline"].get("trend_ma_window", 50),
        vol_target=cfg["baseline"].get("vol_target", 0.10),
        vol_window=cfg["baseline"].get("vol_window", 20),
        vol_max_leverage=cfg["baseline"].get("vol_max_leverage", 1.0),
        fixed_rebalance_weight=cfg["baseline"].get("fixed_rebalance_weight", 0.6),
        cppi_floor=cfg["baseline"].get("cppi_floor", 0.8),
        cppi_multiplier=cfg["baseline"].get("cppi_multiplier", 3.0),
        trailing_stop_loss=cfg["baseline"].get("trailing_stop_loss", 0.10),
        trailing_reentry_ma_window=cfg["baseline"].get("trailing_reentry_ma_window", 20),
    )


def _survival_metrics(symbol: str, df: pd.DataFrame, cfg: dict) -> tuple[dict, pd.Series]:
    """cfg 로 실험을 실행해 Survival System 비교표 행(dict)과 상태 Series 를 반환한다."""
    results = _run_experiment_from_cfg(
        symbol, df, cfg, cfg["survival"].get("sequential_warmup_days", 30)
    )
    table = compare_strategies(results)
    row = table[table["Strategy"] == "Survival System"].iloc[0].to_dict()
    return row, results["survival_detail"].states


def _state_ratios(states: pd.Series) -> dict:
    """상태별 체류 비율(소수 4자리)을 반환한다."""
    counts = states.value_counts(normalize=True)
    return {
        "Normal_Ratio": round(float(counts.get("Normal", 0.0)), 4),
        "Warning_Ratio": round(float(counts.get("Warning", 0.0)), 4),
        "Defense_Ratio": round(float(counts.get("Defense", 0.0)), 4),
        "Recovery_Ratio": round(float(counts.get("Recovery", 0.0)), 4),
    }


def run_ablation_study(symbol: str, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """상태 판정 입력 또는 Alpha 양봉 필터를 제거한 Survival System 변형을 비교한다.

    임계값을 도달 불가능한 값(예: TUW 10**9, fragility 2.0)으로 바꿔 해당 입력을 끈다.

    Returns:
        변형별 Survival System 지표 + 상태 비율 DataFrame (첫 열: Variant).
    """
    variants = []

    dd_only = copy.deepcopy(cfg)
    dd_only["state_threshold"].update(
        {
            "defense_tuw": 10**9,
            "warning_tuw": 10**9,
            "defense_fragile_dd": -1.0,
            "defense_fg": 2.0,
            "warning_fg": 2.0,
        }
    )
    variants.append(("DD only", dd_only))

    dd_tuw = copy.deepcopy(cfg)
    dd_tuw["state_threshold"].update(
        {
            "defense_fragile_dd": -1.0,
            "defense_fg": 2.0,
            "warning_fg": 2.0,
        }
    )
    variants.append(("DD + TUW", dd_tuw))

    no_fragility = copy.deepcopy(cfg)
    no_fragility["state_threshold"].update(
        {
            "defense_fragile_dd": -1.0,
            "defense_fg": 2.0,
            "warning_fg": 2.0,
        }
    )
    variants.append(("No Fragility", no_fragility))

    # 비교용: 당일 종가를 보고 거래를 고르는 look-ahead 필터를 켠 경우
    lookahead_filter = _set_path(cfg, "alpha.require_bullish_breakout_close", True)
    variants.append(("Same-day Close Filter (look-ahead)", lookahead_filter))
    variants.append(("Full System", cfg))

    rows = []
    for variant_name, variant_cfg in variants:
        metrics, states = _survival_metrics(symbol, df, variant_cfg)
        metrics["Variant"] = variant_name
        metrics.update(_state_ratios(states))
        rows.append(metrics)

    ordered = ["Variant"] + [c for c in rows[0] if c != "Variant"]
    return pd.DataFrame(rows)[ordered]


def run_cost_sensitivity(symbol: str, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """fee/slippage 시나리오별 Survival System 성과를 비교한다.

    Returns:
        DataFrame (앞 열: Scenario, Fee, Slippage, 이후 Survival System 지표).
    """
    scenarios = [
        ("Low Cost", 0.0005, 0.00025),
        ("Base", 0.0010, 0.0005),
        ("2x Cost", 0.0020, 0.0010),
        ("3x Cost", 0.0030, 0.0015),
    ]
    rows = []
    for scenario, fee, slippage in scenarios:
        scenario_cfg = _set_path(cfg, "portfolio.fee", fee)
        scenario_cfg = _set_path(scenario_cfg, "portfolio.slippage", slippage)
        metrics, _ = _survival_metrics(symbol, df, scenario_cfg)
        metrics["Scenario"] = scenario
        metrics["Fee"] = fee
        metrics["Slippage"] = slippage
        rows.append(metrics)
    ordered = ["Scenario", "Fee", "Slippage"] + [
        c for c in rows[0] if c not in {"Scenario", "Fee", "Slippage"}
    ]
    return pd.DataFrame(rows)[ordered]


def run_period_regime_analysis(symbol: str, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """주요 스트레스/회복 국면별로 전 전략의 성과를 비교한다.

    데이터에 없는 국면은 건너뛰며, 해당 국면이 하나도 없으면 빈 DataFrame 을 반환한다.
    """
    periods = [
        ("COVID Crash", "2020-02-01", "2020-04-30"),
        ("Rate Shock", "2022-01-01", "2022-12-31"),
        ("Recovery", "2023-01-01", "2023-12-31"),
    ]
    rows = []
    for period_name, start, end in periods:
        period_df = df.loc[(df.index >= start) & (df.index <= end)]
        if period_df.empty:
            continue
        # 짧은 구간에서도 상태 판정이 가능하도록 warmup 을 구간 길이의 1/4 이하로 제한
        warmup_days = min(
            cfg["survival"].get("sequential_warmup_days", 30),
            max(len(period_df) // 4, 1),
        )
        results = _run_experiment_from_cfg(symbol, period_df, cfg, warmup_days)
        table = compare_strategies(results)
        table.insert(0, "Period", period_name)
        rows.append(table)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def run_survival_score_ablation(symbol: str, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Survival Score 수식에서 항을 하나씩 제거한 변형들의 분포를 요약한다.

    Survival System 실행 결과의 시장 지표(drawdown, TUW, recovery speed)와
    fragility 로 각 변형 점수를 다시 계산한다.

    Returns:
        DataFrame (열: Variant, Mean_Score, Min_Score, Max_Score).
    """
    results = _run_experiment_from_cfg(
        symbol, df, cfg, cfg["survival"].get("sequential_warmup_days", 30)
    )
    sv = results["survival_detail"].survival_vars
    dd = sv["market_drawdown"]
    tuw = sv["market_tuw"]
    rs = sv["market_recovery_speed"]
    fg = sv["fragility"]

    variants = {
        "Full": (1 - dd.abs()) * (1 + rs.clip(lower=-1)) / (1 + np.log1p(tuw) + fg),
        "No RS": (1 - dd.abs()) / (1 + np.log1p(tuw) + fg),
        "No TUW": (1 - dd.abs()) * (1 + rs.clip(lower=-1)) / (1 + fg),
        "No Fragility": (1 - dd.abs()) * (1 + rs.clip(lower=-1)) / (1 + np.log1p(tuw)),
        "No log TUW": (1 - dd.abs()) * (1 + rs.clip(lower=-1)) / (1 + tuw + fg),
        "DD only": 1 - dd.abs(),
    }
    rows = []
    for variant, score in variants.items():
        score = score.clip(lower=0.0).replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "Variant": variant,
                "Mean_Score": round(float(score.mean()), 6),
                "Min_Score": round(float(score.min()), 6),
                "Max_Score": round(float(score.max()), 6),
            }
        )
    return pd.DataFrame(rows)
