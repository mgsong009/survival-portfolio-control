"""
hyperparameter_tuning.py — Optuna 기반 하이퍼파라미터 튜닝 모듈

과적합을 줄이기 위해 워크포워드 검증의 Test 구간 지표만으로 목적함수를 계산한다.
파라미터 민감도 확인용 상관 히트맵과 추천 범위 산출 기능도 제공한다.
"""

import copy
import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns

from config.app_config import build_engines
from runtime.experiment_runner import run_walkforward_validation


def update_config(cfg: dict, param_path: str, value: Any) -> dict:
    """cfg 를 깊은 복사한 뒤 '.' 으로 구분된 param_path 의 값을 value 로 바꿔 반환한다."""
    new_cfg = copy.deepcopy(cfg)
    keys = param_path.split(".")
    target = new_cfg
    for key in keys[:-1]:
        if key not in target:
            target[key] = {}
        target = target[key]
    target[keys[-1]] = value
    return new_cfg


def _sample_param(trial: optuna.Trial, param: dict) -> Any:
    """튜닝 설정의 파라미터 정의(path, type, low, high[, step])로 값을 샘플링한다."""
    name = param["path"]
    ptype = param["type"]
    if ptype == "int":
        return trial.suggest_int(
            name, int(param["low"]), int(param["high"]), step=int(param.get("step", 1))
        )
    if ptype == "float":
        return trial.suggest_float(name, float(param["low"]), float(param["high"]))
    raise ValueError(f"Unsupported param type: {ptype}")


def _aggregate_walkforward_metrics(report: pd.DataFrame) -> tuple[float, float, float]:
    """워크포워드 리포트의 Test 구간 CAGR, Sharpe, MDD 평균을 반환한다 (빈 리포트는 NaN)."""
    if report.empty:
        return float("nan"), float("nan"), float("nan")

    cagr = report["CAGR_test"].astype(float).mean()
    sharpe = report["Sharpe_test"].astype(float).mean()
    mdd = report["MDD_test"].astype(float).mean()
    return float(cagr), float(sharpe), float(mdd)


def run_optuna_tuning(
    symbols: list[str],
    data_dict: dict[str, pd.DataFrame],
    base_cfg: dict,
    tuning_cfg: dict,
) -> tuple[pd.DataFrame, dict]:
    """Survival System 의 워크포워드 Test 성과를 최대화하도록 Optuna 튜닝을 실행한다.

    목적함수 = w_cagr × CAGR + w_sharpe × Sharpe - w_mdd × |MDD|
    (각 지표는 심볼별 워크포워드 Test 평균을 다시 심볼 평균한 값).

    Args:
        symbols: 튜닝에 사용할 심볼 목록.
        data_dict: {symbol: OHLCV DataFrame}.
        base_cfg: 기본 설정 dict (샘플링된 값으로 덮어쓴다).
        tuning_cfg: parameters, score_weights, n_trials, seed 를 담은 튜닝 설정.

    Returns:
        (trials_df, best_row): trial 별 점수·지표·파라미터 DataFrame 과 최고 trial 요약 dict.
    """
    params = tuning_cfg.get("parameters", [])
    weights = tuning_cfg.get("score_weights", {"cagr": 0.4, "sharpe": 0.4, "mdd": 0.2})
    n_trials = int(tuning_cfg.get("n_trials", 50))
    seed = tuning_cfg.get("seed", 42)

    def objective(trial: optuna.Trial) -> float:
        cfg = copy.deepcopy(base_cfg)
        sampled = {}
        for param in params:
            value = _sample_param(trial, param)
            sampled[param["path"]] = value
            cfg = update_config(cfg, param["path"], value)

        cagr_values = []
        sharpe_values = []
        mdd_values = []

        for symbol in symbols:
            df = data_dict[symbol]
            (
                alpha_engine,
                portfolio_engine,
                survival_engine,
                state_classifier,
                risk_budget_engine,
            ) = build_engines(cfg)
            report = run_walkforward_validation(
                symbol=symbol,
                df=df,
                alpha_engine=alpha_engine,
                portfolio_engine=portfolio_engine,
                survival_engine=survival_engine,
                state_classifier=state_classifier,
                risk_budget_engine=risk_budget_engine,
                train_years=cfg["data"]["walkforward"].get("train_years", 3),
                test_years=cfg["data"]["walkforward"].get("test_years", 1),
                annualization_factor=cfg["metrics"]["annualization_factor"],
                sequential_warmup_days=cfg["survival"].get("sequential_warmup_days", 30),
            )
            report = report[report["Strategy"] == "Survival System"]
            cagr, sharpe, mdd = _aggregate_walkforward_metrics(report)
            cagr_values.append(cagr)
            sharpe_values.append(sharpe)
            mdd_values.append(mdd)

        cagr_avg = float(np.nanmean(cagr_values))
        sharpe_avg = float(np.nanmean(sharpe_values))
        mdd_avg = float(np.nanmean(mdd_values))

        score = (
            weights.get("cagr", 0.4) * cagr_avg
            + weights.get("sharpe", 0.4) * sharpe_avg
            - weights.get("mdd", 0.2) * abs(mdd_avg)
        )

        trial.set_user_attr("cagr_test", cagr_avg)
        trial.set_user_attr("sharpe_test", sharpe_avg)
        trial.set_user_attr("mdd_test", mdd_avg)
        trial.set_user_attr("params", sampled)
        return score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    rows = []
    for finished_trial in study.trials:
        attrs = finished_trial.user_attrs
        params_json = json.dumps(attrs.get("params", {}), ensure_ascii=True)
        rows.append(
            {
                "Trial": finished_trial.number,
                "Score": finished_trial.value,
                "CAGR_Test": attrs.get("cagr_test"),
                "Sharpe_Test": attrs.get("sharpe_test"),
                "MDD_Test": attrs.get("mdd_test"),
                "Params_JSON": params_json,
                **{k: v for k, v in (attrs.get("params", {}) or {}).items()},
            }
        )

    trials_df = pd.DataFrame(rows)
    best = study.best_trial
    best_row = {
        "Score": best.value,
        "CAGR_Test": best.user_attrs.get("cagr_test"),
        "Sharpe_Test": best.user_attrs.get("sharpe_test"),
        "MDD_Test": best.user_attrs.get("mdd_test"),
        "Params_JSON": json.dumps(best.user_attrs.get("params", {}), ensure_ascii=True),
    }
    return trials_df, best_row


def build_correlation_heatmap(trials_df: pd.DataFrame, output_path: str) -> None:
    """trials_df 의 숫자형 열 간 상관 히트맵을 output_path 에 저장한다 (데이터 없으면 생략)."""
    if trials_df.empty:
        return

    numeric_cols = trials_df.select_dtypes(include=["number"]).columns
    if len(numeric_cols) == 0:
        return

    corr = trials_df[numeric_cols].corr()

    plt.figure(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def recommend_param_ranges(trials_df: pd.DataFrame, top_frac: float = 0.2) -> pd.DataFrame:
    """점수 상위 top_frac 비율 trial 의 파라미터 최소/최대값을 추천 범위로 반환한다.

    Returns:
        DataFrame (열: Param, Min, Max). 숫자형 파라미터만 포함한다.
    """
    if trials_df.empty:
        return pd.DataFrame()

    sorted_df = trials_df.sort_values("Score", ascending=False)
    top_n = max(1, int(len(sorted_df) * top_frac))
    top_df = sorted_df.head(top_n)

    params_cols = [
        c
        for c in trials_df.columns
        if c not in ["Trial", "Score", "CAGR_Test", "Sharpe_Test", "MDD_Test", "Params_JSON"]
    ]
    rows = []
    for col in params_cols:
        if pd.api.types.is_numeric_dtype(top_df[col]):
            rows.append(
                {
                    "Param": col,
                    "Min": float(top_df[col].min()),
                    "Max": float(top_df[col].max()),
                }
            )

    return pd.DataFrame(rows)
