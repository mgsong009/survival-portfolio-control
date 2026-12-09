"""
build_dashboard_data.py — 대시보드용 dashboard_data.json 생성 모듈

frontend/public/dashboard_data.json 의 모든 값을 실제 실험 결과에서만 만든다.

  - 일간 시계열 : 튜닝이 반영된 cfg 로 심볼별 Buy&Hold / run_survival_system_sequential()
                  을 다시 실행하고 meta.step_days 행마다 샘플링한다.
                  Account 는 main_experiment._save_account_results() 와 같은 방식
                  (심볼별 일간 수익률 동일 가중 평균, 결측일 수익률 0)으로 합친다.
  - KPI / 전략표 : outputs/tables/results_{symbol}.csv, account_results.csv
  - 상태 분포·상태별 평균 수익률 : 위 재실행의 일간 상태와 Survival System 순수익률
  - walkforward  : walkforward_report_{symbol}.csv (Survival System Test Sharpe, 전 fold)
  - 비용 민감도  : cost_sensitivity_{symbol}.csv 시나리오
  - ablation     : ablation_{symbol}.csv, survival_score_ablation_{symbol}.csv
  - 유의성 검정  : significance_{symbol}.csv
  - 튜닝         : tuning_trials.csv, tuning_best.json (없으면 키를 생략)

파일이 없는 항목은 키를 생략하거나 빈 dict 로 두고, 값을 지어내지 않는다.

사용법:
  main_experiment.main() 마지막 단계에서 자동 호출된다.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime

import pandas as pd

from config.app_config import build_engines
from runtime.backtest_runner import run_buy_and_hold, run_survival_system_sequential

STATES = ["Normal", "Warning", "Defense", "Recovery"]
ACCOUNT = "Account"
STEP_DAYS = 5
SURVIVAL = "Survival System"
BUY_AND_HOLD = "Buy&Hold"
# 튜닝 상위 trial 표에 싣는 개수
TOP_TRIALS = 5


def _num(value, digits: int = 4):
    """float 로 반올림하고, NaN/inf 는 JSON 에 넣을 수 없으므로 None 으로 바꾼다."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return round(value, digits)


def _pct(value, digits: int = 2):
    """비율(0.1234)을 퍼센트(12.34)로 바꾼다."""
    value = _num(value, 10)
    return None if value is None else round(value * 100, digits)


def _read_csv(table_dir: str, filename: str) -> pd.DataFrame | None:
    """table_dir 의 CSV 를 읽는다. 파일이 없거나 비어 있으면 None."""
    path = os.path.join(table_dir, filename)
    if not os.path.exists(path):
        return None
    table = pd.read_csv(path)
    return None if table.empty else table


def _metric_row(row: pd.Series, initial_capital: float) -> dict:
    """results_*.csv 형식의 한 행을 대시보드 KPI dict(퍼센트 단위)로 바꾼다."""
    final_equity = _num(row.get("Final_Equity"), 10)
    return {
        "CAGR": _pct(row.get("CAGR")),
        "Vol": _pct(row.get("Volatility")),
        "Sharpe": _num(row.get("Sharpe"), 2),
        "MDD": _pct(row.get("MDD")),
        "Worst20d": _pct(row.get("Worst_20d")),
        "MaxTUW": None if pd.isna(row.get("Max_TUW")) else int(row.get("Max_TUW")),
        "Calmar": _num(row.get("Calmar"), 2),
        "FinalEquity": None if final_equity is None else round(final_equity / initial_capital, 4),
    }


def _run_symbol(df: pd.DataFrame, cfg: dict) -> dict:
    """Buy&Hold 와 공식 Survival System 경로를 다시 실행해 일간 결과를 반환한다.

    run_experiment() 처럼 Survival System 은 매번 새로 만든 엔진으로 실행한다.
    """
    _, portfolio_engine, _, _, _ = build_engines(cfg)
    buy_and_hold = run_buy_and_hold(df, portfolio_engine)

    alpha_engine, portfolio_engine, survival_engine, state_classifier, risk_engine = build_engines(
        cfg
    )
    survival = run_survival_system_sequential(
        df,
        alpha_engine,
        portfolio_engine,
        survival_engine,
        state_classifier,
        risk_engine,
        warmup_days=cfg["survival"].get("sequential_warmup_days", 30),
    )
    return {
        "bh_returns": buy_and_hold.net_returns,
        "sv_returns": survival.portfolio.net_returns,
        "sv_equity": survival.portfolio.equity,
        "bh_equity": buy_and_hold.equity,
        "states": survival.states,
        "alpha_position": survival.alpha_position,
        "final_position": survival.final_position,
    }


def _account_equity(series_list: list[pd.Series], initial_capital: float) -> pd.Series:
    """main_experiment._save_account_results() 와 같은 동일 가중 계좌 equity."""
    # 거래일이 다른 심볼은 해당 날짜 수익률을 0으로 본다
    aligned = pd.concat(series_list, axis=1).fillna(0.0)
    account_returns = aligned.mean(axis=1)
    return initial_capital * (1 + account_returns).cumprod()


def _sample_positions(n_rows: int, step: int) -> list[int]:
    """0, step, 2*step, ... 위치에 마지막 행을 더한 샘플 위치 목록."""
    positions = list(range(0, n_rows, step))
    if n_rows and positions[-1] != n_rows - 1:
        positions.append(n_rows - 1)
    return positions


def _state_stats(states: pd.Series, returns: pd.Series) -> tuple[dict, dict]:
    """일간 상태 비율(%)과 상태별 Survival System 평균 일간 순수익률(bp)을 계산한다."""
    states = states.dropna()
    returns = returns.reindex(states.index).fillna(0.0)
    total = len(states)
    dist = {}
    avg_bps = {}
    for state in STATES:
        mask = states == state
        count = int(mask.sum())
        dist[state] = round(count / total * 100, 2) if total else 0.0
        avg_bps[state] = _num(returns[mask].mean() * 10000, 2) if count else None
    return dist, avg_bps


def _build_series(
    runs: dict, symbols: list[str], initial_capital: float
) -> tuple[pd.DatetimeIndex, list[int], dict]:
    """심볼별·계좌 일간 시계열을 공통 날짜축으로 맞추고 샘플링한다."""
    account_sv = _account_equity([runs[s]["sv_returns"] for s in symbols], initial_capital)
    account_bh = _account_equity([runs[s]["bh_returns"] for s in symbols], initial_capital)
    index = account_sv.index
    positions = _sample_positions(len(index), STEP_DAYS)

    def sample(series: pd.Series, digits: int) -> list:
        values = series.iloc[positions].tolist()
        return [_num(v, digits) for v in values]

    series = {
        ACCOUNT: {
            "equity": sample(account_sv / initial_capital, 4),
            "buyhold": sample(account_bh / initial_capital, 4),
        }
    }
    for symbol in symbols:
        run = runs[symbol]
        # 공통 날짜축에 없는 날은 직전 값을 유지한다 (equity 는 시작 전이면 1.0)
        sv_equity = (run["sv_equity"] / initial_capital).reindex(index).ffill().fillna(1.0)
        bh_equity = (run["bh_equity"] / initial_capital).reindex(index).ffill().fillna(1.0)
        states = run["states"].reindex(index).ffill()
        series[symbol] = {
            "states": [None if pd.isna(s) else str(s) for s in states.iloc[positions]],
            "alpha_position": sample(run["alpha_position"].reindex(index).ffill(), 4),
            "final_position": sample(run["final_position"].reindex(index).ffill(), 4),
            "equity": sample(sv_equity, 4),
            "buyhold": sample(bh_equity, 4),
        }
    return index, positions, series


def _strategies(table: pd.DataFrame | None, initial_capital: float) -> list[dict]:
    """비교표 CSV 를 전략 행 목록으로 바꾼다 (전략명은 CSV 그대로)."""
    if table is None:
        return []
    return [
        {"name": str(row["Strategy"]), **_metric_row(row, initial_capital)}
        for _, row in table.iterrows()
    ]


def _survival_kpis(table: pd.DataFrame | None, initial_capital: float) -> dict | None:
    """비교표의 Survival System 행을 공식 KPI 로 반환한다."""
    if table is None:
        return None
    rows = table[table["Strategy"] == SURVIVAL]
    if rows.empty:
        return None
    return _metric_row(rows.iloc[0], initial_capital)


def _check_rerun(name: str, kpis: dict | None, equity: list) -> None:
    """재실행 equity 가 CSV 의 Final_Equity 와 다르면 경고를 출력한다."""
    if not kpis or kpis.get("FinalEquity") is None or not equity or equity[-1] is None:
        return
    official = kpis["FinalEquity"]
    if abs(equity[-1] - official) > max(1e-3, abs(official) * 1e-3):
        print(
            f"[Dashboard] 경고: {name} 재실행 equity {equity[-1]:.4f} 가 "
            f"CSV Final_Equity {official:.4f} 와 다릅니다."
        )


def _walkforward(table_dir: str, symbols: list[str], cfg: dict) -> dict:
    """walkforward_report_{symbol}.csv 의 전 fold Survival System Test Sharpe 를 모은다."""
    walkforward_cfg = cfg["data"].get("walkforward", {})
    test_years = int(walkforward_cfg.get("test_years", 1))
    folds: list[str] = []
    fold_periods: dict[str, dict] = {}
    cells: list[tuple[str, str, float]] = []
    wf_symbols = []
    for symbol in symbols:
        report = _read_csv(table_dir, f"walkforward_report_{symbol}.csv")
        if report is None:
            continue
        report = report[report["Strategy"] == SURVIVAL]
        if report.empty:
            continue
        wf_symbols.append(symbol)
        for _, row in report.iterrows():
            # Test 구간은 시작일부터 test_years 년 (끝 날짜가 다음 해 첫날일 수 있음)
            start_year = int(str(row["Test_Start"])[:4])
            label = (
                str(start_year)
                if test_years == 1
                else f"{start_year}-{start_year + test_years - 1}"
            )
            if label not in fold_periods:
                folds.append(label)
                fold_periods[label] = {
                    "train": f"{row['Train_Start']} ~ {row['Train_End']}",
                    "test": f"{row['Test_Start']} ~ {row['Test_End']}",
                }
            sharpe = _num(row.get("Sharpe_test"), 2)
            if sharpe is not None:
                cells.append((symbol, label, sharpe))
    if not wf_symbols:
        return {}
    return {
        "strategy": SURVIVAL,
        "train_years": walkforward_cfg.get("train_years", 3),
        "test_years": test_years,
        "symbols": wf_symbols,
        "folds": folds,
        "fold_periods": [fold_periods[f] for f in folds],
        # [심볼 index, fold index, Test Sharpe]
        "values": [[wf_symbols.index(s), folds.index(f), v] for s, f, v in cells],
    }


def _cost_sensitivity(table_dir: str, symbols: list[str]) -> dict:
    """cost_sensitivity_{symbol}.csv 의 fee/slippage 시나리오별 Survival System 성과."""
    result = {}
    for symbol in symbols:
        table = _read_csv(table_dir, f"cost_sensitivity_{symbol}.csv")
        if table is None:
            continue
        result[symbol] = [
            {
                "scenario": str(row["Scenario"]),
                "fee_bps": _num(row["Fee"] * 10000, 2),
                "slippage_bps": _num(row["Slippage"] * 10000, 2),
                "CAGR": _pct(row["CAGR"]),
                "Sharpe": _num(row["Sharpe"], 2),
                "MDD": _pct(row["MDD"]),
            }
            for _, row in table.iterrows()
        ]
    return result


def _ablation(table_dir: str, symbols: list[str]) -> dict:
    """ablation_{symbol}.csv 의 변형별 Survival System 성과와 상태 비율."""
    result = {}
    for symbol in symbols:
        table = _read_csv(table_dir, f"ablation_{symbol}.csv")
        if table is None:
            continue
        rows = []
        for _, row in table.iterrows():
            item = {
                "variant": str(row["Variant"]),
                "CAGR": _pct(row["CAGR"]),
                "Sharpe": _num(row["Sharpe"], 2),
                "MDD": _pct(row["MDD"]),
            }
            for state in STATES:
                column = f"{state}_Ratio"
                if column in row:
                    item[f"{state}Share"] = _pct(row[column])
            rows.append(item)
        result[symbol] = rows
    return result


def _score_ablation(table_dir: str, symbols: list[str]) -> dict:
    """survival_score_ablation_{symbol}.csv 의 Survival Score 변형별 분포 요약."""
    result = {}
    for symbol in symbols:
        table = _read_csv(table_dir, f"survival_score_ablation_{symbol}.csv")
        if table is None:
            continue
        result[symbol] = [
            {
                "variant": str(row["Variant"]),
                "mean": _num(row["Mean_Score"], 4),
                "min": _num(row["Min_Score"], 4),
                "max": _num(row["Max_Score"], 4),
            }
            for _, row in table.iterrows()
        ]
    return result


def _significance(table_dir: str, symbols: list[str]) -> dict:
    """significance_{symbol}.csv 의 기준 전략 대비 평균 일간 수익률 차이 검정 결과."""
    result = {}
    for symbol in symbols:
        table = _read_csv(table_dir, f"significance_{symbol}.csv")
        if table is None:
            continue
        result[symbol] = [
            {
                "strategy": str(row["Strategy"]),
                "compare_to": str(row["Compare_To"]),
                "mean_diff_bps": _num(row["Mean_Diff"] * 10000, 3),
                "pvalue": _num(row["P_Value"], 4),
                "method": str(row["Method"]),
                "n_iter": None if pd.isna(row["N_Iter"]) else int(row["N_Iter"]),
            }
            for _, row in table.iterrows()
        ]
    return result


def _tuning(table_dir: str) -> dict | None:
    """tuning_trials.csv / tuning_best.json 요약. 튜닝 결과가 없으면 None."""
    trials = _read_csv(table_dir, "tuning_trials.csv")
    if trials is None:
        return None
    best_path = os.path.join(table_dir, "tuning_best.json")
    best = None
    if os.path.exists(best_path):
        with open(best_path, encoding="utf-8") as file:
            best_row = json.load(file)
        best = {
            "score": _num(best_row.get("Score")),
            "cagr_test": _pct(best_row.get("CAGR_Test")),
            "sharpe_test": _num(best_row.get("Sharpe_Test"), 2),
            "mdd_test": _pct(best_row.get("MDD_Test")),
            "params": json.loads(best_row.get("Params_JSON") or "{}"),
        }

    param_columns = [
        c
        for c in trials.columns
        if c not in {"Trial", "Score", "CAGR_Test", "Sharpe_Test", "MDD_Test", "Params_JSON"}
    ]
    top = trials.dropna(subset=["Score"]).sort_values("Score", ascending=False).head(TOP_TRIALS)
    top_trials = [
        {
            "trial": int(row["Trial"]),
            "score": _num(row["Score"]),
            "cagr_test": _pct(row["CAGR_Test"]),
            "sharpe_test": _num(row["Sharpe_Test"], 2),
            "mdd_test": _pct(row["MDD_Test"]),
            "params": {c: _num(row[c], 4) for c in param_columns},
        }
        for _, row in top.iterrows()
    ]
    return {
        "n_trials": int(len(trials)),
        "param_names": param_columns,
        "best": best,
        "top_trials": top_trials,
    }


def _sanitize(value):
    """JSON 표준에 없는 NaN/inf 를 None 으로 바꾼다 (브라우저 JSON.parse 실패 방지)."""
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_dashboard_data(
    cfg: dict,
    data_dict: dict[str, pd.DataFrame],
    table_dir: str,
    out_path: str,
) -> dict:
    """실제 실험 결과로 대시보드 JSON 을 만들어 out_path 에 저장하고 dict 로 반환한다.

    Args:
        cfg: 튜닝 결과가 반영된 설정 dict (main_experiment 가 실험에 쓴 것과 같은 값).
        data_dict: {symbol: OHLCV DataFrame}.
        table_dir: main_experiment 가 CSV 를 저장한 디렉터리.
        out_path: 저장할 JSON 경로 (보통 frontend/public/dashboard_data.json).
    """
    symbols = [s for s in cfg["data"]["symbols"] if s in data_dict]
    initial_capital = float(cfg["portfolio"]["initial_capital"])

    runs = {symbol: _run_symbol(data_dict[symbol], cfg) for symbol in symbols}
    index, positions, series = _build_series(runs, symbols, initial_capital)

    symbol_data = {}
    for symbol in symbols:
        table = _read_csv(table_dir, f"results_{symbol}.csv")
        state_dist, state_avg = _state_stats(runs[symbol]["states"], runs[symbol]["sv_returns"])
        symbol_data[symbol] = {
            "series": series[symbol],
            "kpis": _survival_kpis(table, initial_capital),
            "state_dist": state_dist,
            "state_avg_return_bps": state_avg,
            "strategies": _strategies(table, initial_capital),
        }
    account_table = _read_csv(table_dir, "account_results.csv")
    # 계좌 단위는 수익률만 합치므로 상태·포지션 시계열이 없다
    symbol_data[ACCOUNT] = {
        "series": series[ACCOUNT],
        "kpis": _survival_kpis(account_table, initial_capital),
        "state_dist": None,
        "state_avg_return_bps": None,
        "strategies": _strategies(account_table, initial_capital),
    }
    for name, data in symbol_data.items():
        _check_rerun(name, data["kpis"], data["series"]["equity"])

    risk_budget = cfg.get("risk_budget", {})
    alpha_cfg = cfg.get("alpha", {})
    data = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "start": index[0].strftime("%Y-%m-%d"),
            "end": index[-1].strftime("%Y-%m-%d"),
            "n_days": int(len(index)),
            "step_days": STEP_DAYS,
            "symbols": symbols,
            "risk_budget": {s: _num(risk_budget.get(s.lower()), 4) for s in STATES},
            "alpha": {
                "breakout_k": _num(alpha_cfg.get("breakout_k"), 4),
                "momentum_ma_window": alpha_cfg.get("momentum_ma_window"),
                "breakout_weight": _num(alpha_cfg.get("breakout_weight"), 4),
                "momentum_weight": _num(alpha_cfg.get("momentum_weight"), 4),
            },
            "costs": {
                "fee_bps": _num(cfg["portfolio"].get("fee", 0) * 10000, 2),
                "slippage_bps": _num(cfg["portfolio"].get("slippage", 0) * 10000, 2),
            },
        },
        "dates": [index[p].strftime("%Y-%m-%d") for p in positions],
        "symbols": symbol_data,
        "walkforward": _walkforward(table_dir, symbols, cfg),
        "cost_sensitivity": _cost_sensitivity(table_dir, symbols),
        "ablation": _ablation(table_dir, symbols),
        "survival_score_ablation": _score_ablation(table_dir, symbols),
        "significance": _significance(table_dir, symbols),
    }
    tuning = _tuning(table_dir)
    if tuning is not None:
        data["tuning"] = tuning

    data = _sanitize(data)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    print(f"[Dashboard] Saved: {out_path}")
    return data
