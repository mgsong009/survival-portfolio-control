"""
app_config.py — 엔진 팩토리 및 설정 로딩 모듈

settings.yaml 파일을 읽어 5개의 핵심 엔진 인스턴스를 생성하는
중앙화된 팩토리(Factory) 역할을 한다.

main_backtest.py, main_experiment.py 등 진입점에서 직접 엔진 클래스를
import하지 않고 이 모듈을 통해 엔진을 얻는다. 설정 변경 시 YAML만 수정하면
모든 진입점에 반영된다.

주요 함수:
  load_settings()           : YAML → dict
  build_engines()           : dict → 5개 엔진 인스턴스
  build_symbol_data_config(): dict → DataConfig
  load_symbol_data()        : symbol + config → (DataFrame, DataConfig)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import yaml

from core.alpha_engine import AlphaConfig, AlphaEngine
from core.portfolio_engine import PortfolioConfig, PortfolioEngine
from core.risk_budget import RiskBudgetConfig, RiskBudgetEngine
from core.state_classifier import StateClassifier, StateThresholdConfig
from core.survival_engine import SurvivalConfig, SurvivalEngine

if TYPE_CHECKING:
    import pandas as pd

    from data.dataset_builder import DataConfig


def load_settings(path: str = "config/settings.yaml") -> dict:
    """YAML 설정 파일을 파싱하여 dict로 반환한다."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_engines(cfg: dict):
    """설정 dict에서 5개의 엔진 인스턴스를 생성하여 튜플로 반환한다.

    반환 순서 (호출처에서 언패킹 시 순서를 지켜야 함):
        alpha_engine, portfolio_engine, survival_engine,
        state_classifier, risk_budget_engine

    각 엔진에 전달되는 Config 객체는 YAML의 해당 섹션에서 값을 가져온다:
      alpha_engine      ← cfg["alpha"]
      portfolio_engine  ← cfg["portfolio"]
      survival_engine   ← cfg["survival"]
      state_classifier  ← cfg["state_threshold"]
      risk_budget_engine← cfg["risk_budget"]
    """
    alpha_engine = AlphaEngine(
        AlphaConfig(
            breakout_k=cfg["alpha"]["breakout_k"],
            momentum_ma_window=cfg["alpha"]["momentum_ma_window"],
            breakout_weight=cfg["alpha"]["breakout_weight"],
            momentum_weight=cfg["alpha"]["momentum_weight"],
            require_bullish_breakout_close=cfg["alpha"].get(
                "require_bullish_breakout_close",
                False,
            ),
        )
    )
    portfolio_engine = PortfolioEngine(
        PortfolioConfig(
            initial_capital=cfg["portfolio"]["initial_capital"],
            fee=cfg["portfolio"]["fee"],
            slippage=cfg["portfolio"]["slippage"],
            position_lag=cfg["portfolio"]["position_lag"],
            vol_cost_enabled=cfg["portfolio"].get("vol_cost_enabled", False),
            vol_cost_window=cfg["portfolio"].get("vol_cost_window", 20),
            vol_cost_multiplier=cfg["portfolio"].get("vol_cost_multiplier", 1.0),
            vol_cost_min=cfg["portfolio"].get("vol_cost_min", 0.5),
            vol_cost_max=cfg["portfolio"].get("vol_cost_max", 3.0),
        )
    )
    survival_engine = SurvivalEngine(
        SurvivalConfig(
            fragility_window=cfg["survival"]["fragility_window"],
            # fragility_warmup_fill 는 선택 키 — 없으면 0.5(중립) 사용
            fragility_warmup_fill=cfg["survival"].get("fragility_warmup_fill", 0.5),
            recovery_speed_window=cfg["survival"]["recovery_speed_window"],
        )
    )
    state_classifier = StateClassifier(
        StateThresholdConfig(
            defense_dd=cfg["state_threshold"]["defense_dd"],
            defense_tuw=cfg["state_threshold"]["defense_tuw"],
            defense_fragile_dd=cfg["state_threshold"]["defense_fragile_dd"],
            defense_fg=cfg["state_threshold"]["defense_fg"],
            warning_dd=cfg["state_threshold"]["warning_dd"],
            warning_tuw=cfg["state_threshold"]["warning_tuw"],
            warning_fg=cfg["state_threshold"]["warning_fg"],
            recovery_fg=cfg["state_threshold"]["recovery_fg"],
            recovery_dd_ratio=cfg["state_threshold"].get("recovery_dd_ratio", 0.7),
            defense_exit_tuw=cfg["state_threshold"].get("defense_exit_tuw", 30),
            max_defense_days=cfg["state_threshold"].get("max_defense_days", 120),
        )
    )
    risk_budget_engine = RiskBudgetEngine(
        RiskBudgetConfig(
            normal=cfg["risk_budget"]["normal"],
            warning=cfg["risk_budget"]["warning"],
            defense=cfg["risk_budget"]["defense"],
            recovery=cfg["risk_budget"]["recovery"],
        )
    )
    return alpha_engine, portfolio_engine, survival_engine, state_classifier, risk_budget_engine


def build_symbol_data_config(
    cfg: dict,
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
) -> DataConfig:
    """DataConfig를 생성한다.

    start/end가 None이면 YAML의 data.start/data.end 값을 사용한다.
    CLI 인자로 날짜를 오버라이드하는 경우에 활용된다.
    """
    # data 패키지(yfinance 포함)는 실제로 필요할 때만 import한다
    from data.dataset_builder import DataConfig

    return DataConfig(
        symbols=symbols,
        start=start or cfg["data"]["start"],
        end=end or cfg["data"]["end"],
        cache_dir=cfg["data"].get("cache_dir", "outputs/data_cache"),
    )


def load_symbol_data(
    cfg: dict, symbol: str, start: str | None, end: str | None
) -> tuple[pd.DataFrame, DataConfig]:
    """단일 심볼의 DataFrame과 DataConfig를 함께 반환한다.

    main_backtest.py에서 --symbol/--start/--end CLI 인자를 처리할 때 사용한다.

    Returns:
        (DataFrame, DataConfig)
    """
    from data.dataset_builder import DatasetBuilder

    data_config = build_symbol_data_config(cfg, [symbol], start=start, end=end)
    return DatasetBuilder(data_config).get(symbol), data_config
