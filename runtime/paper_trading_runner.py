"""
paper_trading_runner.py — 실시간 Paper Trading 실행 모듈

실제 자금 없이 실시간 거래를 시뮬레이션한다. 매일 한 번 run_once()를 호출하면
최신 시장 데이터를 받아 현재 상태를 판정하고 포지션을 결정한다.

상태 영속성: StateStore(JSON)에 직전 실행의 상태/equity 를 저장하고 다음 실행에서 이어 쓴다.
백테스트 실험 경로와는 독립적으로 동작한다.
"""

import os
from datetime import datetime

import pandas as pd
import yfinance as yf

from data.data_loader import DataLoader


class PaperTradingRunner:
    """Paper Trading 실행기.

    매 호출마다:
      1. 최근 데이터 다운로드 (period="120d", 뒤 60행만 사용)
      2. 이전 상태/equity 로드 (StateStore)
      3. 현재 alpha 신호 계산
      4. 생존 지표 → 상태 → 위험 예산 → 최종 포지션 결정
      5. 결과를 CSV 로그에 추가
      6. 상태 저장 (StateStore)
    """

    def __init__(
        self,
        symbol,
        alpha_engine,
        survival_engine,
        state_classifier,
        risk_budget_engine,
        state_store,
        data_loader: DataLoader | None = None,
    ):
        self.symbol = symbol
        self.alpha_engine = alpha_engine
        self.survival_engine = survival_engine
        self.state_classifier = state_classifier
        self.risk_budget_engine = risk_budget_engine
        self.state_store = state_store
        self.data_loader = data_loader or DataLoader()

    def run_once(self) -> dict:
        """최신 데이터로 오늘의 상태와 최종 포지션을 결정하고, 로그·상태를 저장한다.

        Returns:
            dict: timestamp, symbol, prev_state, state, alpha_position, risk_budget,
                  final_position, last_equity, drawdown, tuw, recovery_speed, fragility
        """
        df = self._download_latest_data()
        alpha_result = self.alpha_engine.run(df)
        alpha_position = float(alpha_result["alpha_position"].iloc[-1])

        # 직전 실행에서 저장된 상태/equity 로드
        stored_state = self.state_store.load()
        prev_state = stored_state.get("last_state", "Normal")
        last_equity = float(stored_state.get("last_equity", 1.0))

        # last_equity를 기준으로 최근 equity 곡선을 재구성
        # (실전에서는 실제 계좌 잔고를 사용해야 하지만, Paper에서는 근사치)
        returns = df["Close"].pct_change().fillna(0.0)
        equity = last_equity * (1.0 + returns).cumprod()
        survival_vars = self.survival_engine.run(equity, returns)
        latest_vars = survival_vars.iloc[-1]

        state = self.state_classifier.classify_one(
            dd=float(latest_vars["drawdown"]),
            tuw=int(latest_vars["tuw"]),
            rs=float(latest_vars["recovery_speed"]),
            fg=float(latest_vars["fragility"]) if pd.notna(latest_vars["fragility"]) else 0.0,
            prev_state=prev_state,
        )
        risk_budget = float(self.risk_budget_engine.get_budget(state))
        final_position = float(max(0.0, min(1.0, alpha_position * risk_budget)))
        latest_equity = float(equity.iloc[-1])

        result = {
            "timestamp": datetime.now().isoformat(),
            "symbol": self.symbol,
            "prev_state": prev_state,
            "state": state,
            "alpha_position": alpha_position,
            "risk_budget": risk_budget,
            "final_position": final_position,
            "last_equity": latest_equity,
            "drawdown": float(latest_vars["drawdown"]),
            "tuw": int(latest_vars["tuw"]),
            "recovery_speed": float(latest_vars["recovery_speed"]),
            "fragility": float(latest_vars["fragility"])
            if pd.notna(latest_vars["fragility"])
            else None,
        }

        self._append_log(result)
        self.state_store.update(state, latest_equity)
        return result

    def _download_latest_data(self) -> pd.DataFrame:
        """period="120d" 데이터를 받아 정규화한 뒤 마지막 60행만 반환한다.

        여유 있게 받아 AlphaEngine 의 이동평균(momentum_ma_window 등) lookback 을 확보한다.
        """
        df = yf.download(self.symbol, period="120d", progress=False)
        if df.empty:
            raise ValueError(f"No data returned for {self.symbol}")

        return self.data_loader._normalize_ohlcv(df).tail(60)

    def _append_log(self, result: dict) -> None:
        """실행 결과를 CSV 로그에 한 행 추가한다 (파일이 없으면 헤더 포함 생성)."""
        path = "outputs/logs/paper_trading_log.csv"
        os.makedirs(os.path.dirname(path), exist_ok=True)

        row = pd.DataFrame([result])
        row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
