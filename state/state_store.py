"""
state_store.py — 상태 영속성 관리 모듈 (Paper/Live Trading용)

Paper Trading 모드에서 실행 간 상태를 유지하기 위해 JSON 파일에
포트폴리오 상태를 저장하고 불러온다.

저장 정보:
  last_state  : 직전 실행의 포트폴리오 상태 (Normal/Warning/Defense/Recovery)
  last_equity : 직전 실행의 자산 가치
  last_update : 저장 시각 (ISO 형식)

백테스트 모드에서는 사용하지 않는다.
"""

import json
import os
from datetime import datetime


class StateStore:
    """JSON 파일 기반 상태 저장소.

    파일이 없으면 기본값(Normal, equity=1.0)을 반환한다.
    """

    def __init__(self, path: str = "outputs/logs/state.json"):
        self.path = path

    def load(self) -> dict:
        """저장된 상태를 로드한다. 파일이 없으면 초기 기본값을 반환한다."""
        if not os.path.exists(self.path):
            return {"last_state": "Normal", "last_equity": 1.0}

        with open(self.path, encoding="utf-8") as file:
            return json.load(file)

    def save(self, state_dict: dict) -> None:
        """상태 dict를 JSON 파일로 저장한다. 디렉토리가 없으면 자동 생성한다."""
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(self.path, "w", encoding="utf-8") as file:
            json.dump(state_dict, file, indent=2)

    def get_previous_state(self) -> str:
        """직전 실행의 상태 문자열만 반환하는 편의 메서드."""
        return self.load().get("last_state", "Normal")

    def update(self, state: str, equity: float) -> None:
        """현재 상태와 자산 가치를 저장한다. last_update는 자동으로 기록된다."""
        self.save(
            {
                "last_state": state,
                "last_equity": float(equity),
                "last_update": datetime.now().isoformat(),
            }
        )
