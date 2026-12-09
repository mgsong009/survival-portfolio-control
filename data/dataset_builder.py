"""
dataset_builder.py — 통합 데이터 로딩 모듈

DataLoader + DataPreprocessor를 조합하여 여러 심볼의 데이터를 한 번에
불러오는 편의 클래스를 제공한다.

일반적인 사용 흐름:
  config = DataConfig(symbols=["SPY", "QQQ"], start="2015-01-01", end="2025-12-31")
  builder = DatasetBuilder(config)
  df_spy = builder.get("SPY")            # 단일 심볼
  all_data = builder.get_all()           # 전체 심볼 딕셔너리
"""

from dataclasses import dataclass

import pandas as pd

from data.data_loader import DataLoader
from data.data_preprocessor import DataPreprocessor


@dataclass
class DataConfig:
    """데이터 로딩 설정.

    Attributes:
        symbols   : 로드할 티커 심볼 목록.
        start     : 시작 날짜 문자열 (예: "2015-01-01").
        end       : 종료 날짜 문자열 (예: "2025-12-31").
        cache_dir : 캐시 CSV 저장 경로.
    """

    symbols: list[str]
    start: str
    end: str
    cache_dir: str = "outputs/data_cache"


class DatasetBuilder:
    """단일/다중 심볼 OHLCV 데이터를 로드하고 전처리하는 빌더.

    내부적으로 DataLoader(캐싱)와 DataPreprocessor(검증)를 사용한다.
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self.loader = DataLoader(cache_dir=config.cache_dir)
        self.preprocessor = DataPreprocessor()

    def get(self, symbol: str) -> pd.DataFrame:
        """단일 심볼의 전처리된 OHLCV DataFrame을 반환한다."""
        df = self.loader.load(symbol, self.config.start, self.config.end)
        return self.preprocessor.process(df)

    def get_all(self) -> dict[str, pd.DataFrame]:
        """config.symbols 전체를 로드하여 {symbol: DataFrame} 딕셔너리로 반환한다."""
        return {symbol: self.get(symbol) for symbol in self.config.symbols}


def load_data_config_from_yaml(yaml_path: str = "config/settings.yaml") -> DataConfig:
    """YAML 설정 파일에서 DataConfig를 생성하는 유틸 함수.

    app_config.py 를 거치지 않고 데이터만 독립적으로 로드할 때 사용한다.
    """
    import yaml

    with open(yaml_path, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    return DataConfig(
        symbols=cfg["data"]["symbols"],
        start=cfg["data"]["start"],
        end=cfg["data"]["end"],
        cache_dir=cfg["data"].get("cache_dir", "outputs/data_cache"),
    )
