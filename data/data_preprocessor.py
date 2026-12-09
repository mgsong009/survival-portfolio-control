"""
data_preprocessor.py — OHLCV 데이터 검증 및 전처리 모듈

DataLoader가 반환한 원시 DataFrame을 엔진에 입력하기 전에 정제하고 검증한다.

처리 흐름:
  clean()    → ffill로 결측치 보간, NaN 행 제거, 날짜 오름차순 정렬
  validate() → OHLC 열 존재 여부, NaN 없음, 값 > 0, OHLC 대소 관계 확인
  process()  → clean → validate 순서로 실행

clean 후 validate를 하는 이유:
  원시 데이터에 NaN이 있을 때 validate만 먼저 하면 에러가 발생한다.
  clean으로 NaN을 제거한 뒤 최종 정합성을 검사하는 구조이다.
"""

import pandas as pd


class DataPreprocessor:
    """OHLCV 데이터 전처리기.

    process() 한 번 호출로 정제된 DataFrame을 얻을 수 있다.
    """

    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close"]

    def validate(self, df: pd.DataFrame) -> None:
        """OHLCV 데이터의 유효성을 검사한다.

        검사 항목:
          1. Open/High/Low/Close 열 존재 여부
          2. NaN 없음
          3. 모든 값이 0보다 큼
          4. High ≥ Low (고가 ≥ 저가)
          5. High ≥ Close (고가 ≥ 종가)
          6. Low ≤ Close (저가 ≤ 종가)
        """
        missing = [column for column in self.REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        required = df[self.REQUIRED_COLUMNS]

        if required.isna().any().any():
            raise ValueError("OHLC data contains NaN values")

        if not (required > 0).all().all():
            raise ValueError("OHLC values must be greater than zero")

        if not (df["High"] >= df["Low"]).all():
            raise ValueError("High must be greater than or equal to Low")

        if not (df["High"] >= df["Close"]).all():
            raise ValueError("High must be greater than or equal to Close")

        if not (df["Low"] <= df["Close"]).all():
            raise ValueError("Low must be less than or equal to Close")

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """OHLCV 열만 추출하고 결측치를 처리한다.

        처리 순서:
          1. Open/High/Low/Close 열만 선택
          2. ffill: 공휴일 등으로 빠진 날의 값을 직전 값으로 보간
          3. dropna: ffill로도 채워지지 않은 맨 앞 NaN 행 제거
          4. sort_index: 날짜 오름차순 정렬 보장
        """
        missing = [column for column in self.REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        cleaned = df[self.REQUIRED_COLUMNS].copy()
        cleaned = cleaned.ffill().dropna()
        cleaned.sort_index(inplace=True)
        return cleaned

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """정제 후 검증을 수행하고 정합성이 확인된 DataFrame을 반환한다."""
        cleaned = self.clean(df)
        self.validate(cleaned)
        return cleaned
