"""
data_loader.py — OHLCV 데이터 다운로드 및 캐싱 모듈

yfinance 라이브러리를 통해 주식/ETF의 OHLCV 데이터를 다운로드한다.
한 번 다운로드한 데이터는 CSV 파일로 캐싱하여 재실행 시 네트워크 없이 사용한다.

캐시 파일 명명 규칙: {symbol}_{start}_{end}.csv
  예) SPY_2015-01-01_2025-12-31.csv → outputs/data_cache/ 에 저장
"""

import os

import pandas as pd
import yfinance as yf


class DataLoader:
    """OHLCV 데이터 로더.

    load() 호출 시 캐시 파일이 존재하면 CSV에서 읽고,
    없으면 yfinance에서 다운로드 후 캐시에 저장한다.
    """

    def __init__(self, cache_dir: str = "outputs/data_cache"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """심볼과 기간을 받아 OHLCV DataFrame을 반환한다.

        Args:
            symbol : 티커 심볼 (예: "SPY", "QQQ").
            start  : 시작 날짜 문자열 (예: "2015-01-01").
            end    : 종료 날짜 문자열 (예: "2025-12-31").

        Returns:
            날짜 인덱스를 가진 DataFrame (Open, High, Low, Close, [Volume]).
        """
        cache_path = os.path.join(self.cache_dir, f"{symbol}_{start}_{end}.csv")

        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        else:
            try:
                df = yf.download(symbol, start=start, end=end, progress=False)
            except Exception as exc:
                raise RuntimeError(f"Failed to download data for {symbol}: {exc}") from exc

            if df.empty:
                raise ValueError(f"No data returned for {symbol} from {start} to {end}")

            df = self._normalize_ohlcv(df)
            df.to_csv(cache_path)
            return df

        df = self._normalize_ohlcv(df)
        if df.empty:
            raise ValueError(f"Cached data is empty for {symbol}: {cache_path}")
        return df

    def _normalize_ohlcv(self, df: pd.DataFrame) -> pd.DataFrame:
        """yfinance 반환값을 표준 OHLCV DataFrame으로 정규화한다.

        처리 내용:
          1. MultiIndex 컬럼 제거 (yfinance가 (Price, Ticker) 형태로 반환하는 경우)
          2. 타임존 정보 제거 (tz-aware → tz-naive 변환)
          3. 날짜 오름차순 정렬
          4. Open/High/Low/Close 열만 유지 (Volume 있으면 포함)
        """
        df = df.copy()

        # yfinance 0.2+ 에서 multi-ticker 다운로드 시 MultiIndex 컬럼이 생김
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        # tz-aware 인덱스는 비교 시 오류를 유발하므로 제거
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df.sort_index(inplace=True)

        required_columns = ["Open", "High", "Low", "Close"]
        missing = [column for column in required_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required OHLC columns: {missing}")

        columns = required_columns.copy()
        if "Volume" in df.columns:
            columns.append("Volume")

        return df[columns]
