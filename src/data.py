"""價格資料：從 Yahoo Finance 下載還原權息收盤價，並快取到本機 CSV。"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICE_FILE = DATA_DIR / "prices.csv"
START = "2007-01-01"


def download_prices(tickers: list[str], start: str = START) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        tickers, start=start, auto_adjust=True, progress=False, threads=True
    )
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    px = px.dropna(how="all").sort_index()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px


def load_prices(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """讀快取；快取缺代碼或要求更新時重新下載。下載失敗時退回快取（雲端常被 Yahoo 限流）。"""
    cached = None
    if PRICE_FILE.exists():
        cached = pd.read_csv(PRICE_FILE, index_col=0, parse_dates=True)
        if not refresh and all(t in cached.columns for t in tickers):
            return cached[tickers]
    try:
        px = download_prices(tickers)
    except Exception:  # noqa: BLE001
        px = pd.DataFrame()
    if px.empty or len(px.columns) < len(tickers):
        if cached is not None:
            return cached[[t for t in tickers if t in cached.columns]]
        raise RuntimeError("無法從 Yahoo Finance 下載價格資料，請檢查網路連線。")
    DATA_DIR.mkdir(exist_ok=True)
    px.to_csv(PRICE_FILE)
    return px[[t for t in tickers if t in px.columns]]


def to_returns(px: pd.DataFrame) -> pd.DataFrame:
    """日報酬；每檔各自從上市日開始，不用前值填補。"""
    return px.pct_change(fill_method=None).iloc[1:]
