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


def fx_tickers(currencies: dict[str, str]) -> list[str]:
    """非美元標的需要的匯率代碼（每 1 單位外幣兌美元）。"""
    return sorted({f"{c.upper()}USD=X" for c in currencies.values() if c and c.upper() != "USD"})


def prepare(px: pd.DataFrame, currencies: dict[str, str], calendar: str = "SPY") -> pd.DataFrame:
    """統一為美元計價、對齊美股交易日。

    - 外幣淨值乘上當日匯率換成美元（GBp 先除以 100）
    - 盧森堡、台灣等不同假日造成的缺值，以前值補最多 5 天（只補上市期間內）
    """
    px = px.copy()
    for t, c in currencies.items():
        if t not in px or not c or c.upper() == "USD":
            continue
        fx = px.get(f"{c.upper()}USD=X")
        if fx is None:
            px = px.drop(columns=t)
            continue
        scale = 0.01 if c == "GBp" else 1.0
        px[t] = px[t] * scale * fx.ffill()
    us_days = px[calendar].dropna().index
    filled = px.ffill(limit=5)
    alive = px.notna().cumsum() > 0                     # 上市後才填
    alive &= px.bfill().notna()                         # 下市後不填
    return filled.where(alive).loc[us_days]


def to_returns(px: pd.DataFrame) -> pd.DataFrame:
    """日報酬；每檔各自從上市日開始，不用前值填補。"""
    return px.pct_change(fill_method=None).iloc[1:]
