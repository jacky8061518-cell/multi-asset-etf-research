"""基金基本資料：幣別、費用率、規模、發行商、晨星類別。從 Yahoo Finance 抓取並快取。"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .data import DATA_DIR

META_FILE = DATA_DIR / "meta.csv"
COLUMNS = ["英文名稱", "幣別", "發行商", "費用率", "規模(百萬美元)", "晨星類別"]


def _fetch_one(ticker: str) -> dict:
    import yfinance as yf

    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:  # noqa: BLE001
        info = {}
    fee = info.get("netExpenseRatio")
    if fee is None and info.get("annualReportExpenseRatio") is not None:
        fee = info["annualReportExpenseRatio"] * 100   # 這個欄位是小數
    assets = info.get("totalAssets") or info.get("netAssets")
    return {
        "代碼": ticker,
        "英文名稱": info.get("longName") or info.get("shortName"),
        "幣別": info.get("currency") or "USD",
        "發行商": info.get("fundFamily"),
        "費用率": fee,
        "規模(百萬美元)": assets / 1e6 if assets else None,
        "晨星類別": info.get("category"),
    }


def load_meta(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    cached = None
    if META_FILE.exists():
        cached = pd.read_csv(META_FILE, index_col=0)
        missing = [t for t in tickers if t not in cached.index]
        if not refresh and not missing:
            return cached.reindex(tickers)
        todo = tickers if refresh else missing
    else:
        todo = tickers
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_fetch_one, todo))
        new = pd.DataFrame(rows).set_index("代碼")[COLUMNS]
    except Exception:  # noqa: BLE001
        new = pd.DataFrame(columns=COLUMNS)
    meta = new if cached is None else pd.concat([cached.drop(new.index, errors="ignore"), new])
    DATA_DIR.mkdir(exist_ok=True)
    meta.to_csv(META_FILE)
    return meta.reindex(tickers)
