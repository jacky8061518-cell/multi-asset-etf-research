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
        jump = fx.pct_change(fill_method=None).abs() > 0.20        # 匯率資料錯誤跳點
        fx = fx.mask(jump | jump.shift(-1, fill_value=False)).ffill()
        px[t] = px[t] * scale * fx
    us_days = px[calendar].dropna().index
    filled = px.ffill(limit=5)
    alive = px.notna().cumsum() > 0                     # 上市後才填
    alive &= px.bfill().notna()                         # 下市後不填
    return filled.where(alive).loc[us_days]


def to_returns(px: pd.DataFrame) -> pd.DataFrame:
    """日報酬；每檔各自從上市日開始，不用前值填補。"""
    return px.pct_change(fill_method=None).iloc[1:]


def fix_unadjusted_distributions(rets: pd.DataFrame, refs: dict[str, str],
                                 z: float = 8.0, min_resid: float = -0.05
                                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """偵測資料源尚未還原的配息（除息日淨值下跌但價格未調整）。

    以參考指標當日與前一日報酬迴歸（處理盧森堡、台灣等市場的時差），條件：
      1. 當日殘差低於 -z 個穩健標準差，且殘差本身低於 min_resid
      2. 前後三日殘差合計仍低於 -z 個標準差（時差造成的落差會在隔日回補，配息不會）
      3. 當日淨值實際下跌逾 3%（排除參考指標本身異常造成的誤判）
    符合者當日報酬改以模型推估值取代。回傳（修正後報酬, 修正紀錄）。
    """
    import numpy as np

    out = rets.copy()
    log = []
    # 1) 明顯錯誤價格：單日報酬絕對值超過 40%（非槓桿商品不可能），剔除
    bad = out.abs() > 0.40
    for fund in bad.columns[bad.any()]:
        for d in out.index[bad[fund]]:
            log.append({"代碼": fund, "日期": d, "原始報酬": out.loc[d, fund], "修正後報酬": None,
                        "參考代碼": "", "處理": "異常價格剔除"})
    out = out.mask(bad)
    # 2) 未還原配息
    for fund, ref in refs.items():
        df = pd.DataFrame({"y": out[fund], "x0": rets[ref], "x1": rets[ref].shift(1)}).dropna()
        if len(df) < 120:
            continue
        X = np.column_stack([np.ones(len(df)), df["x0"], df["x1"]])
        coef, *_ = np.linalg.lstsq(X, df["y"].values, rcond=None)
        pred = pd.Series(X @ coef, index=df.index)
        resid = df["y"] - pred
        sigma = 1.4826 * (resid - resid.median()).abs().median()
        r3 = resid.rolling(3, center=True, min_periods=2).sum()
        hit = ((resid < -z * sigma) & (resid < min_resid) & (r3 < -z * sigma)
               & (df["y"] < -0.03))                      # 配息必然使淨值實際下跌
        for d in resid.index[hit]:
            log.append({"代碼": fund, "日期": d, "原始報酬": df.loc[d, "y"],
                        "修正後報酬": pred[d], "參考代碼": ref, "處理": "未還原配息推估"})
            out.loc[d, fund] = pred[d]
    return out, pd.DataFrame(log, columns=["代碼", "日期", "原始報酬", "修正後報酬", "參考代碼", "處理"])
