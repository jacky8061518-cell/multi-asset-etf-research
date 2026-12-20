"""資產配置觀點：評價（Value）、循環（Cycle）、流動性（Liquidity）三面向評分與戰術調整。

評價與循環由投資團隊依研究判斷輸入；流動性面向另提供價格動能與趨勢等市場指標作為參考。
"""
import numpy as np
import pandas as pd

from .universe import SLEEVES

SCORE_RANGE = (-2, 2)
DIMENSIONS = ["評價", "循環", "流動性"]


def market_signals(rets: pd.DataFrame) -> pd.DataFrame:
    """以各配置層級參考代碼計算市場指標。"""
    rows = {}
    for sleeve, (_, _, ref) in SLEEVES.items():
        r = rets[ref].dropna()
        nav = (1 + r).cumprod()
        end = nav.index[-1]
        def ret_since(months):
            s = nav.loc[:end - pd.DateOffset(months=months)]
            return nav.iloc[-1] / s.iloc[-1] - 1 if len(s) else np.nan
        mom_12_1 = (nav.loc[:end - pd.DateOffset(months=1)].iloc[-1]
                    / nav.loc[:end - pd.DateOffset(months=12)].iloc[-1] - 1)
        ma200 = nav.rolling(200).mean().iloc[-1]
        vol_1y = r.iloc[-252:].std() * np.sqrt(252)
        vol_hist = r.rolling(252).std().dropna() * np.sqrt(252)
        rows[sleeve] = {
            "參考代碼": ref,
            "3 個月報酬": ret_since(3),
            "12-1 個月動能": mom_12_1,
            "相對 200 日均線": nav.iloc[-1] / ma200 - 1,
            "1 年波動": vol_1y,
            "波動歷史百分位": (vol_hist < vol_1y).mean() * 100,
        }
    return pd.DataFrame(rows).T


def liquidity_hint(sig: pd.DataFrame) -> pd.Series:
    """動能與趨勢同向時給 ±1，波動處於歷史高檔（>80 百分位）再減 1。"""
    trend = np.sign(sig["相對 200 日均線"].astype(float))
    mom = np.sign(sig["12-1 個月動能"].astype(float))
    base = np.where(trend == mom, trend, 0)
    stress = np.where(sig["波動歷史百分位"].astype(float) > 80, -1, 0)
    return pd.Series(np.clip(base + stress, *SCORE_RANGE), index=sig.index).astype(int)


def default_scores(sig: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(0, index=sig.index, columns=DIMENSIONS)
    df["流動性"] = liquidity_hint(sig)
    df["備註"] = ""
    return df


def composite(scores: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    total = sum(weights.values()) or 1.0
    return sum(scores[d].astype(float) * w for d, w in weights.items()) / total


def tactical_target(saa: pd.Series, score: pd.Series, per_point: float,
                    max_active: float, min_weight: float = 0.01) -> pd.DataFrame:
    """策略性配置 + 戰術調整。

    - 每分調整 per_point，單一層級偏離不超過 max_active
    - 戰術調整僅作用於策略性配置中已有比重的層級
    - 調整後低於 min_weight 的層級不配置，其餘重新歸一
    """
    tilt = (score.reindex(saa.index).fillna(0) * per_point).clip(-max_active, max_active)
    tilt = tilt.where(saa > 0, 0.0)
    raw = (saa + tilt).clip(lower=0)
    raw = raw.where(raw >= min_weight, 0.0)
    target = raw / raw.sum()
    return pd.DataFrame({"策略性配置": saa, "綜合分數": score.reindex(saa.index).fillna(0),
                         "戰術調整": target - saa, "目標配置": target})
