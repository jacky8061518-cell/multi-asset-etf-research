"""子基金研究：區間報酬、曆年報酬、同類評等與名單。"""
import numpy as np
import pandas as pd

from . import analytics as A

RATING_BANDS = [(80, "A"), (60, "B"), (40, "C"), (20, "D"), (-1, "E")]
LIST_BY_RATING = {"A": "核准", "B": "核准", "C": "觀察", "D": "不納入", "E": "不納入"}
LISTS = ["核准", "觀察", "不納入"]


def period_returns(rets: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """1 個月、3 個月、年初至今、1 年、3 年與 5 年年化報酬。區間內資料不足 90% 者為空值。"""
    specs = [("1 個月", end - pd.DateOffset(months=1), None),
             ("3 個月", end - pd.DateOffset(months=3), None),
             ("年初至今", pd.Timestamp(end.year, 1, 1), None),
             ("1 年", end - pd.DateOffset(years=1), None),
             ("3 年(年化)", end - pd.DateOffset(years=3), 3),
             ("5 年(年化)", end - pd.DateOffset(years=5), 5)]
    out = {}
    for label, start, ann in specs:
        w = rets.loc[start:end]
        cum = (1 + w).prod(min_count=1) - 1
        if ann:
            cum = (1 + cum) ** (1 / ann) - 1
        out[label] = cum.where(w.notna().mean() > 0.9)
    return pd.DataFrame(out)


def calendar_returns(rets: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    """近 N 個完整曆年 + 年初至今。當年資料不足 90% 者為空值。"""
    g = rets.groupby(rets.index.year)
    cum = g.apply(lambda x: (1 + x).prod(min_count=1) - 1)
    cover = g.apply(lambda x: x.notna().mean())
    cum = cum.where(cover > 0.9)
    return cum.tail(years + 1).T


def rate(table: pd.DataFrame, qual: pd.DataFrame, weights: dict, peer: str,
         qual_weight: float) -> pd.DataFrame:
    """依同類群組計算量化分數、質化分數、總分、評等與名單。"""
    t = table.copy()
    t["規模"] = t["規模(百萬美元)"]
    t["量化分數"] = A.quant_score(t, weights, group=peer)
    q = qual.reindex(t.index)
    t["質化分數"] = A.qual_score(q)
    t["總分"] = (1 - qual_weight) * t["量化分數"] + qual_weight * t["質化分數"]
    t["同類百分位"] = t.groupby(peer)["總分"].rank(pct=True) * 100
    t["同類排名"] = t.groupby(peer)["總分"].rank(ascending=False).astype(int)
    t["同類檔數"] = t.groupby(peer)["總分"].transform("size")
    t["評等"] = t["同類百分位"].map(lambda p: next(r for lim, r in RATING_BANDS if p > lim))
    override = q["名單覆核"].replace("", np.nan) if "名單覆核" in q else pd.Series(np.nan, t.index)
    t["名單"] = override.fillna(t["評等"].map(LIST_BY_RATING))
    return t
