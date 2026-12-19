"""滾動式（walk-forward）回測與歷史壓力測試。

每個再平衡日只用「當時以前」的回看期資料估計並最佳化，避免前視偏誤；
期間內權重隨價格漂移，再平衡時依換手率扣交易成本。
"""
import numpy as np
import pandas as pd

from .optimizer import BLViews, Constraints, optimize


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    """每月 / 每季最後一個交易日。"""
    s = pd.Series(index, index=index)
    return list(s.groupby(index.to_period(freq)).last())


def walk_forward(
    rets: pd.DataFrame,
    method: str,
    classes: dict[str, str],
    cons: Constraints,
    rf_series: pd.Series,
    lookback: int = 756,
    freq: str = "Q",
    cost_bps: float = 10.0,
    bl: BLViews | None = None,
    fixed_weights: pd.Series | None = None,
) -> dict:
    """rets 須為無缺值的日報酬。fixed_weights 給定時改為固定權重定期再平衡。"""
    rets = rets.dropna()
    idx = rets.index
    if len(idx) <= lookback + 21:
        raise ValueError("共同歷史資料不足，請縮短回看期或改選上市較久的標的。")

    dates = [d for d in rebalance_dates(idx, freq) if idx.get_loc(d) >= lookback]
    nav_parts, weight_hist, turnover = [], {}, []
    w_prev = pd.Series(0.0, index=rets.columns)
    level = 1.0

    for k, d in enumerate(dates):
        pos = idx.get_loc(d)
        if fixed_weights is not None:
            w = fixed_weights.reindex(rets.columns).fillna(0)
        else:
            window = rets.iloc[pos - lookback + 1: pos + 1]
            rf = float(rf_series.reindex(window.index).mean() * 252)
            w, _ = optimize(window, method, classes, cons, rf=rf, bl=bl)
        to = float((w - w_prev).abs().sum())
        turnover.append(to)
        weight_hist[d] = w
        level *= 1 - to * cost_bps / 1e4

        end = idx.get_loc(dates[k + 1]) if k + 1 < len(dates) else len(idx) - 1
        period = rets.iloc[pos + 1: end + 1]
        if period.empty:
            break
        growth = (1 + period).cumprod()
        value = growth.values @ w.values
        nav_parts.append(pd.Series(level * value, index=period.index))
        level *= value[-1]
        w_prev = pd.Series(growth.values[-1] * w.values / value[-1], index=rets.columns)

    nav = pd.concat(nav_parts)
    start = idx[idx.get_loc(dates[0])]
    nav = pd.concat([pd.Series([1.0], index=[start]), nav])
    return {
        "nav": nav,
        "weights": pd.DataFrame(weight_hist).T,
        "turnover": float(np.mean(turnover[1:])) if len(turnover) > 1 else 0.0,
    }


def stress_test(
    rets: pd.DataFrame, weights: pd.Series, scenarios: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """以目前權重套用歷史情境（買進持有近似）。情境期間尚未上市的標的不計入，並回報覆蓋率。"""
    rows = {}
    for name, (s, e) in scenarios.items():
        win = rets.loc[s:e, weights.index]
        if win.empty:
            continue
        cum = (1 + win).prod() - 1
        has = win.notna().mean() > 0.9
        cov_w = weights[has].sum()
        port = (weights[has] * cum[has]).sum() / cov_w if cov_w > 0 else np.nan
        row = {"組合報酬": port, "覆蓋率": cov_w}
        row.update({t: (cum[t] if has[t] else np.nan) for t in weights.index})
        rows[name] = row
    return pd.DataFrame(rows).T
