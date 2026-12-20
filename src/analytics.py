"""量化指標、同類評分、報酬基礎風格分析（Sharpe 1992 RBSA）。"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TD = 252  # 年交易日


# ───────────────────────── 基本指標 ─────────────────────────
def ann_return(r: pd.Series) -> float:
    r = r.dropna()
    return float((1 + r).prod() ** (TD / len(r)) - 1) if len(r) else np.nan


def ann_vol(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TD))


def drawdown(r: pd.Series) -> pd.Series:
    nav = (1 + r.fillna(0)).cumprod()
    return nav / nav.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def fund_metrics(r: pd.Series, bench: pd.Series, rf: pd.Series) -> dict:
    """單一標的相對其同類基準的指標。三個序列需已對齊。"""
    ex = r - rf
    vol = ann_vol(r)
    cagr = ann_return(r)
    mdd = max_drawdown(r)
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(TD)

    bx = bench - rf
    beta = np.cov(ex, bx)[0, 1] / bx.var()
    alpha = (ex.mean() - beta * bx.mean()) * TD

    active = r - bench
    te = active.std() * np.sqrt(TD)

    # 上/下檔捕獲率用月報酬
    rm = (1 + r).resample("ME").prod() - 1
    bm = (1 + bench).resample("ME").prod() - 1
    up, dn = bm > 0, bm < 0
    up_cap = rm[up].mean() / bm[up].mean() if up.any() else np.nan
    dn_cap = rm[dn].mean() / bm[dn].mean() if dn.any() else np.nan

    # 一致性：滾動 12 個月超額報酬為正的比例
    # 用對數報酬滾動加總，比 rolling.apply(np.prod) 快兩個數量級
    lr = np.log1p(r) - np.log1p(bench)
    roll = lr.rolling(TD).sum().dropna()
    consistency = (roll > 0).mean() if len(roll) else np.nan

    return {
        "年化報酬": cagr,
        "年化波動": vol,
        "Sharpe": ex.mean() * TD / vol if vol else np.nan,
        "Sortino": ex.mean() * TD / downside if downside else np.nan,
        "最大回撤": mdd,
        "Calmar": cagr / abs(mdd) if mdd else np.nan,
        "Beta": beta,
        "Alpha": alpha,
        "追蹤誤差": te,
        "資訊比率": active.mean() * TD / te if te else np.nan,
        "上檔捕獲": up_cap,
        "下檔捕獲": dn_cap,
        "超額一致性": consistency,
    }


def benchmark_returns(rets: pd.DataFrame) -> dict[str, pd.Series]:
    b6040 = 0.6 * rets["ACWI"] + 0.4 * rets["AGG"]
    return {"股票": rets["ACWI"], "債券": rets["AGG"], "另類": b6040, "多重資產": b6040}


def metrics_table(rets: pd.DataFrame, uni: pd.DataFrame) -> pd.DataFrame:
    """rets 須已截到分析期間。缺資料（期間內未上市）的標的略過。"""
    benches = benchmark_returns(rets)
    rf = rets["BIL"].fillna(0)
    rows = {}
    for t, row in uni.iterrows():
        if t not in rets or rets[t].isna().mean() > 0.02:
            continue
        r = rets[t].fillna(0)
        rows[t] = fund_metrics(r, benches[row["資產類別"]].fillna(0), rf)
    return pd.DataFrame(rows).T


# ───────────────────────── 同類評分 ─────────────────────────
# 指標 → (預設權重, 越高越好?)
SCORE_FACTORS = {
    "Sharpe":   (0.20, True),
    "年化報酬": (0.15, True),
    "最大回撤": (0.15, True),   # 回撤是負數，越接近 0 越好
    "資訊比率": (0.15, True),
    "下檔捕獲": (0.10, False),
    "費用率":   (0.15, False),
    "規模":     (0.10, True),
}


def quant_score(table: pd.DataFrame, weights: dict[str, float], group: str = "資產類別") -> pd.Series:
    """在同類群組（資產類別或子類別）內做百分位排名，加權成 0–100 分。"""
    total = sum(weights.values()) or 1.0
    score = pd.Series(0.0, index=table.index)
    for f, (_, higher_better) in SCORE_FACTORS.items():
        w = weights.get(f, 0) / total
        if not w:
            continue
        pct = table.groupby(group)[f].rank(pct=True, ascending=higher_better)
        score += w * pct.fillna(0.5)
    return score * 100


QUAL_FACTORS = ["投資團隊", "投資流程", "風險控管", "成本", "營運與流動性"]


def qual_score(qual: pd.DataFrame) -> pd.Series:
    """質化 1–5 分 → 0–100 分。"""
    return (qual[QUAL_FACTORS].mean(axis=1) - 1) / 4 * 100


# ───────────────────────── 風格分析 ─────────────────────────
def style_analysis(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Sharpe RBSA：權重 ≥0 且和為 1，最小化追蹤殘差變異數。

    var(y - Xw) = w'Σw - 2w'c + var(y)，可解析求梯度。
    """
    n = X.shape[1]
    C = np.cov(np.column_stack([X, y]), rowvar=False)
    S, c, vy = C[:n, :n], C[:n, n], C[n, n]

    obj = lambda w: w @ S @ w - 2 * w @ c + vy
    jac = lambda w: 2 * S @ w - 2 * c
    res = minimize(
        obj, np.full(n, 1 / n), jac=jac, method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
        options={"maxiter": 500, "ftol": 1e-14},
    )
    w = np.clip(res.x, 0, None)
    w /= w.sum()
    r2 = 1 - obj(w) / vy
    return w, float(r2)


def rolling_style(y: pd.Series, X: pd.DataFrame, window: int = 104, step: int = 4) -> pd.DataFrame:
    """滾動風格權重（週資料，預設 2 年窗、每 4 週一點）。"""
    out = {}
    for end in range(window, len(y) + 1, step):
        w, _ = style_analysis(y.values[end - window:end], X.values[end - window:end])
        out[y.index[end - 1]] = w
    return pd.DataFrame(out, index=X.columns).T
