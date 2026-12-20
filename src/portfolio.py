"""組合建構、法規檢核、波動控管、績效歸因、假設情境。"""
import numpy as np
import pandas as pd

from .universe import REG_LIMITS, SLEEVES


# ───────────────────────── 子基金權重 ─────────────────────────
def fund_weights(target: pd.Series, picks: dict[str, list[str]], score: pd.Series,
                 scheme: str = "等權") -> pd.Series:
    """把各配置層級的目標比重分給選定子基金。scheme：等權 / 依總分。"""
    out = {}
    for sleeve, w in target.items():
        funds = [f for f in picks.get(sleeve, []) if f in score.index]
        if w <= 0 or not funds:
            continue
        if scheme == "依總分":
            s = score[funds].clip(lower=1)
            share = s / s.sum()
        else:
            share = pd.Series(1 / len(funds), index=funds)
        for f, x in share.items():
            out[f] = out.get(f, 0) + w * x
    return pd.Series(out, dtype=float)


def unfunded(target: pd.Series, picks: dict[str, list[str]]) -> list[str]:
    return [s for s, w in target.items() if w > 1e-6 and not picks.get(s)]


# ───────────────────────── 法規與內規檢核 ─────────────────────────
def compliance(weights: pd.Series, uni: pd.DataFrame, cash: float = 0.0) -> pd.DataFrame:
    w = weights[weights > 1e-6]
    comm = w[uni.loc[w.index, "法規分類"] == "商品/期貨型"].sum()
    group = w[uni.loc[w.index, "施羅德"]].sum()
    fund_total = w.sum() * (1 - cash)
    rows = [
        ("子基金檔數", f"≥ {REG_LIMITS['min_funds']} 檔", f"{len(w)} 檔",
         len(w) >= REG_LIMITS["min_funds"]),
        ("單一子基金上限", f"≤ {REG_LIMITS['max_single']:.0%}", f"{w.max():.1%}（{w.idxmax()}）",
         w.max() <= REG_LIMITS["max_single"] + 1e-9),
        ("商品/期貨型 ETF 合計", f"≤ {REG_LIMITS['max_commodity']:.0%}", f"{comm:.1%}",
         comm <= REG_LIMITS["max_commodity"] + 1e-9),
        ("子基金投資總額", f"≥ {REG_LIMITS['min_fund_total']:.0%}", f"{fund_total:.1%}",
         fund_total >= REG_LIMITS["min_fund_total"] - 1e-9),
        ("集團子基金占比", "揭露", f"{group:.1%}", None),
    ]
    df = pd.DataFrame(rows, columns=["項目", "標準", "實際", "通過"])
    df["結果"] = df["通過"].map({True: "符合", False: "不符", None: "—"})
    return df.drop(columns="通過")


# ───────────────────────── 波動控管 ─────────────────────────
def vol_control(r: pd.Series, rf: pd.Series, target_vol: float, window: int = 60,
                max_exposure: float = 1.0) -> pd.DataFrame:
    """依前期實現波動調整風險資產曝險：曝險 = min(上限, 目標波動 / 實現波動)，其餘放現金。"""
    realized = r.rolling(window).std().shift(1) * np.sqrt(252)
    exposure = (target_vol / realized).clip(upper=max_exposure).fillna(max_exposure)
    rf = rf.reindex(r.index).fillna(0)
    out = exposure * r + (1 - exposure) * rf
    return pd.DataFrame({"報酬": out, "曝險": exposure})


# ───────────────────────── 績效歸因（Brinson） ─────────────────────────
def brinson(rets: pd.DataFrame, weights: pd.Series, sleeve_map: pd.Series,
            saa: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """以策略性配置 + 各層級參考代碼為基準，拆解配置效果、選擇效果與交互效果（期初權重買進持有）。"""
    w = rets.loc[start:end]
    cum = (1 + w).prod() - 1
    rows = {}
    rb_total = sum(saa[s] * cum[SLEEVES[s][2]] for s in saa.index if saa[s] > 0)
    for s in sorted(set(saa[saa > 0].index) | set(sleeve_map.reindex(weights.index).dropna())):
        ref = SLEEVES[s][2]
        wb = saa.get(s, 0.0)
        funds = weights[sleeve_map.reindex(weights.index) == s]
        wp = funds.sum()
        rb = cum[ref]
        rp = (funds * cum[funds.index]).sum() / wp if wp > 0 else rb
        rows[s] = {
            "組合權重": wp, "基準權重": wb, "組合報酬": rp if wp > 0 else np.nan, "基準報酬": rb,
            "配置效果": (wp - wb) * (rb - rb_total),
            "選擇效果": wb * (rp - rb),
            "交互效果": (wp - wb) * (rp - rb),
        }
    df = pd.DataFrame(rows).T
    df["合計"] = df[["配置效果", "選擇效果", "交互效果"]].sum(axis=1)
    return df


# ───────────────────────── 假設情境 ─────────────────────────
FACTORS = {"ACWI": "全球股市", "IEF": "美國公債", "HYG": "高收益債", "GLD": "黃金"}
HYPOTHETICAL = {
    "全球股市下跌 20%":      {"ACWI": -0.20},
    "利率急升（公債 -8%）":  {"IEF": -0.08},
    "衰退（股 -25%、債 +6%）": {"ACWI": -0.25, "IEF": 0.06},
    "停滯性通膨（股 -15%、債 -6%、金 +10%）": {"ACWI": -0.15, "IEF": -0.06, "GLD": 0.10},
    "信用事件（高收益 -12%、股 -10%）": {"HYG": -0.12, "ACWI": -0.10},
}


def factor_model(rets: pd.DataFrame, tickers: list[str], start: pd.Timestamp):
    """週報酬多因子迴歸（OLS）估計各子基金的因子敏感度，並回傳因子共變異數。"""
    cols = list(dict.fromkeys(list(FACTORS) + tickers))      # 因子本身也可能是子基金
    wk = (1 + rets.loc[start:, cols]).resample("W-FRI").prod(min_count=1) - 1
    X = wk[list(FACTORS)].dropna()
    X1 = np.column_stack([np.ones(len(X)), X.values])
    out = {}
    for t in tickers:
        y = wk[t].reindex(X.index)
        m = y.notna()
        if m.sum() < 52:
            continue
        coef, *_ = np.linalg.lstsq(X1[m.values], y[m].values, rcond=None)
        out[t] = coef[1:]
    return pd.DataFrame(out, index=list(FACTORS)).T, X.cov()


def full_shock(shocks: dict[str, float], fcov: pd.DataFrame) -> pd.Series:
    """未指定的因子以條件期望值推估：E[x_u | x_s] = Σ_us Σ_ss⁻¹ x_s。"""
    s_idx = [k for k in shocks if k in fcov.index]
    u_idx = [k for k in fcov.index if k not in s_idx]
    xs = np.array([shocks[k] for k in s_idx])
    xu = fcov.loc[u_idx, s_idx].values @ np.linalg.solve(fcov.loc[s_idx, s_idx].values, xs)
    return pd.concat([pd.Series(xs, s_idx), pd.Series(xu, u_idx)]).reindex(fcov.index)


def shock_impact(betas: pd.DataFrame, weights: pd.Series, shocks: dict[str, float],
                 fcov: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """回傳（各子基金對組合的貢獻, 完整因子情境）。"""
    x = full_shock(shocks, fcov)
    per_fund = betas @ x
    return per_fund.reindex(weights.index) * weights, x
