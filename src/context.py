"""各頁共用的資料載入、設定與組合狀態。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

from . import analytics as A
from . import data as D
from . import meta as M
from . import optimizer as O
from . import portfolio as PF
from . import research as R
from . import universe as U
from . import views as V

PCT = "{:.1%}"
CLASS_COLORS = {"股票": "#2a5ca8", "債券": "#c27c2c", "另類": "#3c8c6c", "多重資產": "#7a5ca8"}
SOURCE_NOTE = "資料來源：Yahoo Finance 還原權息價格；非美元標的依當日匯率換算為美元。"


# ───────────────────────── 載入 ─────────────────────────
@st.cache_data(show_spinner="載入資料…")
def _load(token: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    refresh = token > 0
    meta = M.load_meta(U.all_tickers(), refresh=refresh)
    ccy = meta["幣別"].fillna("USD").to_dict()
    fx = D.fx_tickers(ccy)
    px = D.prepare(D.load_prices(U.all_tickers() + fx, refresh=refresh), ccy)
    rets = D.to_returns(px.drop(columns=fx, errors="ignore"))
    u = U.universe_df()
    funds = u.index[u["類型"] == "共同基金"]
    refs = {f: U.DQ_REF.get(f, U.SLEEVES[u.loc[f, "配置層級"]][2]) for f in funds}
    rets, dq = D.fix_unadjusted_distributions(rets, refs)
    return rets, meta, dq


def _universe(meta: pd.DataFrame) -> pd.DataFrame:
    u = U.universe_df().join(meta)
    for t, fee in U.FEE_OVERRIDE.items():
        u.loc[t, "費用率"] = fee
    u.loc[u["施羅德"], "發行商"] = "Schroders"
    u.loc[u["名稱"].str.contains("Hartford"), "發行商"] = "Hartford Funds（Schroders 副顧問）"
    u["費用率"] = pd.to_numeric(u["費用率"], errors="coerce")
    return u


@st.cache_data(show_spinner="計算指標…")
def _metrics(rets: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    return A.metrics_table(rets.loc[start:], U.universe_df())


def setting(key: str, default):
    """讀取側欄或各頁設定（未設定時用預設值）。"""
    return st.session_state.get(key, default)


def build() -> SimpleNamespace:
    try:
        rets, meta, dq = _load(setting("refresh", 0))
    except Exception as e:  # noqa: BLE001
        st.error(f"資料載入失敗：{e}")
        st.stop()
    uni = _universe(meta)
    end = rets.index[-1]
    years = setting("p_years", 3)
    start = rets.index[rets.index.searchsorted(end - pd.DateOffset(years=years))]
    first = rets.apply(lambda s: s.first_valid_index())
    return SimpleNamespace(
        rets=rets, uni=uni, end=end, start=start, years=years, first=first, dq=dq,
        rf=float(rets.loc[start:, "BIL"].mean() * 252),
        profile=setting("p_profile", "平衡"),
        metrics=_metrics(rets, start),
        history=((end - first.reindex(uni.index)).dt.days / 365.25).round(1),
    )


# ───────────────────────── 可投資範圍 ─────────────────────────
SCREEN_DEFAULTS = {
    "p_f_class": U.ASSET_CLASSES, "p_f_style": ["被動", "主動"], "p_f_type": ["ETF", "共同基金"],
    "p_f_fee": 1.5, "p_f_aum": 0, "p_f_hist": None,
}


def eligible(c: SimpleNamespace) -> pd.DataFrame:
    g = {k: setting(k, v) for k, v in SCREEN_DEFAULTS.items()}
    hist_min = g["p_f_hist"] if g["p_f_hist"] is not None else c.years
    u = c.uni.assign(資料年數=c.history)
    aum = u["規模(百萬美元)"]
    return u[
        u["資產類別"].isin(g["p_f_class"]) & u["管理方式"].isin(g["p_f_style"])
        & u["類型"].isin(g["p_f_type"])
        & ((u["費用率"] <= g["p_f_fee"]) | u["費用率"].isna())
        & ((aum >= g["p_f_aum"]) | aum.isna())
        & (u["資料年數"] >= hist_min)
    ]


# ───────────────────────── 評等 ─────────────────────────
def qual_store(c: SimpleNamespace) -> pd.DataFrame:
    if "qual_store" not in st.session_state:
        q = pd.DataFrame(3, index=c.uni.index, columns=A.QUAL_FACTORS)
        q["名單覆核"] = ""
        st.session_state.qual_store = q
    return st.session_state.qual_store


def factor_weights() -> dict[str, float]:
    return {f: setting(f"p_w_{f}", d) for f, (d, _) in A.SCORE_FACTORS.items()}


def rated(c: SimpleNamespace) -> pd.DataFrame:
    el = eligible(c)
    table = c.metrics.join(c.uni, how="inner").loc[lambda d: d.index.isin(el.index)]
    table.index.name = "代碼"
    if table.empty:
        return table
    return R.rate(table, qual_store(c), factor_weights(), setting("p_peer", "配置層級"),
                  setting("p_qual_w", 0.3))


# ───────────────────────── 配置觀點 ─────────────────────────
def vcl_store(c: SimpleNamespace) -> pd.DataFrame:
    if "vcl_store" not in st.session_state:
        st.session_state.vcl_store = V.default_scores(V.market_signals(c.rets))
    return st.session_state.vcl_store


def dim_weights() -> dict[str, float]:
    return {d: setting(f"p_dim_{d}", 1.0) for d in V.DIMENSIONS}


def target(c: SimpleNamespace) -> pd.DataFrame:
    saa = U.SAA[c.profile]
    score = V.composite(vcl_store(c), dim_weights())
    return V.tactical_target(saa, score, setting("p_per_point", 0.02), setting("p_max_active", 0.05))


# ───────────────────────── 組合 ─────────────────────────
def default_picks(table: pd.DataFrame, tgt: pd.Series) -> dict[str, list[str]]:
    picks = {}
    for sleeve, w in tgt.items():
        pool = table[table["配置層級"] == sleeve].sort_values("總分", ascending=False)
        approved = pool[pool["名單"] == "核准"]
        pool = approved if not approved.empty else pool
        n = 2 if w >= 0.10 else 1
        picks[sleeve] = list(pool.index[:n]) if w > 0 else []
    return picks


def portfolio(c: SimpleNamespace) -> SimpleNamespace:
    table = rated(c)
    tgt = target(c)
    defaults = default_picks(table, tgt["目標配置"])
    picks = {s: [f for f in setting(f"p_pick_{s}", defaults[s]) if f in table.index]
             for s in tgt.index}
    method = setting("p_method", "目標權重")
    scheme = setting("p_scheme", "等權")
    weights = PF.fund_weights(tgt["目標配置"], picks, table["總分"], scheme)
    info = {"msg": "", "ok": True}
    if method != "目標權重" and len(weights) >= 2:
        sel = list(weights.index)
        window = c.rets.loc[c.start:, sel].dropna()
        cls_target = tgt["目標配置"].groupby(lambda s: U.SLEEVES[s][0]).sum()
        band = setting("p_band", 0.10)
        groups = tuple((k, max(0.0, v - band), min(1.0, v + band)) for k, v in cls_target.items()
                       if any(c.uni.loc[sel, "資產類別"] == k))
        cons = O.Constraints(lb=0.0, ub=U.REG_LIMITS["max_single"], groups=groups)
        if not O.check_feasible(len(sel), cons):
            weights, info = O.optimize(window, method, c.uni["資產類別"].to_dict(), cons, rf=c.rf)
            weights = weights[weights > 1e-4]
            weights /= weights.sum()
    return SimpleNamespace(table=table, target=tgt, picks=picks, weights=weights,
                           method=method, info=info, unfunded=PF.unfunded(tgt["目標配置"], picks))


# ───────────────────────── 表格編輯保存 ─────────────────────────
def persistent_editor(store_key: str, widget_key: str, **kw) -> pd.DataFrame:
    """data_editor 的內容在切換頁面後仍保留。"""
    def _sync():
        delta = st.session_state[widget_key]
        df = st.session_state[store_key].copy()
        for i, row in delta.get("edited_rows", {}).items():
            for col, v in row.items():
                df.iloc[int(i), df.columns.get_loc(col)] = v
        st.session_state[store_key] = df
    return st.data_editor(st.session_state[store_key], key=widget_key, on_change=_sync, **kw)


def pct_cols(cols, fmt="percent"):
    return {c: st.column_config.NumberColumn(format=fmt) for c in cols}
