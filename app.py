"""多重資產 基金/ETF 研究與配置平台（作品集示範）

執行：.venv/bin/streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics as A
from src import backtest as B
from src import data as D
from src import optimizer as O
from src import universe as U

st.set_page_config(page_title="多重資產 ETF 研究與配置", layout="wide")

CLASS_COLORS = {"股票": "#2a6fdb", "債券": "#e08a1e", "另類": "#2e9e6a"}
PCT = "{:.1%}"


# ───────────────────────── 資料 ─────────────────────────
@st.cache_data(show_spinner="下載價格資料中…")
def get_returns(refresh_token: int) -> pd.DataFrame:
    px_ = D.load_prices(U.all_tickers(), refresh=refresh_token > 0)
    return D.to_returns(px_)


@st.cache_data(show_spinner="計算量化指標中…")
def get_metrics(rets: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    return A.metrics_table(rets.loc[start:], U.universe_df())


@st.cache_data(show_spinner="執行滾動回測中…")
def run_backtest(rets, tickers, method, classes, cons, lookback, freq, cost, bl, fixed=None):
    return B.walk_forward(
        rets[list(tickers)], method, dict(classes), cons, rets["BIL"].fillna(0),
        lookback=lookback, freq=freq, cost_bps=cost, bl=bl,
        fixed_weights=pd.Series(dict(fixed)) if fixed else None,
    )


@st.cache_data(show_spinner="計算滾動風格中…")
def get_rolling_style(wk_all: pd.DataFrame, target: str) -> pd.DataFrame:
    return A.rolling_style(wk_all[target], wk_all.drop(columns=target))


def weekly(r: pd.DataFrame | pd.Series):
    return (1 + r).resample("W-FRI").prod(min_count=1) - 1


def perf_row(r: pd.Series, rf: pd.Series) -> dict:
    ex = r - rf.reindex(r.index).fillna(0)
    vol = A.ann_vol(r)
    mdd = A.max_drawdown(r)
    cagr = A.ann_return(r)
    return {"年化報酬": cagr, "年化波動": vol, "Sharpe": ex.mean() * 252 / vol,
            "最大回撤": mdd, "Calmar": cagr / abs(mdd)}


uni = U.universe_df()
classes = uni["資產類別"].to_dict()

# ───────────────────────── 側欄 ─────────────────────────
with st.sidebar:
    st.header("全域設定")
    years = st.select_slider("分析期間（年）", options=[3, 5, 7, 10], value=5)
    if "refresh" not in st.session_state:
        st.session_state.refresh = 0
    if st.button("重新下載最新價格"):
        st.session_state.refresh += 1
        st.cache_data.clear()

try:
    rets = get_returns(st.session_state.refresh)
except Exception as e:  # noqa: BLE001
    st.error(f"價格資料載入失敗：{e}")
    st.stop()

end = rets.index[-1]
start = rets.index[rets.index.searchsorted(end - pd.DateOffset(years=years))]
rf_annual = float(rets.loc[start:, "BIL"].mean() * 252)
first_date = rets.apply(lambda s: s.first_valid_index())

with st.sidebar:
    st.caption(
        f"資料：Yahoo Finance 還原權息價格\n\n"
        f"期間：{start:%Y-%m-%d} ～ {end:%Y-%m-%d}\n\n"
        f"無風險利率（BIL 代理）：{rf_annual:.2%}"
    )
    st.divider()
    st.caption("同類基準：股票 → ACWI、債券 → AGG、另類 → 60/40")
    st.caption("僅供研究示範，不構成投資建議。")

st.title("多重資產 基金/ETF 研究與配置平台")
st.caption("篩選 → 量化 + 質化評分 → 風格分析 → 組合配置 → 滾動回測 → 壓力測試")

tabs = st.tabs(["① 基金池篩選", "② 量化 + 質化評分", "③ 風格分析",
                "④ 組合配置", "⑤ 滾動回測", "⑥ 壓力測試"])

# ───────────────────────── ① 篩選 ─────────────────────────
with tabs[0]:
    st.subheader("基金池篩選")
    c1, c2, c3 = st.columns(3)
    pick_cls = c1.multiselect("資產類別", U.ASSET_CLASSES, default=U.ASSET_CLASSES)
    max_fee = c2.slider("最高費用率（%）", 0.0, 1.0, 0.75, 0.05)
    min_hist = c3.slider("最短成立年數", 0, 15, years)

    hist_years = ((end - first_date.reindex(uni.index)).dt.days / 365.25).round(1)
    screen = uni.assign(成立年數=hist_years)
    passed = screen[
        screen["資產類別"].isin(pick_cls)
        & (screen["費用率"] <= max_fee)
        & (screen["成立年數"] >= min_hist)
    ]
    st.metric("通過篩選", f"{len(passed)} / {len(uni)} 檔")
    if min_hist < years:
        st.info(f"成立年數低於分析期間（{years} 年）的標的，在指標計算時會因資料不足被排除。")

    st.dataframe(
        screen.assign(通過=screen.index.isin(passed.index)),
        column_config={
            "費用率": st.column_config.NumberColumn(format="%.2f%%"),
            "成立年數": st.column_config.NumberColumn(format="%.1f 年"),
            "通過": st.column_config.CheckboxColumn(),
        },
        width="stretch", height=420,
    )

# ───────────────────────── ② 評分 ─────────────────────────
metrics = get_metrics(rets, start)
table = metrics.join(uni, how="inner").loc[lambda d: d.index.isin(passed.index)]
table.index.name = "代碼"

with tabs[1]:
    st.subheader("同類評分：量化百分位 + 質化盡職調查")
    if table.empty:
        st.warning("沒有標的通過篩選或有足夠資料。")
        st.stop()

    with st.expander("量化因子權重（各資產類別內做百分位排名）", expanded=False):
        cols = st.columns(len(A.SCORE_FACTORS))
        qw = {f: cols[i].slider(f, 0.0, 1.0, d, 0.05, key=f"w_{f}")
              for i, (f, (d, _)) in enumerate(A.SCORE_FACTORS.items())}

    with st.expander("質化評分（1–5 分，可直接編輯）", expanded=False):
        st.caption("流動性：成交量與價差｜發行商實力：規模與營運紀錄｜追蹤品質：追蹤誤差與複製方式｜"
                   "成本結構：費用與稅務｜策略適配：是否符合產品目標與團隊觀點")
        if "qual" not in st.session_state:
            st.session_state.qual = pd.DataFrame(3, index=uni.index, columns=A.QUAL_FACTORS)
        qual = st.data_editor(
            st.session_state.qual,
            column_config={f: st.column_config.NumberColumn(min_value=1, max_value=5, step=1)
                           for f in A.QUAL_FACTORS},
            key="qual_editor", width="stretch", height=300,
        )
    qual_weight = st.slider("質化分數占總分比重", 0.0, 1.0, 0.3, 0.05)

    table["量化分數"] = A.quant_score(table, qw)
    table["質化分數"] = A.qual_score(qual.reindex(table.index))
    table["總分"] = (1 - qual_weight) * table["量化分數"] + qual_weight * table["質化分數"]
    table["類內排名"] = table.groupby("資產類別")["總分"].rank(ascending=False).astype(int)
    table = table.sort_values(["資產類別", "總分"], ascending=[True, False])

    show_cols = ["名稱", "資產類別", "子類別", "總分", "量化分數", "質化分數", "類內排名",
                 "年化報酬", "年化波動", "Sharpe", "最大回撤", "資訊比率", "下檔捕獲", "費用率"]
    st.dataframe(
        table[show_cols],
        column_config={
            "總分": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
            "量化分數": st.column_config.NumberColumn(format="%.0f"),
            "質化分數": st.column_config.NumberColumn(format="%.0f"),
            "年化報酬": st.column_config.NumberColumn(format="percent"),
            "年化波動": st.column_config.NumberColumn(format="percent"),
            "最大回撤": st.column_config.NumberColumn(format="percent"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            "資訊比率": st.column_config.NumberColumn(format="%.2f"),
            "下檔捕獲": st.column_config.NumberColumn(format="%.2f"),
            "費用率": st.column_config.NumberColumn(format="%.2f%%"),
        },
        width="stretch", height=460,
    )

    fig = px.scatter(
        table.reset_index(), x="年化波動", y="年化報酬", color="資產類別", size="總分",
        text="代碼", hover_name="名稱", color_discrete_map=CLASS_COLORS, size_max=28,
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(title="風險 / 報酬（泡泡大小 = 總分）", height=480,
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

    with st.expander("完整指標說明"):
        st.markdown(
            "- **Sharpe / Sortino**：每單位總波動 / 下檔波動的超額報酬\n"
            "- **資訊比率**：相對同類基準的超額報酬 ÷ 追蹤誤差\n"
            "- **上/下檔捕獲**：基準上漲 / 下跌月份中，標的平均報酬 ÷ 基準平均報酬（下檔越低越好）\n"
            "- **超額一致性**：滾動 12 個月勝過基準的比例\n"
            "- 分數在**資產類別內**排名，避免拿債券和股票直接比較"
        )
        st.dataframe(table[["Alpha", "Beta", "追蹤誤差", "上檔捕獲", "超額一致性", "Calmar"]]
                     .style.format("{:.2f}"), width="stretch")

# ───────────────────────── ③ 風格分析 ─────────────────────────
with tabs[2]:
    st.subheader("報酬基礎風格分析（Returns-based Style Analysis）")
    st.caption("用週報酬回歸到一組風格指數（權重 ≥0、加總 100%），看出標的「實際上」像什麼資產。"
               "R² 越低，代表越多報酬來自風格指數以外（選股、特殊曝險）。")
    c1, c2 = st.columns([1, 2])
    target = c1.selectbox("分析標的", table.index,
                          format_func=lambda t: f"{t}　{uni.loc[t, '名稱']}")
    basis = list(U.STYLE_BASIS)
    cols = list(dict.fromkeys(basis + [target]))
    wk = weekly(rets.loc[start:, cols]).dropna()
    X = wk[[b for b in basis if b != target]]
    w, r2 = A.style_analysis(wk[target].values, X.values)
    style = pd.Series(w, index=X.columns).rename(index=U.STYLE_BASIS)
    resid_te = np.sqrt((1 - r2) * wk[target].var() * 52)

    c1.metric("R²", f"{r2:.2f}")
    c1.metric("風格外殘差波動（年化）", f"{resid_te:.1%}")
    if target in basis:
        c1.caption("此標的本身是風格指數之一，已從解釋變數中排除。")
    fig = px.bar(style[style > 0.005].sort_values(), orientation="h",
                 labels={"value": "風格權重", "index": ""})
    fig.update_layout(showlegend=False, height=360, xaxis_tickformat=".0%",
                      title=f"{target} 的風格組成（{years} 年）")
    c2.plotly_chart(fig, width="stretch")

    wk_all = weekly(rets[cols]).dropna()
    if len(wk_all) > 130:
        roll = get_rolling_style(wk_all, target)
        roll = roll.rename(columns=U.STYLE_BASIS)
        roll = roll.loc[:, roll.max() > 0.05]
        fig = px.area(roll, labels={"value": "權重", "index": "", "variable": "風格"})
        fig.update_layout(title="滾動風格（2 年窗）— 觀察風格漂移", height=420,
                          yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

# ───────────────────────── ④ 組合配置 ─────────────────────────
with tabs[3]:
    st.subheader("組合配置")
    n_top = {"股票": 3, "債券": 3, "另類": 2}
    # 每個子類別只取最高分一檔，避免重複曝險（例如兩檔高收益債）
    best_per_sub = table.sort_values("總分", ascending=False).drop_duplicates("子類別")
    default_sel = [t for c, g in best_per_sub.groupby("資產類別")
                   for t in g.nlargest(n_top.get(c, 2), "總分").index]
    sel = st.multiselect("納入標的（預設為各類總分前幾名）", table.index, default=default_sel,
                         format_func=lambda t: f"{t} {uni.loc[t, '名稱']}")

    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("配置方法", list(O.METHODS), format_func=O.METHODS.get, index=3)
    ub = c2.slider("單一標的上限", 0.10, 1.0, 0.30, 0.05)
    lb = c3.slider("單一標的下限", 0.0, 0.10, 0.02, 0.01)

    c1, c2, c3 = st.columns(3)
    eq = c1.slider("股票類比重區間", 0.0, 1.0, (0.20, 0.70), 0.05)
    fi = c2.slider("債券類比重區間", 0.0, 1.0, (0.20, 0.70), 0.05)
    alt = c3.slider("另類比重區間", 0.0, 1.0, (0.0, 0.20), 0.05)
    cons = O.Constraints(lb=lb, ub=ub, groups=(("股票", *eq), ("債券", *fi), ("另類", *alt)))

    bl = None
    if method == "black_litterman":
        st.markdown("**投資觀點**（絕對觀點：預期年化報酬與信心水準；先驗為等權重的均衡隱含報酬）")
        if "views" not in st.session_state:
            st.session_state.views = pd.DataFrame(
                {"代碼": [sel[0] if sel else "VOO"], "預期年化報酬": [0.08], "信心": [0.5]})
        views = st.data_editor(
            st.session_state.views, num_rows="dynamic", key="views_editor",
            column_config={
                "代碼": st.column_config.SelectboxColumn(options=list(table.index), required=True),
                "預期年化報酬": st.column_config.NumberColumn(format="percent", step=0.005),
                "信心": st.column_config.NumberColumn(min_value=0.01, max_value=0.99, step=0.05),
            })
        bl = O.BLViews(views=tuple(
            (r["代碼"], float(r["預期年化報酬"]), float(r["信心"]))
            for _, r in views.dropna().iterrows()))

    if len(sel) < 5:
        st.warning("請至少選 5 檔標的（參考台灣組合型基金：子基金不得少於 5 檔）。")
        st.stop()
    if err := O.check_feasible(len(sel), cons):
        st.error(err)
        st.stop()

    window = rets.loc[start:, sel].dropna()
    weights, info = O.optimize(window, method, classes, cons, rf=rf_annual, bl=bl)
    if info["msg"]:
        (st.warning if not info["ok"] else st.info)(info["msg"])

    _, cov = O.estimate(window)
    stats = O.portfolio_stats(weights, info["mu"], cov, rf_annual)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("預期年化報酬", PCT.format(stats["預期報酬"]))
    m2.metric("預期年化波動", PCT.format(stats["預期波動"]))
    m3.metric("預期 Sharpe", f"{stats['預期 Sharpe']:.2f}")
    m4.metric("有效標的數", f"{1 / (weights ** 2).sum():.1f}",
              help="1 / Σw²，衡量分散程度")
    if method != "black_litterman":
        st.caption("預期報酬為歷史樣本估計，僅作相對比較，不代表未來報酬。")

    rc = O.risk_contrib(weights.values, cov.values)
    alloc = pd.DataFrame({
        "名稱": uni.loc[sel, "名稱"], "資產類別": uni.loc[sel, "資產類別"],
        "權重": weights, "風險貢獻": rc, "預期報酬": info["mu"],
    })
    alloc.index.name = "代碼"
    c1, c2 = st.columns(2)
    long = alloc.reset_index().melt(id_vars=["代碼", "資產類別"], value_vars=["權重", "風險貢獻"])
    fig = px.bar(long, x="代碼", y="value", color="variable", barmode="group",
                 labels={"value": "", "variable": "", "代碼": ""},
                 color_discrete_sequence=["#2a6fdb", "#d1495b"])
    fig.update_layout(title="權重 vs 風險貢獻", yaxis_tickformat=".0%", height=400)
    c1.plotly_chart(fig, width="stretch")

    fig = px.sunburst(alloc.reset_index(), path=["資產類別", "代碼"], values="權重",
                      color="資產類別", color_discrete_map=CLASS_COLORS)
    fig.update_layout(title="資產類別配置", height=400)
    c2.plotly_chart(fig, width="stretch")

    st.dataframe(alloc.style.format({"權重": PCT, "風險貢獻": PCT, "預期報酬": PCT}),
                 width="stretch")

    corr = window.corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(title=f"相關係數矩陣（{years} 年日報酬）", height=520)
    st.plotly_chart(fig, width="stretch")

# ───────────────────────── ⑤ 回測 ─────────────────────────
with tabs[4]:
    st.subheader("滾動式回測（無前視偏誤）")
    st.caption("每個再平衡日只用當時以前的回看期資料重新估計與最佳化；期間內權重隨市場漂移，"
               "再平衡時依換手率扣交易成本。比較基準為 60% ACWI / 40% AGG 與同一組標的等權重。")
    c1, c2, c3 = st.columns(3)
    freq = c1.radio("再平衡頻率", ["M", "Q"], index=1, horizontal=True,
                    format_func={"M": "每月", "Q": "每季"}.get)
    lookback_y = c2.select_slider("估計回看期（年）", [1, 2, 3], value=3)
    cost = c3.number_input("單邊交易成本（bps）", 0.0, 100.0, 10.0, 5.0)

    common_start = first_date[sel + ["ACWI", "AGG"]].max()
    st.caption(f"所選標的共同資料起點：{common_start:%Y-%m-%d}（回測從其後 {lookback_y} 年開始）")
    args = dict(lookback=252 * lookback_y, freq=freq, cost=cost)
    try:
        bt = run_backtest(rets, tuple(sel), method, tuple(classes.items()), cons, bl=bl, **args)
        bt_eq = run_backtest(rets, tuple(sel), "equal", tuple(classes.items()), cons, bl=None, **args)
        bt_bm = run_backtest(rets, ("ACWI", "AGG"), "fixed", tuple(classes.items()), cons, bl=None,
                             fixed=(("ACWI", 0.6), ("AGG", 0.4)), **args)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    s0 = max(bt["nav"].index[0], bt_bm["nav"].index[0])
    navs = pd.DataFrame({
        f"策略：{O.METHODS[method]}": bt["nav"],
        "等權重": bt_eq["nav"],
        "60/40 基準": bt_bm["nav"],
    }).loc[s0:].dropna()
    navs = navs / navs.iloc[0]
    daily = navs.pct_change().dropna()

    perf = pd.DataFrame({c: perf_row(daily[c], rets["BIL"]) for c in navs}).T
    perf["平均換手率/次"] = [bt["turnover"], bt_eq["turnover"], bt_bm["turnover"]]
    st.dataframe(perf.style.format({"年化報酬": PCT, "年化波動": PCT, "最大回撤": PCT,
                                    "Sharpe": "{:.2f}", "Calmar": "{:.2f}",
                                    "平均換手率/次": PCT}), width="stretch")

    colors = ["#2a6fdb", "#9aa5b1", "#e08a1e"]
    fig = px.line(navs, labels={"value": "淨值", "index": "", "variable": ""},
                  color_discrete_sequence=colors, log_y=True)
    fig.update_layout(title="累積淨值（對數座標）", height=440, legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    dd = daily.apply(A.drawdown)
    fig = px.area(dd, labels={"value": "回撤", "index": "", "variable": ""},
                  color_discrete_sequence=colors)
    fig.update_traces(stackgroup=None, fill="tozeroy")
    fig.update_layout(title="回撤", yaxis_tickformat=".0%", height=380, showlegend=False)
    c1.plotly_chart(fig, width="stretch")

    yearly = (1 + daily).groupby(daily.index.year).prod() - 1
    fig = px.bar(yearly, barmode="group", labels={"value": "", "index": "", "variable": ""},
                 color_discrete_sequence=colors)
    fig.update_layout(title="年度報酬", yaxis_tickformat=".0%", height=380, showlegend=False)
    c2.plotly_chart(fig, width="stretch")

    if method != "equal":
        wh = bt["weights"]
        fig = px.area(wh, labels={"value": "權重", "index": "", "variable": ""})
        fig.update_layout(title="歷次再平衡權重", yaxis_tickformat=".0%", height=400)
        st.plotly_chart(fig, width="stretch")

# ───────────────────────── ⑥ 壓力測試 ─────────────────────────
with tabs[5]:
    st.subheader("歷史情境壓力測試")
    st.caption("以「④ 組合配置」目前的權重，套用歷史危機期間各標的實際報酬（買進持有近似）。"
               "情境當時尚未上市的標的不計入，並以覆蓋率標示。")
    bench_w = pd.Series({"ACWI": 0.6, "AGG": 0.4})
    st_port = B.stress_test(rets, weights, U.STRESS_SCENARIOS)
    st_bm = B.stress_test(rets, bench_w, U.STRESS_SCENARIOS)
    summary = pd.DataFrame({
        "組合": st_port["組合報酬"], "60/40 基準": st_bm["組合報酬"],
        "覆蓋率": st_port["覆蓋率"],
    })
    summary["相對基準"] = summary["組合"] - summary["60/40 基準"]
    summary.index = [f"{k}（{U.STRESS_SCENARIOS[k][0]} ～ {U.STRESS_SCENARIOS[k][1]}）"
                     for k in summary.index]

    fig = go.Figure()
    fig.add_bar(y=summary.index, x=summary["組合"], name="組合", orientation="h",
                marker_color="#2a6fdb")
    fig.add_bar(y=summary.index, x=summary["60/40 基準"], name="60/40 基準", orientation="h",
                marker_color="#e08a1e")
    fig.update_layout(barmode="group", xaxis_tickformat=".0%", height=440,
                      yaxis_autorange="reversed", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

    st.dataframe(summary.style.format(PCT).map(
        lambda v: "color:#d1495b" if isinstance(v, float) and v < 0 else "",
        subset=["組合", "60/40 基準", "相對基準"]), width="stretch")

    st.markdown("**各標的情境報酬**")
    detail = st_port.drop(columns=["組合報酬", "覆蓋率"]).astype(float)
    st.dataframe(detail.style.format(PCT, na_rep="未上市")
                 .background_gradient(cmap="RdYlGn", vmin=-0.4, vmax=0.2, axis=None)
                 .highlight_null(color="#eeeeee"),
                 width="stretch")
