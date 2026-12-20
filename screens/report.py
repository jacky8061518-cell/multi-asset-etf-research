import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics as A
from src import context as C
from src import research as R
from src import universe as U

c = C.build()
t = C.rated(c)
st.title("子基金報告")

options = list(c.uni.index)
default = options.index("SEMNX") if "SEMNX" in options else 0
fund = st.selectbox("子基金", options, index=default, key="p_report_fund",
                    format_func=lambda x: f"{x}　{c.uni.loc[x, '名稱']}")
u = c.uni.loc[fund]
sleeve = u["配置層級"]
ref = U.SLEEVES[sleeve][2]
peers = c.uni.index[c.uni["配置層級"] == sleeve]

# ── 基本資料
st.subheader(u["名稱"])
info = {
    "代碼": fund, "英文名稱": u["英文名稱"], "發行商": u["發行商"], "類型": u["類型"],
    "管理方式": u["管理方式"], "配置層級": sleeve, "子類別": u["子類別"],
    "晨星類別": u["晨星類別"], "計價幣別": u["幣別"],
    "費用率": f"{u['費用率']:.2f}%" if pd.notna(u["費用率"]) else "—",
    "規模（百萬美元）": f"{u['規模(百萬美元)']:,.0f}" if pd.notna(u["規模(百萬美元)"]) else "—",
    "資料起始": f"{c.first[fund]:%Y-%m-%d}",
}
cols = st.columns(4)
for i, (k, v) in enumerate(info.items()):
    cols[i % 4].markdown(f"<small style='color:#6b7280'>{k}</small><br>{v if pd.notna(v) else '—'}",
                         unsafe_allow_html=True)

if fund in t.index:
    r = t.loc[fund]
    m = st.columns(4)
    m[0].metric("評等", r["評等"])
    m[1].metric("名單", r["名單"])
    m[2].metric("總分", f"{r['總分']:.0f}")
    m[3].metric("同類排名", f"{int(r['同類排名'])} / {int(r['同類檔數'])}")
else:
    st.info("此子基金不在可投資範圍或分析期間資料不足，未列入評等。")

# ── 區間與曆年報酬
st.subheader("報酬")
pr = R.period_returns(c.rets[list(peers) + ([ref] if ref not in peers else [])], c.end)
peer_med = pr.loc[[p for p in peers if p != fund]].median()
pr_view = pd.DataFrame({fund: pr.loc[fund], f"參考指標 {ref}": pr.loc[ref],
                        "同類中位數": peer_med}).T
pct_rank = (pr.loc[peers].rank(pct=True).loc[fund] * 100).round(0)
pr_view.loc["同類百分位"] = pct_rank
st.dataframe(pr_view.style.format(lambda v: "—" if pd.isna(v) else f"{v:.1%}",
                                  subset=pd.IndexSlice[pr_view.index[:3], :])
             .format(lambda v: "—" if pd.isna(v) else f"{v:.0f}",
                     subset=pd.IndexSlice[["同類百分位"], :]), width="stretch")

cal = R.calendar_returns(c.rets[list(peers) + ([ref] if ref not in peers else [])])
cal_view = pd.DataFrame({fund: cal.loc[fund], f"參考指標 {ref}": cal.loc[ref],
                         "同類中位數": cal.loc[[p for p in peers if p != fund]].median()}).T
cal_view.columns = [f"{y}" if y < c.end.year else f"{y} 年初至今" for y in cal_view.columns]
st.dataframe(cal_view.style.format(lambda v: "—" if pd.isna(v) else f"{v:.1%}"), width="stretch")

# ── 走勢
s = c.rets.loc[c.start:, [fund, ref]].dropna()
if len(s) > 60:
    nav = (1 + s).cumprod()
    fig = go.Figure()
    fig.add_scatter(x=nav.index, y=nav[fund], name=fund, line=dict(color="#1f4e8c", width=2))
    fig.add_scatter(x=nav.index, y=nav[ref], name=ref, line=dict(color="#9aa5b1", width=1.5))
    fig.update_layout(title="累積報酬", height=360, margin=dict(t=40),
                      legend=dict(orientation="h", y=-0.15))
    c1, c2 = st.columns(2)
    c1.plotly_chart(fig, width="stretch")

    active = np.log1p(s[fund]) - np.log1p(s[ref])
    roll = np.expm1(active.rolling(252).sum()).dropna()
    fig = px.area(roll, labels={"value": "", "index": ""})
    fig.update_traces(line_color="#1f4e8c", fillcolor="rgba(31,78,140,0.15)")
    fig.update_layout(title=f"滾動 12 個月超額報酬（相對 {ref}）", height=360, showlegend=False,
                      yaxis_tickformat=".0%", margin=dict(t=40), xaxis_title=None)
    c2.plotly_chart(fig, width="stretch")

    if fund in c.metrics.index:
        mt = c.metrics.loc[fund]
        rows = {k: mt[k] for k in ["年化報酬", "年化波動", "Sharpe", "Sortino", "最大回撤",
                                   "Alpha", "Beta", "追蹤誤差", "資訊比率", "上檔捕獲",
                                   "下檔捕獲", "超額一致性"]}
        st.dataframe(pd.DataFrame(rows, index=[f"{c.years} 年"]).style.format(
            {k: "{:.1%}" for k in ["年化報酬", "年化波動", "最大回撤", "Alpha", "追蹤誤差",
                                  "超額一致性"]} | {k: "{:.2f}" for k in ["Sharpe", "Sortino",
                                  "Beta", "資訊比率", "上檔捕獲", "下檔捕獲"]}),
            width="stretch")
        st.caption(f"Alpha、Beta、資訊比率、捕獲率相對同類基準（{U.BENCHMARK_LABEL[u['資產類別']]}）。")

# ── 風格分析
st.subheader("報酬風格分析")
basis = [b for b in U.STYLE_BASIS if b != fund]
wk = (1 + c.rets.loc[c.start:, basis + [fund]]).resample("W-FRI").prod(min_count=1) - 1
wk = wk.dropna()
if len(wk) > 52:
    w, r2 = A.style_analysis(wk[fund].values, wk[basis].values)
    style = pd.Series(w, index=[U.STYLE_BASIS[b] for b in basis])
    style = style[style > 0.005].sort_values()
    c1, c2 = st.columns([2, 1])
    fig = px.bar(style, orientation="h", labels={"value": "", "index": ""})
    fig.update_traces(marker_color="#1f4e8c")
    fig.update_layout(height=320, showlegend=False, xaxis_tickformat=".0%", margin=dict(t=10))
    c1.plotly_chart(fig, width="stretch")
    c2.metric("R²", f"{r2:.2f}")
    c2.metric("非風格殘差波動（年化）", f"{np.sqrt((1 - r2) * wk[fund].var() * 52):.1%}")
    c2.caption("以週報酬對風格指數做受限迴歸（權重非負、合計 100%）。")
else:
    st.info("資料不足，無法進行風格分析。")

st.caption(C.SOURCE_NOTE)
