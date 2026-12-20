import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import analytics as A
from src import backtest as B
from src import context as C
from src import optimizer as O
from src import portfolio as PF
from src import universe as U

c = C.build()
p = C.portfolio(c)
w = p.weights
st.title("回測與波動控管")
if w.empty:
    st.warning("尚未建立組合。")
    st.stop()

b1, b2, b3, b4 = st.columns(4)
freq = b1.radio("再平衡", ["M", "Q"], index=1, horizontal=True,
                format_func={"M": "每月", "Q": "每季"}.get, key="p_bt_freq")
cost = b2.number_input("交易成本（bps，單邊）", 0.0, 100.0, 10.0, 5.0, key="p_bt_cost")
use_vc = b3.toggle("波動控管", value=True, key="p_bt_vc")
window = b4.select_slider("波動估計天數", [20, 40, 60, 120], value=60, key="p_bt_win")

acwi_vol = float(c.rets["ACWI"].std() * np.sqrt(252))
target_vol = U.RISK_PROFILES[c.profile] * acwi_vol
st.caption(f"風險屬性 {c.profile}：目標波動 {target_vol:.1%}"
           f"（全球股市長期波動 {acwi_vol:.1%} × {U.RISK_PROFILES[c.profile]:.0%}）")

saa = U.SAA[c.profile]
saa_w = pd.Series({U.SLEEVES[s][2]: v for s, v in saa.items() if v > 0}).groupby(level=0).sum()


@st.cache_data(show_spinner="執行回測…")
def run(weights: tuple, freq: str, cost: float):
    fw = pd.Series(dict(weights))
    return B.walk_forward(c.rets[list(fw.index)], "fixed", {}, O.Constraints(),
                          c.rets["BIL"].fillna(0), lookback=1, freq=freq, cost_bps=cost,
                          fixed_weights=fw)["nav"]


try:
    nav_p = run(tuple(w.items()), freq, cost)
    nav_b = run(tuple(saa_w.items()), freq, cost)
    nav_6040 = run((("ACWI", 0.6), ("AGG", 0.4)), freq, cost)
except ValueError as e:
    st.error(str(e))
    st.stop()

start = max(nav_p.index[0], nav_b.index[0], nav_6040.index[0])
navs = pd.DataFrame({"組合": nav_p, "策略性配置基準": nav_b, "60/40": nav_6040}).loc[start:].dropna()
daily = navs.pct_change().dropna()
rf = c.rets["BIL"].reindex(daily.index).fillna(0)
if use_vc:
    vc = PF.vol_control(daily["組合"], rf, target_vol, window=window)
    daily.insert(1, "組合（波動控管）", vc["報酬"])
navs = (1 + daily).cumprod()

common = c.first[list(w.index)].max()
st.caption(f"回測起點受限於最晚上市之子基金（{common:%Y-%m-%d}）。")


def perf(r: pd.Series) -> dict:
    ex = r - rf
    vol = A.ann_vol(r)
    mdd = A.max_drawdown(r)
    cagr = A.ann_return(r)
    worst = ((1 + r).rolling(252).apply(np.prod, raw=True) - 1).min()
    return {"年化報酬": cagr, "年化波動": vol, "Sharpe": ex.mean() * 252 / vol, "最大回撤": mdd,
            "Calmar": cagr / abs(mdd), "最差滾動 12 個月": worst}


tbl = pd.DataFrame({k: perf(daily[k]) for k in daily}).T
st.dataframe(tbl.style.format({"年化報酬": "{:.1%}", "年化波動": "{:.1%}", "Sharpe": "{:.2f}",
                               "最大回撤": "{:.1%}", "Calmar": "{:.2f}",
                               "最差滾動 12 個月": "{:.1%}"}), width="stretch")

colors = ["#1f4e8c", "#5aa0d8", "#9aa5b1", "#c27c2c"]
fig = px.line(navs, labels={"value": "", "index": "", "variable": ""},
              color_discrete_sequence=colors)
fig.update_layout(title="累積淨值", height=420, margin=dict(t=40),
                  legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
dd = daily.apply(A.drawdown)
fig = px.line(dd, labels={"value": "", "index": "", "variable": ""},
              color_discrete_sequence=colors)
fig.update_layout(title="回撤", height=360, yaxis_tickformat=".0%", showlegend=False,
                  margin=dict(t=40))
c1.plotly_chart(fig, width="stretch")

roll_vol = daily.rolling(window).std() * np.sqrt(252)
fig = px.line(roll_vol, labels={"value": "", "index": "", "variable": ""},
              color_discrete_sequence=colors)
fig.add_hline(y=target_vol, line_dash="dot", line_color="#b5473a")
fig.update_layout(title=f"滾動 {window} 日波動", height=360, yaxis_tickformat=".0%",
                  showlegend=False, margin=dict(t=40))
c2.plotly_chart(fig, width="stretch")

if use_vc:
    fig = px.area(vc["曝險"], labels={"value": "", "index": ""})
    fig.update_traces(line_color="#1f4e8c", fillcolor="rgba(31,78,140,0.15)")
    fig.update_layout(title="風險資產曝險（其餘為現金）", height=300, yaxis_tickformat=".0%",
                      showlegend=False, margin=dict(t=40), yaxis_range=[0, 1.05])
    st.plotly_chart(fig, width="stretch")

yearly = (1 + daily).groupby(daily.index.year).prod() - 1
st.dataframe(yearly.T.style.format("{:.1%}"), width="stretch")
st.caption(
    "組合權重固定為目前建議權重，期間內隨市場漂移，依再平衡頻率調回並扣除交易成本。"
    "波動控管依前期實現波動調整風險資產曝險，曝險上限 100%，其餘以短期公債（BIL）報酬計。"
    "策略性配置基準以各配置層級參考代碼建構。"
)
