import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import context as C
from src import portfolio as PF
from src import research as R
from src import universe as U

c = C.build()
p = C.portfolio(c)
w = p.weights
st.title("績效歸因")
if w.empty:
    st.warning("尚未建立組合。")
    st.stop()

periods = {
    "近 1 個月": c.end - pd.DateOffset(months=1),
    "近 3 個月": c.end - pd.DateOffset(months=3),
    "年初至今": pd.Timestamp(c.end.year, 1, 1),
    "近 1 年": c.end - pd.DateOffset(years=1),
}
label = st.radio("期間", list(periods), index=1, horizontal=True, key="p_attr_period")
start = periods[label]
saa = U.SAA[c.profile]
sleeve_map = c.uni["配置層級"]

attr = PF.brinson(c.rets, w, sleeve_map, saa, start, c.end)
tot = attr[["配置效果", "選擇效果", "交互效果", "合計"]].sum()
rp = (w * ((1 + c.rets.loc[start:c.end, w.index]).prod() - 1)).sum()
rb = rp - tot["合計"]

k = st.columns(5)
k[0].metric("組合報酬", f"{rp:.2%}")
k[1].metric("基準報酬", f"{rb:.2%}")
k[2].metric("超額報酬", f"{tot['合計']:+.2%}")
k[3].metric("配置效果", f"{tot['配置效果']:+.2%}")
k[4].metric("選擇效果", f"{tot['選擇效果'] + tot['交互效果']:+.2%}", help="含交互效果")
st.caption(f"{start:%Y-%m-%d} – {c.end:%Y-%m-%d}。基準為 {c.profile} 策略性配置，"
           "各層級以參考代碼計算；期初權重買進持有。")

st.dataframe(attr.style.format({k: "{:.1%}" for k in ["組合權重", "基準權重", "組合報酬", "基準報酬"]}
                               | {k: "{:+.2%}" for k in ["配置效果", "選擇效果", "交互效果", "合計"]},
                               na_rep="—"), width="stretch")

fig = go.Figure()
for col, color in [("配置效果", "#1f4e8c"), ("選擇效果", "#5aa0d8"), ("交互效果", "#c9d3e0")]:
    fig.add_bar(y=attr.index, x=attr[col], name=col, orientation="h", marker_color=color)
fig.update_layout(barmode="relative", height=420, xaxis_tickformat=".1%",
                  yaxis_autorange="reversed", margin=dict(t=10),
                  legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")

st.subheader("子基金表現")
pr = R.period_returns(c.rets[list(w.index) + sorted({U.SLEEVES[s][2] for s in U.SLEEVES})], c.end)
rows = []
for f in w.index:
    s = sleeve_map[f]
    ref = U.SLEEVES[s][2]
    rows.append({"代碼": f, "名稱": c.uni.loc[f, "名稱"], "配置層級": s, "權重": w[f],
                 "參考代碼": ref, **{f"{col}": pr.loc[f, col] for col in ["1 個月", "3 個月", "年初至今", "1 年"]},
                 "1 年超額": pr.loc[f, "1 年"] - pr.loc[ref, "1 年"],
                 "評等": p.table["評等"].get(f, "—")})
perf = pd.DataFrame(rows).set_index("代碼")
st.dataframe(perf, column_config=C.pct_cols(["權重", "1 個月", "3 個月", "年初至今", "1 年", "1 年超額"]),
             width="stretch")
st.caption(C.SOURCE_NOTE)
