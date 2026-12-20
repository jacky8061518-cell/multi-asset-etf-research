import plotly.graph_objects as go
import streamlit as st

from src import context as C
from src import universe as U
from src import views as V

c = C.build()
st.title("配置觀點")
st.caption(f"風險屬性：{c.profile}　｜　資料日期：{c.end:%Y-%m-%d}")

p1, p2, p3 = st.columns(3)
p1.slider("每分調整幅度", 0.0, 0.05, 0.02, 0.005, format="%.3f", key="p_per_point")
p2.slider("單一層級偏離上限", 0.0, 0.15, 0.05, 0.01, key="p_max_active")
with p3.popover("面向權重"):
    for d in V.DIMENSIONS:
        st.number_input(d, 0.0, 3.0, 1.0, 0.5, key=f"p_dim_{d}")

sig = V.market_signals(c.rets)
store = C.vcl_store(c)

st.subheader("評分")
st.caption("評價、循環、流動性三面向，-2 至 +2。流動性預設值取自價格趨勢與動能，可覆寫。")
C.persistent_editor(
    "vcl_store", "vcl_editor",
    column_config={
        **{d: st.column_config.NumberColumn(min_value=-2, max_value=2, step=1)
           for d in V.DIMENSIONS},
        "備註": st.column_config.TextColumn(width="large"),
    },
    width="stretch", height=560,
)
if st.button("流動性重設為市場指標建議值"):
    s = st.session_state.vcl_store.copy()
    s["流動性"] = V.liquidity_hint(sig)
    st.session_state.vcl_store = s
    st.rerun()

st.subheader("市場指標")
st.dataframe(
    sig,
    column_config={
        **C.pct_cols(["3 個月報酬", "12-1 個月動能", "相對 200 日均線", "1 年波動"]),
        "波動歷史百分位": st.column_config.NumberColumn(format="%.0f"),
    },
    width="stretch",
)

st.subheader("目標配置")
tgt = C.target(c)
tgt.insert(0, "資產類別", [U.SLEEVES[s][0] for s in tgt.index])
st.dataframe(
    tgt,
    column_config={**C.pct_cols(["策略性配置", "戰術調整", "目標配置"]),
                   "綜合分數": st.column_config.NumberColumn(format="%+.2f")},
    width="stretch", height=560,
)

show = tgt[(tgt["策略性配置"] > 0) | (tgt["目標配置"] > 0)]
fig = go.Figure()
fig.add_bar(y=show.index, x=show["策略性配置"], name="策略性配置", orientation="h",
            marker_color="#c9d3e0")
fig.add_bar(y=show.index, x=show["目標配置"], name="目標配置", orientation="h",
            marker_color="#1f4e8c")
fig.update_layout(barmode="group", height=480, xaxis_tickformat=".0%",
                  yaxis_autorange="reversed", margin=dict(t=10),
                  legend=dict(orientation="h", y=-0.12))
st.plotly_chart(fig, width="stretch")

cls = tgt.groupby("資產類別")[["策略性配置", "目標配置"]].sum()
st.dataframe(cls.style.format("{:.1%}"), width="stretch")
