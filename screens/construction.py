import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import context as C
from src import optimizer as O
from src import portfolio as PF
from src import universe as U

c = C.build()
st.title("組合建構")
st.caption(f"風險屬性：{c.profile}　｜　估計期間：{c.start:%Y-%m-%d} – {c.end:%Y-%m-%d}")

table = C.rated(c)
tgt = C.target(c)
defaults = C.default_picks(table, tgt["目標配置"])

m1, m2, m3 = st.columns(3)
METHODS = {"目標權重": "依目標配置", "risk_parity": "風險平價", "min_var": "最小變異數",
           "max_sharpe": "最大 Sharpe"}
m1.selectbox("權重方法", list(METHODS), format_func=METHODS.get, key="p_method")
m2.radio("層級內分配", ["等權", "依總分"], horizontal=True, key="p_scheme")
m3.slider("資產類別容許偏離（最適化）", 0.0, 0.30, 0.10, 0.05, key="p_band")

st.subheader("子基金選擇")
active = tgt[tgt["目標配置"] > 0].index
for sleeve in active:
    pool = table[table["配置層級"] == sleeve].sort_values("總分", ascending=False)
    labels = {f: f"{f}　{pool.loc[f, '名稱']}　[{pool.loc[f, '評等']}｜{pool.loc[f, '名單']}]"
              for f in pool.index}
    key = f"p_pick_{sleeve}"
    if key not in st.session_state:
        st.session_state[key] = defaults[sleeve]
    st.session_state[key] = [f for f in st.session_state[key] if f in pool.index]
    st.multiselect(f"{sleeve}　{tgt.loc[sleeve, '目標配置']:.1%}", list(pool.index), key=key,
                   format_func=lambda f, lb=labels: lb.get(f, f))

p = C.portfolio(c)
if p.unfunded:
    st.warning("下列層級有目標比重但未選子基金，比重未配置：" + "、".join(p.unfunded))
if p.info.get("msg"):
    st.info(p.info["msg"])
w = p.weights
if w.empty:
    st.stop()
st.session_state["portfolio_weights"] = w

# ── 檢核
st.subheader("法規與內規檢核")
comp = PF.compliance(w, c.uni)
st.dataframe(comp.set_index("項目"), width="stretch")

# ── 配置明細
window = c.rets.loc[c.start:, w.index].dropna()
mu, cov = O.estimate(window)
vol = float(np.sqrt(w @ cov.values @ w))
acwi_vol = float(c.rets.loc[c.start:, "ACWI"].std() * np.sqrt(252))
ratio = vol / acwi_vol
target_ratio = U.RISK_PROFILES[c.profile]

k = st.columns(4)
k[0].metric("預估年化波動", f"{vol:.1%}")
k[1].metric(f"相對全球股市波動（目標 {target_ratio:.0%}）", f"{ratio:.0%}")
k[2].metric("子基金檔數", len(w))
k[3].metric("加權費用率", f"{(w * c.uni.loc[w.index, '費用率']).sum() / w[c.uni.loc[w.index, '費用率'].notna()].sum():.2f}%")

rc = pd.Series(O.risk_contrib(w.values, cov.values), index=w.index)
detail = pd.DataFrame({
    "名稱": c.uni.loc[w.index, "名稱"],
    "配置層級": c.uni.loc[w.index, "配置層級"],
    "管理方式": c.uni.loc[w.index, "管理方式"],
    "評等": table["評等"].reindex(w.index),
    "權重": w, "風險貢獻": rc,
    "費用率": c.uni.loc[w.index, "費用率"],
}).sort_values(["配置層級", "權重"], ascending=[True, False])
detail.index.name = "代碼"
st.dataframe(detail, column_config={**C.pct_cols(["權重", "風險貢獻"]),
                                    "費用率": st.column_config.NumberColumn(format="%.2f%%")},
             width="stretch")

c1, c2 = st.columns(2)
by_sleeve = detail.groupby("配置層級")[["權重", "風險貢獻"]].sum()
by_sleeve["目標配置"] = tgt["目標配置"].reindex(by_sleeve.index)
long = by_sleeve.reset_index().melt(id_vars="配置層級", value_vars=["目標配置", "權重", "風險貢獻"])
fig = px.bar(long, y="配置層級", x="value", color="variable", barmode="group", orientation="h",
             labels={"value": "", "配置層級": "", "variable": ""},
             color_discrete_sequence=["#c9d3e0", "#1f4e8c", "#b5473a"])
fig.update_layout(height=440, xaxis_tickformat=".0%", margin=dict(t=10),
                  legend=dict(orientation="h", y=-0.12))
c1.plotly_chart(fig, width="stretch")

corr = window.corr()
fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
fig.update_layout(height=440, margin=dict(t=10))
c2.plotly_chart(fig, width="stretch")

st.download_button(
    "匯出配置建議（CSV）",
    detail.assign(目標日期=f"{c.end:%Y-%m-%d}", 風險屬性=c.profile).to_csv().encode("utf-8-sig"),
    file_name=f"allocation_{c.profile}_{c.end:%Y%m%d}.csv", mime="text/csv",
)
st.caption("預估波動以分析期間日報酬、Ledoit-Wolf 收縮共變異數估計。" + C.SOURCE_NOTE)
