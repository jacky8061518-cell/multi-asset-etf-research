import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import backtest as B
from src import context as C
from src import portfolio as PF
from src import universe as U

c = C.build()
p = C.portfolio(c)
w = p.weights
st.title("壓力測試")
if w.empty:
    st.warning("尚未建立組合。")
    st.stop()

saa = U.SAA[c.profile]
bench = pd.Series({U.SLEEVES[s][2]: v for s, v in saa.items() if v > 0}).groupby(level=0).sum()

# ── 歷史情境
st.subheader("歷史情境")
hp = B.stress_test(c.rets, w, U.STRESS_SCENARIOS)
hb = B.stress_test(c.rets, bench, U.STRESS_SCENARIOS)
hist = pd.DataFrame({"期間": [f"{a} – {b}" for a, b in U.STRESS_SCENARIOS.values()]},
                    index=list(U.STRESS_SCENARIOS))
hist["組合"] = hp["組合報酬"]
hist["策略性配置基準"] = hb["組合報酬"]
hist["差異"] = hist["組合"] - hist["策略性配置基準"]
hist["資料覆蓋率"] = hp["覆蓋率"]
st.dataframe(hist.style.format({k: "{:.1%}" for k in ["組合", "策略性配置基準", "差異", "資料覆蓋率"]},
                               na_rep="—"), width="stretch")

fig = go.Figure()
fig.add_bar(y=hist.index, x=hist["組合"], name="組合", orientation="h", marker_color="#1f4e8c")
fig.add_bar(y=hist.index, x=hist["策略性配置基準"], name="策略性配置基準", orientation="h",
            marker_color="#c9d3e0")
fig.update_layout(barmode="group", height=380, xaxis_tickformat=".0%", yaxis_autorange="reversed",
                  margin=dict(t=10), legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")
st.caption("以目前權重套用情境期間各子基金實際報酬（買進持有）。情境期間尚無資料之子基金不計入，"
           "組合報酬按有資料部位重新加權，覆蓋率低於 100% 時僅供參考。")

with st.expander("各子基金情境報酬"):
    det = hp.drop(columns=["組合報酬", "覆蓋率"]).astype(float).T
    det.insert(0, "權重", w)
    st.dataframe(det.style.format("{:.1%}", na_rep="—"), width="stretch")

# ── 假設情境
st.subheader("假設情境")
betas, fcov = PF.factor_model(c.rets, sorted(set(w.index) | set(bench.index)), c.start)
rows, contrib = {}, {}
for name, shocks in PF.HYPOTHETICAL.items():
    per_fund, x = PF.shock_impact(betas, w, shocks, fcov)
    b_fund, _ = PF.shock_impact(betas, bench, shocks, fcov)
    rows[name] = {**{PF.FACTORS[k]: v for k, v in x.items()},
                  "組合": per_fund.sum(), "策略性配置基準": b_fund.sum()}
    contrib[name] = per_fund
hyp = pd.DataFrame(rows).T
st.dataframe(hyp.style.format("{:+.1%}"), width="stretch")
st.caption("以分析期間週報酬估計各子基金對全球股市、美國公債、高收益債、黃金之敏感度；"
           "情境未指定之因子依因子間共變異數推估條件期望值。")

pick = st.selectbox("情境明細", list(PF.HYPOTHETICAL))
det = pd.DataFrame({"名稱": c.uni.loc[w.index, "名稱"], "權重": w,
                    "對組合影響": contrib[pick]}).sort_values("對組合影響")
det = det.join(betas.rename(columns=PF.FACTORS).add_prefix("敏感度："))
st.dataframe(det.style.format({"權重": "{:.1%}", "對組合影響": "{:+.2%}"} |
                              {f"敏感度：{v}": "{:.2f}" for v in PF.FACTORS.values()},
                              na_rep="—"), width="stretch")
