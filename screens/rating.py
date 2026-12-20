import plotly.express as px
import streamlit as st

from src import analytics as A
from src import context as C
from src import research as R

c = C.build()
st.title("子基金評等")

s1, s2 = st.columns([1, 1])
s1.radio("同類群組", ["配置層級", "子類別"], horizontal=True, key="p_peer")
s2.slider("質化權重", 0.0, 1.0, 0.3, 0.05, key="p_qual_w")

with st.expander("量化因子權重"):
    cols = st.columns(len(A.SCORE_FACTORS))
    for i, (f, (d, _)) in enumerate(A.SCORE_FACTORS.items()):
        cols[i].number_input(f, 0.0, 1.0, d, 0.05, key=f"p_w_{f}")

with st.expander("質化評估與名單覆核"):
    st.caption("1–5 分。名單覆核留空時依評等：A、B 核准；C 觀察；D、E 不納入。")
    C.qual_store(c)
    C.persistent_editor(
        "qual_store", "qual_editor",
        column_config={
            **{f: st.column_config.NumberColumn(min_value=1, max_value=5, step=1)
               for f in A.QUAL_FACTORS},
            "名單覆核": st.column_config.SelectboxColumn(options=[""] + R.LISTS),
        },
        width="stretch", height=320,
    )

t = C.rated(c)
if t.empty:
    st.warning("可投資範圍內無足夠資料之子基金。")
    st.stop()

peer = C.setting("p_peer", "配置層級")
m = st.columns(4)
for i, lst in enumerate(R.LISTS):
    m[i].metric(lst, int((t["名單"] == lst).sum()))
m[3].metric("評等期間", f"{c.start:%Y/%m} – {c.end:%Y/%m}")

group = st.selectbox("檢視群組", ["全部"] + sorted(t[peer].unique()))
view = t if group == "全部" else t[t[peer] == group]
view = view.sort_values([peer, "總分"], ascending=[True, False])

cols = ["名稱", peer, "管理方式", "評等", "名單", "總分", "量化分數", "質化分數", "同類排名",
        "同類檔數", "年化報酬", "年化波動", "Sharpe", "最大回撤", "資訊比率", "下檔捕獲",
        "費用率", "規模(百萬美元)"]
st.dataframe(
    view[cols],
    column_config={
        "總分": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
        "量化分數": st.column_config.NumberColumn(format="%.0f"),
        "質化分數": st.column_config.NumberColumn(format="%.0f"),
        **C.pct_cols(["年化報酬", "年化波動", "最大回撤"]),
        "Sharpe": st.column_config.NumberColumn(format="%.2f"),
        "資訊比率": st.column_config.NumberColumn(format="%.2f"),
        "下檔捕獲": st.column_config.NumberColumn(format="%.2f"),
        "費用率": st.column_config.NumberColumn(format="%.2f%%"),
        "規模(百萬美元)": st.column_config.NumberColumn(format="%,.0f"),
    },
    width="stretch", height=520,
)

plot = view.reset_index()
fig = px.scatter(
    plot, x="年化波動", y="年化報酬", color="評等", symbol="管理方式",
    hover_name="名稱", hover_data={"代碼": True, peer: True, "總分": ":.0f"},
    category_orders={"評等": list("ABCDE")},
    color_discrete_sequence=["#1f4e8c", "#4f7cbf", "#9aa5b1", "#d39a5b", "#b5473a"],
)
fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color="white")))
fig.update_layout(height=460, xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                  margin=dict(t=20), legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, width="stretch")

st.subheader("主被動比較（中位數）")
med = t.groupby(["配置層級", "管理方式"])[["總分", "年化報酬", "Sharpe", "費用率"]].median()
med["檔數"] = t.groupby(["配置層級", "管理方式"]).size()
st.dataframe(med.style.format({"總分": "{:.0f}", "年化報酬": "{:.1%}", "Sharpe": "{:.2f}",
                               "費用率": "{:.2f}%", "檔數": "{:.0f}"}), width="stretch")

st.caption(
    "量化分數為同類群組內各因子百分位之加權；評等依總分百分位分為 A（前 20%）至 E。"
    "同類基準：股票 ACWI、債券 AGG、另類及多重資產 60/40。"
)
