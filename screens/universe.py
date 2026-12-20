import streamlit as st

from src import context as C
from src import universe as U

c = C.build()
st.title("子基金池")

f1, f2, f3 = st.columns(3)
f1.multiselect("資產類別", U.ASSET_CLASSES, default=U.ASSET_CLASSES, key="p_f_class")
f2.multiselect("管理方式", ["被動", "主動"], default=["被動", "主動"], key="p_f_style")
f3.multiselect("類型", ["ETF", "共同基金"], default=["ETF", "共同基金"], key="p_f_type")
f1, f2, f3, f4 = st.columns(4)
f1.slider("費用率上限（%）", 0.0, 2.0, 1.5, 0.05, key="p_f_fee")
f2.number_input("規模下限（百萬美元）", 0, 50_000, 0, 100, key="p_f_aum")
f3.slider("資料年數下限", 0, 15, c.years, key="p_f_hist")
issuer_only = f4.selectbox("發行商", ["全部", "Schroders"], index=0)

el = C.eligible(c)
u = c.uni.assign(資料年數=c.history, 可投資=c.uni.index.isin(el.index))
if issuer_only == "Schroders":
    u = u[u["施羅德"]]

m = st.columns(5)
m[0].metric("可投資範圍", len(el))
m[1].metric("被動", int((el["管理方式"] == "被動").sum()))
m[2].metric("主動", int((el["管理方式"] == "主動").sum()))
m[3].metric("Schroders", int(el["施羅德"].sum()))
m[4].metric("商品/期貨型", int((el["法規分類"] == "商品/期貨型").sum()))

cols = ["名稱", "資產類別", "配置層級", "子類別", "管理方式", "類型", "發行商", "費用率",
        "規模(百萬美元)", "資料年數", "幣別", "法規分類", "晨星類別", "英文名稱", "可投資"]
st.dataframe(
    u[cols].sort_values(["可投資", "資產類別", "配置層級"], ascending=[False, True, True]),
    column_config={
        "費用率": st.column_config.NumberColumn(format="%.2f%%"),
        "規模(百萬美元)": st.column_config.NumberColumn(format="%,.0f"),
        "資料年數": st.column_config.NumberColumn(format="%.1f"),
        "可投資": st.column_config.CheckboxColumn(),
    },
    width="stretch", height=560,
)
st.caption(
    "費用率、規模、晨星類別取自 Yahoo Finance，部分境外基金未提供。"
    "資料年數為資料源可取得之淨值期間。商品/期貨型 ETF 合計比重受 10% 上限規範。"
)
with st.expander(f"資料品質紀錄（{len(c.dq)} 筆）"):
    st.caption("異常價格：單日報酬絕對值逾 40% 者剔除。"
               "未還原配息：共同基金除息日資料源未調整淨值時，以參考指標當日及前一日報酬迴歸，"
               "殘差低於 -8 個穩健標準差、逾 -5%、當日淨值下跌逾 3% 且前後三日未回補者，當日報酬以模型推估值取代。")
    if not c.dq.empty:
        dq = c.dq.assign(名稱=c.dq["代碼"].map(c.uni["名稱"]))
        st.dataframe(dq[["代碼", "名稱", "日期", "處理", "原始報酬", "修正後報酬", "參考代碼"]]
                     .sort_values("日期", ascending=False),
                     column_config=C.pct_cols(["原始報酬", "修正後報酬"]),
                     hide_index=True, width="stretch")
st.caption(C.SOURCE_NOTE)
