"""多重資產投資研究與配置系統

執行：.venv/bin/streamlit run app.py
"""
import streamlit as st

from src import universe as U

st.set_page_config(page_title="多重資產投資研究與配置系統", layout="wide")

# 跨頁保留設定：以 p_ 開頭的元件值在切換頁面時不被清除
for k in [k for k in st.session_state if str(k).startswith("p_")]:
    st.session_state[k] = st.session_state[k]

st.markdown(
    """
    <style>
    h1 { font-size: 1.6rem !important; font-weight: 600 !important; }
    h2, h3 { font-weight: 600 !important; }
    [data-testid="stMetricValue"] { font-size: 1.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.selectbox("風險屬性", list(U.RISK_PROFILES), index=2, key="p_profile")
    st.select_slider("分析期間（年）", options=[3, 5, 7, 10], value=3, key="p_years",
                     help="Schroder ISF 系列於資料源僅有 2022 年起之淨值，分析期間 3 年方納入評等。")
    if "refresh" not in st.session_state:
        st.session_state.refresh = 0
    if st.button("更新價格資料", width="stretch"):
        st.session_state.refresh += 1
        st.cache_data.clear()

pages = {
    "子基金研究": [
        st.Page("screens/universe.py", title="子基金池", default=True),
        st.Page("screens/rating.py", title="子基金評等"),
        st.Page("screens/report.py", title="子基金報告"),
    ],
    "資產配置": [
        st.Page("screens/views.py", title="配置觀點"),
        st.Page("screens/construction.py", title="組合建構"),
    ],
    "風險與檢討": [
        st.Page("screens/backtest.py", title="回測與波動控管"),
        st.Page("screens/stress.py", title="壓力測試"),
        st.Page("screens/attribution.py", title="績效歸因"),
    ],
    "說明": [
        st.Page("screens/manual.py", title="使用說明"),
    ],
}
st.navigation(pages).run()
