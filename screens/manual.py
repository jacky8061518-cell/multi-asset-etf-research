"""使用說明"""
from pathlib import Path

import streamlit as st

from src import universe as U

st.title("使用說明")

u = U.universe_df()
counts = {
    "n_total": len(u),
    "n_passive": int((u["管理方式"] == "被動").sum()),
    "n_active": int((u["管理方式"] == "主動").sum()),
    "n_us_mf": int(((u["類型"] == "共同基金") & ~u["施羅德"] & ~u.index.str.startswith("0P")).sum()),
    "n_schroders": int(u["施羅德"].sum()),
}
text = (Path(__file__).resolve().parent.parent / "docs" / "manual.md").read_text(encoding="utf-8")
for k, v in counts.items():
    text = text.replace("{" + k + "}", str(v))
st.markdown(text)
