"""示範用 ETF 基金池。

費用率為約略值，僅供示範；正式使用應改接 Morningstar / Bloomberg 等資料源。
"""
import pandas as pd

# (代碼, 中文名稱, 資產類別, 子類別, 費用率 %, 發行商)
_UNIVERSE = [
    # ── 股票 ─────────────────────────────────────────────
    ("VTI",  "Vanguard 美國整體股市",       "股票", "美國大型股",   0.03, "Vanguard"),
    ("VOO",  "Vanguard S&P 500",            "股票", "美國大型股",   0.03, "Vanguard"),
    ("QQQ",  "Invesco 那斯達克 100",        "股票", "美國成長股",   0.20, "Invesco"),
    ("IWM",  "iShares 羅素 2000",           "股票", "美國小型股",   0.19, "iShares"),
    ("VIG",  "Vanguard 股利成長",           "股票", "美國股利",     0.05, "Vanguard"),
    ("SCHD", "Schwab 美國股利",             "股票", "美國股利",     0.06, "Schwab"),
    ("USMV", "iShares 美國低波動",          "股票", "美國因子",     0.15, "iShares"),
    ("QUAL", "iShares 美國品質因子",        "股票", "美國因子",     0.15, "iShares"),
    ("MTUM", "iShares 美國動能因子",        "股票", "美國因子",     0.15, "iShares"),
    ("VLUE", "iShares 美國價值因子",        "股票", "美國因子",     0.15, "iShares"),
    ("VEA",  "Vanguard 已開發市場",         "股票", "已開發非美",   0.05, "Vanguard"),
    ("EFA",  "iShares MSCI EAFE",           "股票", "已開發非美",   0.35, "iShares"),
    ("VGK",  "Vanguard 歐洲",               "股票", "歐洲",         0.09, "Vanguard"),
    ("EWJ",  "iShares MSCI 日本",           "股票", "日本",         0.50, "iShares"),
    ("VWO",  "Vanguard 新興市場",           "股票", "新興市場",     0.08, "Vanguard"),
    ("IEMG", "iShares 核心新興市場",        "股票", "新興市場",     0.09, "iShares"),
    ("EEM",  "iShares MSCI 新興市場",       "股票", "新興市場",     0.70, "iShares"),
    ("EWT",  "iShares MSCI 台灣",           "股票", "亞洲單一國家", 0.59, "iShares"),
    ("MCHI", "iShares MSCI 中國",           "股票", "亞洲單一國家", 0.59, "iShares"),
    ("INDA", "iShares MSCI 印度",           "股票", "亞洲單一國家", 0.64, "iShares"),
    # ── 債券 ─────────────────────────────────────────────
    ("AGG",  "iShares 美國綜合債",          "債券", "綜合債",       0.03, "iShares"),
    ("BND",  "Vanguard 美國總體債",         "債券", "綜合債",       0.03, "Vanguard"),
    ("BNDX", "Vanguard 國際債（避險）",     "債券", "國際債",       0.07, "Vanguard"),
    ("SHY",  "iShares 1-3 年美國公債",      "債券", "公債",         0.15, "iShares"),
    ("IEF",  "iShares 7-10 年美國公債",     "債券", "公債",         0.15, "iShares"),
    ("TLT",  "iShares 20 年期以上美國公債", "債券", "公債",         0.15, "iShares"),
    ("TIP",  "iShares 抗通膨債",            "債券", "抗通膨債",     0.18, "iShares"),
    ("LQD",  "iShares 投資級公司債",        "債券", "投資級公司債", 0.14, "iShares"),
    ("VCIT", "Vanguard 中期公司債",         "債券", "投資級公司債", 0.04, "Vanguard"),
    ("HYG",  "iShares 高收益公司債",        "債券", "高收益債",     0.49, "iShares"),
    ("JNK",  "SPDR 高收益債",               "債券", "高收益債",     0.40, "SPDR"),
    ("EMB",  "iShares 新興市場美元債",      "債券", "新興市場債",   0.39, "iShares"),
    # ── 另類 ─────────────────────────────────────────────
    ("GLD",  "SPDR 黃金",                   "另類", "黃金",         0.40, "SPDR"),
    ("IAU",  "iShares 黃金",                "另類", "黃金",         0.25, "iShares"),
    ("VNQ",  "Vanguard 美國不動產 REITs",   "另類", "不動產",       0.13, "Vanguard"),
    ("DBC",  "Invesco 商品指數",            "另類", "商品",         0.85, "Invesco"),
    ("PDBC", "Invesco 優化商品",            "另類", "商品",         0.59, "Invesco"),
]

ASSET_CLASSES = ["股票", "債券", "另類"]

# 同類比較基準：股票 → 全球股市；債券 → 美國綜合債；另類 → 60/40 股債組合
BENCHMARK_LABEL = {"股票": "ACWI 全球股市", "債券": "AGG 美國綜合債", "另類": "60/40 股債"}

# 資料下載時額外需要的代碼（基準與無風險利率代理）
EXTRA_TICKERS = ["ACWI", "BIL"]
RISK_FREE = "BIL"

# 風格分析（Returns-based Style Analysis）使用的風格指數代理
STYLE_BASIS = {
    "VOO": "美國大型股",
    "IWM": "美國小型股",
    "VEA": "已開發非美股",
    "VWO": "新興市場股",
    "IEF": "美國中期公債",
    "LQD": "投資級公司債",
    "HYG": "高收益債",
    "GLD": "黃金",
    "BIL": "現金",
}

# 歷史壓力情境（起、迄）
STRESS_SCENARIOS = {
    "2008 金融海嘯":     ("2008-09-01", "2009-03-09"),
    "2011 歐債危機":     ("2011-07-22", "2011-10-03"),
    "2018 Q4 升息恐慌":  ("2018-10-01", "2018-12-24"),
    "2020 新冠崩跌":     ("2020-02-19", "2020-03-23"),
    "2022 升息股債雙殺": ("2022-01-03", "2022-10-12"),
    "2025 關稅衝擊":     ("2025-04-02", "2025-04-08"),
}


def universe_df() -> pd.DataFrame:
    df = pd.DataFrame(
        _UNIVERSE, columns=["代碼", "名稱", "資產類別", "子類別", "費用率", "發行商"]
    )
    return df.set_index("代碼")


def all_tickers() -> list[str]:
    return list(universe_df().index) + EXTRA_TICKERS
