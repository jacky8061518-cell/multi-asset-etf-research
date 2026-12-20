"""基金池定義：被動 ETF、主動 ETF、主動共同基金（含施羅德系列）。

費用率、規模、發行商、幣別等由 src/meta.py 從 Yahoo Finance 自動抓取。
"""
import pandas as pd

P, A = "被動", "主動"
ETF, MF = "ETF", "共同基金"

# (代碼, 中文名稱, 資產類別, 子類別, 管理方式, 類型)
_UNIVERSE = [
    # ════════════════════════ 施羅德 Schroders ════════════════════════
    # Hartford Schroders：美國註冊，由施羅德北美擔任副顧問
    ("SCIEX", "施羅德 國際股票（Hartford Schroders）",        "股票", "已開發非美",   A, MF),
    ("SIDNX", "施羅德 國際多元價值（Hartford Schroders）",    "股票", "已開發非美",   A, MF),
    ("SEMNX", "施羅德 新興市場股票（Hartford Schroders）",    "股票", "新興市場",     A, MF),
    ("SCUIX", "施羅德 美國小型股機會（Hartford Schroders）",  "股票", "美國小型股",   A, MF),
    ("SMDIX", "施羅德 美國中型股機會（Hartford Schroders）",  "股票", "美國中型股",   A, MF),
    ("STWTX", "施羅德 稅務優化債券（Hartford Schroders）",    "債券", "市政債",       A, MF),
    ("HTAB",  "施羅德 稅務優化債券 ETF（Hartford Schroders）", "債券", "市政債",      A, ETF),
    ("HFZTX", "施羅德 新興市場多元債券（Hartford Schroders）", "債券", "新興市場債",   A, MF),
    ("SCBIX", "施羅德 核心債券（Hartford Schroders）",        "債券", "綜合債",       A, MF),
    # Schroder ISF 環球系列（盧森堡註冊，USD 累積級別；Yahoo 自 2022 起有淨值）
    ("0P0001I2RF", "施羅德環球系列 美國大型股",   "股票", "美國大型股",   A, MF),
    ("0P0000CUX3", "施羅德環球系列 台灣股票",     "股票", "亞洲單一國家", A, MF),
    ("0P00000JN5", "施羅德環球系列 大中華",       "股票", "大中華",       A, MF),
    ("0P0001I7J9", "施羅德環球系列 中國 A 股",    "股票", "大中華",       A, MF),
    ("0P00006TVD", "施羅德環球系列 印度股票",     "股票", "亞洲單一國家", A, MF),
    ("0P00015GS6", "施羅德環球系列 新興亞洲",     "股票", "新興亞洲",     A, MF),
    ("0P000063G7", "施羅德環球系列 環球能源",     "股票", "產業：能源",   A, MF),
    ("0P0001843D", "施羅德環球系列 環球黃金",     "股票", "產業：黃金礦業", A, MF),
    ("0P00001E4H", "施羅德環球系列 環球城市",     "另類", "不動產",       A, MF),
    ("0P00000WAL", "施羅德環球系列 環球債券",     "債券", "國際債",       A, MF),
    # 台灣註冊（新台幣計價，換算為美元）
    ("0P00009XVV.TW", "施羅德台灣中小基金 A",     "股票", "亞洲單一國家", A, MF),
    # 歐洲掛牌主動 ETF（2025 年後上市，歷史較短）
    ("SAGE.L", "施羅德 全球股票主動 UCITS ETF",   "股票", "全球股票",     A, ETF),
    ("SEUS.L", "施羅德 美國股票主動 UCITS ETF",   "股票", "美國大型股",   A, ETF),
    ("SEUP.L", "施羅德 歐洲股票主動 UCITS ETF",   "股票", "歐洲",         A, ETF),

    # ════════════════════════ 股票：被動 ETF ════════════════════════
    ("VT",   "Vanguard 全球股市",           "股票", "全球股票",     P, ETF),
    ("VTI",  "Vanguard 美國整體股市",       "股票", "美國大型股",   P, ETF),
    ("VOO",  "Vanguard S&P 500",            "股票", "美國大型股",   P, ETF),
    ("IVV",  "iShares S&P 500",             "股票", "美國大型股",   P, ETF),
    ("SPY",  "SPDR S&P 500",                "股票", "美國大型股",   P, ETF),
    ("RSP",  "Invesco S&P 500 等權重",      "股票", "美國大型股",   P, ETF),
    ("QQQ",  "Invesco 那斯達克 100",        "股票", "美國成長股",   P, ETF),
    ("VUG",  "Vanguard 美國成長",           "股票", "美國成長股",   P, ETF),
    ("VTV",  "Vanguard 美國價值",           "股票", "美國價值股",   P, ETF),
    ("VO",   "Vanguard 美國中型股",         "股票", "美國中型股",   P, ETF),
    ("IJH",  "iShares 美國中型股",          "股票", "美國中型股",   P, ETF),
    ("IWM",  "iShares 羅素 2000",           "股票", "美國小型股",   P, ETF),
    ("VB",   "Vanguard 美國小型股",         "股票", "美國小型股",   P, ETF),
    ("VIG",  "Vanguard 股利成長",           "股票", "美國股利",     P, ETF),
    ("SCHD", "Schwab 美國股利",             "股票", "美國股利",     P, ETF),
    ("DGRO", "iShares 股利成長",            "股票", "美國股利",     P, ETF),
    ("USMV", "iShares 美國低波動",          "股票", "美國因子",     P, ETF),
    ("QUAL", "iShares 美國品質因子",        "股票", "美國因子",     P, ETF),
    ("MTUM", "iShares 美國動能因子",        "股票", "美國因子",     P, ETF),
    ("VLUE", "iShares 美國價值因子",        "股票", "美國因子",     P, ETF),
    ("XLK",  "SPDR 科技類股",               "股票", "產業：科技",   P, ETF),
    ("SMH",  "VanEck 半導體",               "股票", "產業：科技",   P, ETF),
    ("XLF",  "SPDR 金融類股",               "股票", "產業：金融",   P, ETF),
    ("XLV",  "SPDR 醫療保健類股",           "股票", "產業：醫療",   P, ETF),
    ("XLE",  "SPDR 能源類股",               "股票", "產業：能源",   P, ETF),
    ("XLI",  "SPDR 工業類股",               "股票", "產業：工業",   P, ETF),
    ("XLY",  "SPDR 非必需消費類股",         "股票", "產業：消費",   P, ETF),
    ("XLP",  "SPDR 必需消費類股",           "股票", "產業：消費",   P, ETF),
    ("XLU",  "SPDR 公用事業類股",           "股票", "產業：公用事業", P, ETF),
    ("GDX",  "VanEck 黃金礦業",             "股票", "產業：黃金礦業", P, ETF),
    ("VEA",  "Vanguard 已開發市場",         "股票", "已開發非美",   P, ETF),
    ("EFA",  "iShares MSCI EAFE",           "股票", "已開發非美",   P, ETF),
    ("IEFA", "iShares 核心 MSCI EAFE",      "股票", "已開發非美",   P, ETF),
    ("SCZ",  "iShares EAFE 小型股",         "股票", "已開發非美",   P, ETF),
    ("VGK",  "Vanguard 歐洲",               "股票", "歐洲",         P, ETF),
    ("EZU",  "iShares 歐元區",              "股票", "歐洲",         P, ETF),
    ("EWU",  "iShares MSCI 英國",           "股票", "歐洲",         P, ETF),
    ("EWG",  "iShares MSCI 德國",           "股票", "歐洲",         P, ETF),
    ("EWJ",  "iShares MSCI 日本",           "股票", "日本",         P, ETF),
    ("DXJ",  "WisdomTree 日本避險",         "股票", "日本",         P, ETF),
    ("VPL",  "Vanguard 太平洋",             "股票", "亞太已開發",   P, ETF),
    ("EWA",  "iShares MSCI 澳洲",           "股票", "亞太已開發",   P, ETF),
    ("VWO",  "Vanguard 新興市場",           "股票", "新興市場",     P, ETF),
    ("IEMG", "iShares 核心新興市場",        "股票", "新興市場",     P, ETF),
    ("EEM",  "iShares MSCI 新興市場",       "股票", "新興市場",     P, ETF),
    ("AAXJ", "iShares 亞洲（日本除外）",    "股票", "新興亞洲",     P, ETF),
    ("EWT",  "iShares MSCI 台灣",           "股票", "亞洲單一國家", P, ETF),
    ("EWY",  "iShares MSCI 南韓",           "股票", "亞洲單一國家", P, ETF),
    ("INDA", "iShares MSCI 印度",           "股票", "亞洲單一國家", P, ETF),
    ("MCHI", "iShares MSCI 中國",           "股票", "大中華",       P, ETF),
    ("FXI",  "iShares 中國大型股",          "股票", "大中華",       P, ETF),
    ("KWEB", "KraneShares 中國網路",        "股票", "大中華",       P, ETF),
    ("EWZ",  "iShares MSCI 巴西",           "股票", "拉丁美洲",     P, ETF),

    # ════════════════════════ 股票：主動 ETF ════════════════════════
    ("JEPI", "摩根 股票溢價收益（掩護性買權）", "股票", "選擇權收益", A, ETF),
    ("JEPQ", "摩根 那斯達克溢價收益",       "股票", "選擇權收益",   A, ETF),
    ("DFAC", "Dimensional 美國核心股票 2",  "股票", "美國大型股",   A, ETF),
    ("DYNF", "貝萊德 美國因子輪動",         "股票", "美國因子",     A, ETF),
    ("CGDV", "資本集團 股利價值",           "股票", "美國價值股",   A, ETF),
    ("CGGR", "資本集團 成長",               "股票", "美國成長股",   A, ETF),
    ("FBCG", "富達 藍籌成長",               "股票", "美國成長股",   A, ETF),
    ("ARKK", "ARK 創新",                    "股票", "美國成長股",   A, ETF),
    ("AVUV", "Avantis 美國小型價值",        "股票", "美國小型股",   A, ETF),
    ("CGGO", "資本集團 全球成長",           "股票", "全球股票",     A, ETF),
    ("DFIV", "Dimensional 國際價值",        "股票", "已開發非美",   A, ETF),
    ("AVDV", "Avantis 國際小型價值",        "股票", "已開發非美",   A, ETF),
    ("CGXU", "資本集團 國際焦點",           "股票", "已開發非美",   A, ETF),
    ("DFEM", "Dimensional 新興市場核心",    "股票", "新興市場",     A, ETF),
    ("AVEM", "Avantis 新興市場",            "股票", "新興市場",     A, ETF),

    # ════════════════════════ 債券：被動 ETF ════════════════════════
    ("AGG",  "iShares 美國綜合債",          "債券", "綜合債",       P, ETF),
    ("BND",  "Vanguard 美國總體債",         "債券", "綜合債",       P, ETF),
    ("BNDX", "Vanguard 國際債（避險）",     "債券", "國際債",       P, ETF),
    ("IAGG", "iShares 國際綜合債（避險）",  "債券", "國際債",       P, ETF),
    ("BWX",  "SPDR 國際公債（未避險）",     "債券", "國際債",       P, ETF),
    ("SHV",  "iShares 短期公債",            "債券", "短期/貨幣",    P, ETF),
    ("SHY",  "iShares 1-3 年美國公債",      "債券", "短期/貨幣",    P, ETF),
    ("VGSH", "Vanguard 短期公債",           "債券", "短期/貨幣",    P, ETF),
    ("IEF",  "iShares 7-10 年美國公債",     "債券", "公債",         P, ETF),
    ("VGIT", "Vanguard 中期公債",           "債券", "公債",         P, ETF),
    ("GOVT", "iShares 美國公債",            "債券", "公債",         P, ETF),
    ("TLT",  "iShares 20 年期以上美國公債", "債券", "長天期公債",   P, ETF),
    ("VGLT", "Vanguard 長期公債",           "債券", "長天期公債",   P, ETF),
    ("TIP",  "iShares 抗通膨債",            "債券", "抗通膨債",     P, ETF),
    ("SCHP", "Schwab 抗通膨債",             "債券", "抗通膨債",     P, ETF),
    ("VTIP", "Vanguard 短期抗通膨債",       "債券", "抗通膨債",     P, ETF),
    ("MBB",  "iShares 房貸抵押債",          "債券", "房貸抵押債",   P, ETF),
    ("VMBS", "Vanguard 房貸抵押債",         "債券", "房貸抵押債",   P, ETF),
    ("LQD",  "iShares 投資級公司債",        "債券", "投資級公司債", P, ETF),
    ("VCIT", "Vanguard 中期公司債",         "債券", "投資級公司債", P, ETF),
    ("VCSH", "Vanguard 短期公司債",         "債券", "投資級公司債", P, ETF),
    ("IGIB", "iShares 5-10 年投資級債",     "債券", "投資級公司債", P, ETF),
    ("HYG",  "iShares 高收益公司債",        "債券", "高收益債",     P, ETF),
    ("JNK",  "SPDR 高收益債",               "債券", "高收益債",     P, ETF),
    ("USHY", "iShares 廣泛高收益債",        "債券", "高收益債",     P, ETF),
    ("SHYG", "iShares 短期高收益債",        "債券", "高收益債",     P, ETF),
    ("BKLN", "Invesco 優先順位貸款",        "債券", "浮動利率/貸款", P, ETF),
    ("FLOT", "iShares 浮動利率債",          "債券", "浮動利率/貸款", P, ETF),
    ("EMB",  "iShares 新興市場美元債",      "債券", "新興市場債",   P, ETF),
    ("VWOB", "Vanguard 新興市場政府債",     "債券", "新興市場債",   P, ETF),
    ("EMLC", "VanEck 新興市場當地貨幣債",   "債券", "新興市場債",   P, ETF),
    ("MUB",  "iShares 美國市政債",          "債券", "市政債",       P, ETF),
    ("PFF",  "iShares 優先股",              "債券", "優先股",       P, ETF),

    # ════════════════════════ 債券：主動 ETF ════════════════════════
    ("JPST", "摩根 超短期收益",             "債券", "短期/貨幣",    A, ETF),
    ("MINT", "PIMCO 增強型短期",            "債券", "短期/貨幣",    A, ETF),
    ("VUSB", "Vanguard 超短期債券",         "債券", "短期/貨幣",    A, ETF),
    ("BOND", "PIMCO 主動債券",              "債券", "綜合債",       A, ETF),
    ("TOTL", "DoubleLine 總報酬",           "債券", "綜合債",       A, ETF),
    ("FBND", "富達 總體債券",               "債券", "綜合債",       A, ETF),
    ("JCPB", "摩根 核心增值債券",           "債券", "綜合債",       A, ETF),
    ("DFCF", "Dimensional 核心固定收益",    "債券", "綜合債",       A, ETF),
    ("AVIG", "Avantis 核心固定收益",        "債券", "綜合債",       A, ETF),
    ("CGCP", "資本集團 核心增值收益",       "債券", "綜合債",       A, ETF),
    ("BINC", "貝萊德 彈性收益",             "債券", "多重策略債",   A, ETF),
    ("JPIE", "摩根 收益",                   "債券", "多重策略債",   A, ETF),
    ("SRLN", "SSGA 優先順位貸款",           "債券", "浮動利率/貸款", A, ETF),
    ("FTSL", "First Trust 優先順位貸款",    "債券", "浮動利率/貸款", A, ETF),

    # ════════════════════════ 另類 ════════════════════════
    ("GLD",  "SPDR 黃金",                   "另類", "黃金",         P, ETF),
    ("IAU",  "iShares 黃金",                "另類", "黃金",         P, ETF),
    ("SLV",  "iShares 白銀",                "另類", "貴金屬",       P, ETF),
    ("VNQ",  "Vanguard 美國不動產 REITs",   "另類", "不動產",       P, ETF),
    ("VNQI", "Vanguard 國際不動產",         "另類", "不動產",       P, ETF),
    ("IGF",  "iShares 全球基礎建設",        "另類", "基礎建設",     P, ETF),
    ("DBC",  "Invesco 商品指數",            "另類", "商品",         P, ETF),
    ("GSG",  "iShares 標普 GSCI 商品",      "另類", "商品",         P, ETF),
    ("PDBC", "Invesco 優化商品",            "另類", "商品",         A, ETF),
    ("DBMF", "iMGP 管理期貨",               "另類", "管理期貨",     A, ETF),
    ("KMLM", "KFA 管理期貨",                "另類", "管理期貨",     P, ETF),
    ("BTAL", "AGF 市場中性反貝塔",          "另類", "市場中性",     P, ETF),

    # ════════════════════════ 多重資產 ════════════════════════
    ("AOK",  "iShares 保守型配置（30/70）", "多重資產", "保守配置", P, ETF),
    ("AOM",  "iShares 穩健型配置（40/60）", "多重資產", "穩健配置", P, ETF),
    ("AOR",  "iShares 成長型配置（60/40）", "多重資產", "成長配置", P, ETF),
    ("AOA",  "iShares 積極型配置（80/20）", "多重資產", "積極配置", P, ETF),
    ("NTSX", "WisdomTree 90/60 效率核心",   "多重資產", "成長配置", P, ETF),
    ("GAL",  "SPDR 全球配置",               "多重資產", "穩健配置", A, ETF),
    ("RPAR", "RPAR 風險平價",               "多重資產", "風險平價", A, ETF),
    # ════════════════════════ 美國主動共同基金 ════════════════════════
    # 美國股票
    ("AGTHX", "美國資本集團 美國成長基金（Growth Fund of America）", "股票", "美國成長股", A, MF),
    ("ANCFX", "美國資本集團 基本投資人",           "股票", "美國大型股",   A, MF),
    ("AIVSX", "美國資本集團 美國投資公司（ICA）",   "股票", "美國大型股",   A, MF),
    ("AWSHX", "美國資本集團 華盛頓互惠",           "股票", "美國價值股",   A, MF),
    ("FCNTX", "富達 Contrafund",                   "股票", "美國成長股",   A, MF),
    ("FBGRX", "富達 藍籌成長基金",                 "股票", "美國成長股",   A, MF),
    ("FMAGX", "富達 麥哲倫",                       "股票", "美國大型股",   A, MF),
    ("FLPSX", "富達 低價股",                       "股票", "美國中型股",   A, MF),
    ("PRGFX", "普徠仕 成長股票",                   "股票", "美國成長股",   A, MF),
    ("TRBCX", "普徠仕 藍籌成長",                   "股票", "美國成長股",   A, MF),
    ("PRNHX", "普徠仕 新視野（小型成長）",         "股票", "美國小型股",   A, MF),
    ("DODGX", "Dodge & Cox 股票",                  "股票", "美國價值股",   A, MF),
    ("VWNFX", "Vanguard Windsor II",               "股票", "美國價值股",   A, MF),
    ("VPMCX", "Vanguard PRIMECAP",                 "股票", "美國大型股",   A, MF),
    ("VEIPX", "Vanguard 股票收益",                 "股票", "美國股利",     A, MF),
    ("VDIGX", "Vanguard 股利成長基金",             "股票", "美國股利",     A, MF),
    ("PRBLX", "Parnassus 核心股票（ESG）",         "股票", "美國大型股",   A, MF),
    ("JLGMX", "摩根 美國大型成長",                 "股票", "美國成長股",   A, MF),
    ("MEIIX", "MFS 價值",                          "股票", "美國價值股",   A, MF),
    ("OAKMX", "Oakmark 美國價值",                  "股票", "美國價值股",   A, MF),
    ("FKGRX", "富蘭克林 成長",                     "股票", "美國成長股",   A, MF),
    # 全球與國際股票
    ("ANWPX", "美國資本集團 新視野（全球）",       "股票", "全球股票",     A, MF),
    ("SMCWX", "美國資本集團 全球小型股",           "股票", "全球股票",     A, MF),
    ("CWGIX", "美國資本集團 全球成長收益",         "股票", "全球股票",     A, MF),
    ("AEPGX", "美國資本集團 歐洲太平洋成長",       "股票", "已開發非美",   A, MF),
    ("DODFX", "Dodge & Cox 國際股票",              "股票", "已開發非美",   A, MF),
    ("OAKIX", "Oakmark 國際",                      "股票", "已開發非美",   A, MF),
    ("NEWFX", "美國資本集團 新世界（新興市場）",   "股票", "新興市場",     A, MF),
    ("ODMAX", "景順 開發中市場",                   "股票", "新興市場",     A, MF),
    ("PRASX", "普徠仕 新亞洲",                     "股票", "新興亞洲",     A, MF),
    ("MAPTX", "Matthews 太平洋老虎",               "股票", "新興亞洲",     A, MF),
    # 債券
    ("PTTRX", "PIMCO 總報酬債券",                  "債券", "綜合債",       A, MF),
    ("DODIX", "Dodge & Cox 收益",                  "債券", "綜合債",       A, MF),
    ("MWTRX", "MetWest 總報酬債券",                "債券", "綜合債",       A, MF),
    ("DBLTX", "DoubleLine 總報酬債券",             "債券", "綜合債",       A, MF),
    ("ABNDX", "美國資本集團 美國債券基金",         "債券", "綜合債",       A, MF),
    ("PIMIX", "PIMCO 多元收益",                    "債券", "多重策略債",   A, MF),
    ("PTSHX", "PIMCO 短期債券",                    "債券", "短期/貨幣",    A, MF),
    ("VFSUX", "Vanguard 短期投資級債",             "債券", "投資級公司債", A, MF),
    ("VFIDX", "Vanguard 中期投資級債",             "債券", "投資級公司債", A, MF),
    ("VWITX", "Vanguard 中期免稅市政債",           "債券", "市政債",       A, MF),
    ("PFORX", "PIMCO 國際債券（美元避險）",        "債券", "國際債",       A, MF),
    ("TGBAX", "富蘭克林坦伯頓 全球債券",           "債券", "國際債",       A, MF),
    ("VWEHX", "Vanguard 高收益公司債",             "債券", "高收益債",     A, MF),
    ("AHITX", "美國資本集團 美國高收益",           "債券", "高收益債",     A, MF),
    ("PHIYX", "PIMCO 高收益債券",                  "債券", "高收益債",     A, MF),
    ("FAGIX", "富達 資本與收益",                   "債券", "高收益債",     A, MF),
    ("FFRHX", "富達 浮動利率高收益",               "債券", "浮動利率/貸款", A, MF),
    ("PEBIX", "PIMCO 新興市場債券",                "債券", "新興市場債",   A, MF),
    ("TGEIX", "TCW 新興市場收益",                  "債券", "新興市場債",   A, MF),
    # 另類
    ("CSRSX", "Cohen & Steers 不動產",             "另類", "不動產",       A, MF),
    ("FRESX", "富達 不動產投資",                   "另類", "不動產",       A, MF),
    ("PCRIX", "PIMCO 商品實質報酬",                "另類", "商品",         A, MF),
    ("AQMIX", "AQR 管理期貨",                      "另類", "管理期貨",     A, MF),
    ("MERFX", "Merger Fund 併購套利",              "另類", "市場中性",     A, MF),
    # 多重資產（平衡型、收益型）
    ("ABALX", "美國資本集團 美國平衡",             "多重資產", "成長配置", A, MF),
    ("VWELX", "Vanguard Wellington 平衡",          "多重資產", "成長配置", A, MF),
    ("DODBX", "Dodge & Cox 平衡",                  "多重資產", "成長配置", A, MF),
    ("FBALX", "富達 平衡",                         "多重資產", "成長配置", A, MF),
    ("PRWCX", "普徠仕 資本增值",                   "多重資產", "成長配置", A, MF),
    ("VWINX", "Vanguard Wellesley 收益",           "多重資產", "保守配置", A, MF),
    ("AMECX", "美國資本集團 美國收益基金",         "多重資產", "穩健配置", A, MF),
    ("CAIBX", "美國資本集團 資本收益建構",         "多重資產", "穩健配置", A, MF),
    ("BIICX", "貝萊德 多元資產收益",               "多重資產", "穩健配置", A, MF),
    ("MALOX", "貝萊德 全球配置",                   "多重資產", "穩健配置", A, MF),
    ("FKINX", "富蘭克林 收益",                     "多重資產", "穩健配置", A, MF),
    ("JNBSX", "摩根 收益建構",                     "多重資產", "穩健配置", A, MF),
    ("PRPFX", "Permanent Portfolio 永久組合",      "多重資產", "穩健配置", A, MF),
    ("AQRIX", "AQR 多元資產（風險平價）",          "多重資產", "風險平價", A, MF),
]

ASSET_CLASSES = ["股票", "債券", "另類", "多重資產"]

# Yahoo 對機構級別（I / IZ）只給不含管理費的費用，與零售級別不可比，改為不顯示
FEE_OVERRIDE = {"0P000063G7": None, "0P00000WAL": None, "0P0001I7J9": None}

# ───────────────────────── 配置層級（Sleeve）─────────────────────────
# 資產配置在這一層決定比重，再由子基金填入。參考代碼為該層級的市場代表（被動 ETF）。
SLEEVES = {
    "美國股票":     ("股票", ["美國大型股", "美國成長股", "美國價值股", "美國中型股", "美國小型股",
                              "美國股利", "美國因子", "選擇權收益"], "VOO"),
    "已開發非美股票": ("股票", ["已開發非美", "歐洲", "日本", "亞太已開發"], "VEA"),
    "新興市場股票": ("股票", ["新興市場", "新興亞洲", "大中華", "亞洲單一國家", "拉丁美洲"], "VWO"),
    "全球股票":     ("股票", ["全球股票"], "VT"),
    "產業與主題":   ("股票", None, "VT"),            # 子類別以「產業：」開頭者
    "短期與貨幣":   ("債券", ["短期/貨幣"], "SHV"),
    "公債":         ("債券", ["公債", "長天期公債"], "IEF"),
    "投資級債":     ("債券", ["綜合債", "投資級公司債", "房貸抵押債", "國際債", "抗通膨債", "市政債"], "AGG"),
    "高收益與信用": ("債券", ["高收益債", "浮動利率/貸款", "優先股", "多重策略債"], "HYG"),
    "新興市場債":   ("債券", ["新興市場債"], "EMB"),
    "黃金與貴金屬": ("另類", ["黃金", "貴金屬"], "GLD"),
    "不動產與基建": ("另類", ["不動產", "基礎建設"], "VNQ"),
    "商品":         ("另類", ["商品"], "DBC"),
    "絕對報酬":     ("另類", ["管理期貨", "市場中性"], "DBMF"),
    "多重資產":     ("多重資產", None, "AOR"),
}


def sleeve_of(asset_class: str, sub: str) -> str:
    if sub.startswith("產業："):
        return "產業與主題"
    if asset_class == "多重資產":
        return "多重資產"
    for name, (_, subs, _) in SLEEVES.items():
        if subs and sub in subs:
            return name
    raise KeyError(sub)


# ───────────────────────── 風險屬性與策略性配置（SAA）─────────────────────────
# 目標波動以 MSCI ACWI 長期波動的倍數表示（30%–90%），各屬性一組策略性配置（%）。
RISK_PROFILES = {
    "保守": 0.30, "穩健": 0.45, "平衡": 0.60, "成長": 0.75, "積極": 0.90,
}
SAA = pd.DataFrame({
    #               保守  穩健  平衡  成長  積極
    "美國股票":      [10,  15,  21,  28,  34],
    "已開發非美股票": [3,   5,   8,  10,  13],
    "新興市場股票":  [2,   3,   5,   7,  10],
    "全球股票":      [5,   7,  10,  12,  15],
    "產業與主題":    [0,   0,   0,   0,   0],
    "短期與貨幣":    [15,  8,   5,   3,   2],
    "公債":          [25,  20,  14,  8,   3],
    "投資級債":      [25,  22,  15,  10,  5],
    "高收益與信用":  [5,   8,   8,   7,   5],
    "新興市場債":    [3,   5,   5,   5,   3],
    "黃金與貴金屬":  [4,   4,   4,   4,   4],
    "不動產與基建":  [3,   3,   3,   4,   4],
    "商品":          [0,   0,   2,   2,   2],
    "絕對報酬":      [0,   0,   0,   0,   0],
    "多重資產":      [0,   0,   0,   0,   0],
}, index=list(RISK_PROFILES)).T / 100

# 資料品質檢查用的個別參考指標（單一國家、產業型基金以更貼近的市場代表比對）
DQ_REF = {
    "0P0000CUX3": "EWT", "0P00009XVV.TW": "EWT", "0P00006TVD": "INDA",
    "0P00000JN5": "MCHI", "0P0001I7J9": "MCHI", "0P00015GS6": "AAXJ",
    "0P0001843D": "GDX", "0P000063G7": "XLE", "0P00001E4H": "VNQI",
    "0P00000WAL": "BNDX", "SCUIX": "IWM", "SMDIX": "VO",
    "PRNHX": "IWM", "FLPSX": "VO", "PRASX": "AAXJ", "MAPTX": "AAXJ", "VWITX": "MUB",
    "PFORX": "BNDX", "TGBAX": "BWX", "PTSHX": "SHY", "VFSUX": "VCSH", "FFRHX": "BKLN",
    "AEPGX": "EFA", "DODFX": "EFA", "OAKIX": "EFA", "ANWPX": "ACWI", "SMCWX": "ACWI",
    "CWGIX": "ACWI", "PCRIX": "DBC", "AQMIX": "DBMF",
}

# ───────────────────────── 法規 ─────────────────────────
# 參考《證券投資信託基金管理辦法》及組合型基金公開說明書之投資限制
COMMODITY_LIKE = {"GLD", "IAU", "SLV", "DBC", "GSG", "PDBC", "DBMF", "KMLM", "PCRIX", "AQMIX"}
REG_LIMITS = {
    "min_funds": 5,          # 子基金至少 5 檔
    "max_single": 0.30,      # 單一子基金不超過淨資產 30%
    "max_commodity": 0.10,   # 期貨信託基金、商品/槓桿/反向 ETF 合計不超過 10%
    "min_fund_total": 0.70,  # 投資子基金總額不低於淨資產 70%
}

# 同類比較基準
BENCHMARK_LABEL = {"股票": "ACWI 全球股市", "債券": "AGG 美國綜合債",
                   "另類": "60/40 股債", "多重資產": "60/40 股債"}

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
        _UNIVERSE, columns=["代碼", "名稱", "資產類別", "子類別", "管理方式", "類型"]
    )
    df["施羅德"] = df["名稱"].str.startswith("施羅德")
    df["配置層級"] = [sleeve_of(a, b) for a, b in zip(df["資產類別"], df["子類別"])]
    df["法規分類"] = df["代碼"].map(lambda t: "商品/期貨型" if t in COMMODITY_LIKE else "一般")
    return df.set_index("代碼")


def all_tickers() -> list[str]:
    return list(universe_df().index) + EXTRA_TICKERS
