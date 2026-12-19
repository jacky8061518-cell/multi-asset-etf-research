# 多重資產 基金/ETF 研究與配置平台

**線上版：** https://multi-asset-etf-research.streamlit.app

示範一套完整的多重資產研究流程：**篩選 → 量化 + 質化評分 → 風格分析 → 組合配置 → 滾動回測 → 壓力測試**。
以 37 檔全球 ETF 為基金池，資料來自 Yahoo Finance（還原權息價格）。

> 僅供研究示範，不構成投資建議。費用率為約略值。

## 執行

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/streamlit run app.py
```

價格快取在 `data/prices.csv`（已隨專案附上，雲端不需即時下載）；側欄可重新下載最新價格，下載失敗時沿用快取。

## 功能

| 分頁 | 內容 | 方法 |
|---|---|---|
| ① 基金池篩選 | 依資產類別、費用率、成立年數過濾 | — |
| ② 量化 + 質化評分 | 同類百分位評分 + 5 項質化盡職調查分數，權重皆可調 | Sharpe、Sortino、最大回撤、資訊比率、上/下檔捕獲率、Alpha/Beta、超額一致性；同類基準：股票 ACWI、債券 AGG、另類 60/40 |
| ③ 風格分析 | 看出標的實際曝險、偵測風格漂移 | Sharpe (1992) Returns-based Style Analysis，含滾動 2 年窗 |
| ④ 組合配置 | 單一標的上下限、資產類別區間限制 | 等權重、最小變異數、最大 Sharpe（報酬收縮）、風險平價、Black-Litterman（Idzorek 信心）；共變異數用 Ledoit-Wolf 收縮 |
| ⑤ 滾動回測 | 與 60/40、等權重比較 | Walk-forward：每次再平衡只用當時以前的資料；權重漂移、換手率扣成本 |
| ⑥ 壓力測試 | 2008、2011、2018 Q4、2020、2022、2025 歷史情境 | 目前權重套用歷史報酬，標示資料覆蓋率 |

預設限制參考台灣組合型基金規範：子基金至少 5 檔、單一子基金不超過 30%。

## 結構

```
app.py              Streamlit 介面
src/universe.py     基金池、基準、風格指數、壓力情境定義
src/data.py         價格下載與快取
src/analytics.py    指標、評分、風格分析
src/optimizer.py    共變異數估計、配置方法、Black-Litterman
src/backtest.py     滾動回測、壓力測試
```

## 實務延伸方向

- 改接 Morningstar / Bloomberg / Lipper，納入主動型基金與境外基金（需確認在台核備可銷售）
- 持股穿透：產業、國家、因子曝險與子基金持股重疊
- 績效歸因：配置效果 vs 選基效果（Brinson）
- 收益型商品：配息來源與可持續性分析
- 盡職調查紀錄資料庫，以 LLM 摘要基金月報與經理人評論
