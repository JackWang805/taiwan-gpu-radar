# 顯示卡歷史價格走勢與採購時機量化分析系統

本專題對應《顯示卡歷史價格走勢與採購時機量化分析——以台灣零售通路公開報價為例》，鎖定 **RTX 5060 ～ RTX 5090 全系列（含 Ti 與 Ti SUPER 細分型號）**，整合台灣零售通路爬蟲、資料清洗與 SKU 歸一化、PDR / CPP 量化指標、Walk-Forward 歷史回測與 Streamlit + Plotly 互動查詢介面。

## 專案架構

- `gpu_tracker/config.py`：目標晶片、3DMark Time Spy 基準跑分、合理價位邊界與燈號設定
- `gpu_tracker/db.py`：SQLite 資料庫管理與查詢介面
- `gpu_tracker/cleaner.py`：品名歸一化、Regex 嚴格切分晶片（避免 5060 Ti / 5070 Ti / 5090D 混入）、限組裝／福利品／二手品分離與異常高低價稽核標記
- `gpu_tracker/scrapers.py`：原價屋 Coolpc、PChome 24h、欣亞數位公開報價擷取，以及比價網歷史 CSV 匯入
- `gpu_tracker/metrics.py`：統一中位數口徑之 PDR 計算、同晶片級距 CPP 中位數比較與四色採購燈號（含缺貨與資料不足規則）
- `gpu_tracker/backtest.py`：零前視偏差 Walk-Forward 歷史回測與門檻敏感度驗證
- `gpu_tracker/seed_data.py`：90 天寫實模擬歷史報價生成器（供原型展示與回測驗證）
- `run_daily.py`：每日排程爬蟲與批次更新指令工具
- `app.py`：Streamlit + Plotly 互動式網頁查詢系統
- `tests/test_system.py`：自動化單元與整合測試

## 快速啟動

### 方式一：雙擊啟動（Windows 最簡單）
- 雙擊 **`啟動系統.bat`** 即可在本機開啟互動式網頁介面。
- 雙擊 **`開啟公開分享網址.bat`** 可同時啟動網站與 Cloudflare Tunnel，產生 `https://xxxx.trycloudflare.com` 公開網址直接傳給朋友觀看（本機開機期間有效）。
- 雙擊 **`每日自動抓價.bat`**（或設定至 Windows 工作排程器）即可自動執行三大通路每日抓價並記錄於 `data/daily_scrape.log`。

### 方式二：終端機指令
```powershell
# 1. 啟動虛擬環境
.\.venv\Scripts\Activate.ps1

# 2. 執行自動化測試
pytest -v

# 3. 執行三大通路即時爬蟲（或加上 --stonks 同步原價屋時光機歷史）
python run_daily.py --live

# 4. 啟動 Streamlit 互動查詢網頁
streamlit run app.py
```

## 免費 24 小時公開部署（GitHub + Streamlit Community Cloud）
專案已於 `.gitignore` 保留 `data/gpu_prices.db`（預載 120 天真實歷史）。只要將專案上傳至 GitHub，再至 [share.streamlit.io](https://share.streamlit.io) 指定 `app.py` 即可免費產生永久公開網址（關電腦朋友也能 24 小時瀏覽），詳細步驟請見 [雲端永久部署教學.md](雲端永久部署教學.md)。
