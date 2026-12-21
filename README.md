# 顯卡買手雷達｜台灣顯卡歷史價格走勢與採購時機量化分析系統（v2.0 產品版）

鎖定 **NVIDIA RTX 5060 ～ RTX 5090（含 Ti / Ti SUPER）與 AMD Radeon RX 9060 XT / RX 9070 / RX 9070 GRE / RX 9070 XT**，整合台灣三大零售通路（原價屋 Coolpc、欣亞數位、PChome 24h）公開報價與原價屋時光機歷史資料，提供買點評估燈號、依 VRAM 分級之 CP 值／本地 AI 顯存成本排行、機殼卡長與散熱篩選、三通路分線走勢圖、誠實雙口徑 Walk-Forward 回測與 Discord／Telegram 降價解禁推播。

## v2.0 產品化核心特色

- **跨陣營＋雙用途視角**：同時支援 NVIDIA RTX 50 與 AMD RX 9000；可切換「🎮 遊戲性價比（3DMark 跑分，且依 8GB/16GB VRAM 獨立分級）」與「🤖 本地 AI 算力（每 GB 顯存成本）」。
- **硬體裝機相容性與刷卡回饋試算**：自動從通路標題萃取卡長（cm）、三風扇／雙風扇／水冷、保固年限、白色外觀與建議電源瓦數，並支援 PChome 刷卡回饋／折價券實付到手價折算。
- **互動體驗與社群分享**：首頁推薦卡／史低雷達一鍵點擊跳轉單卡走勢、商品實圖縮圖、⭐ 我的比較清單（Watchlist）、三通路分線比價走勢圖，以及一鍵複製「PTT／LINE／Discord 問單比價小卡」。
- **安全唯讀前台＋24/7 無人值守排程**：公開部署預設採唯讀模式（防訪客誤傳 CSV 污染資料庫或狂按抓價導致 IP 封鎖，開啟 XSRF 防護）；透過 `.github/workflows/daily_scrape.yml` 每日早晚自動抓價寫回資料庫並觸發 **🔓 解除限搭機／💎 新創史低／📉 大幅降價** 自動推播。

## 專案架構

- `gpu_tracker/config.py`：NVIDIA + AMD 目標晶片、3DMark Time Spy 跑分、建議電源與合理價位邊界
- `gpu_tracker/db.py`：SQLite 資料庫管理、自動欄位遷移與通路健康狀態存取
- `gpu_tracker/cleaner.py`：跨陣營品名歸一化、卡長／散熱／保固／白色外觀萃取、搭機／福利品／二手分離與異常價稽核
- `gpu_tracker/scrapers.py`：原價屋、PChome 24h（含商品縮圖）、欣亞數位（含商品縮圖）並行爬蟲與 `pc.stonks.tw` 歷史回補
- `gpu_tracker/metrics.py`：統一中位數 PDR、VRAM 分級 CPP、AI 顯存成本、三通路分線序列與高價值市場事件偵測
- `gpu_tracker/backtest.py`：零前視偏差 Walk-Forward 回測（實質下跌率 `<0%` vs 未再續漲率 `<=0%`、去重複波段事件數與隨機基準）
- `gpu_tracker/notifier.py`：Discord Webhook 卡片與 Telegram Bot 主動推播引擎
- `run_daily.py`：每日抓價、歷史補齊與事件推播 CLI 工具
- `.github/workflows/daily_scrape.yml`：GitHub Actions 每日定時自動抓價、資料庫持久化與推播排程
- `app.py`：Streamlit + Plotly 正式產品版互動網頁介面
- `tests/test_system.py`：自動化單元與整合測試套件

## 快速啟動

### 方式一：Windows 一鍵啟動（本機自動解鎖管理權限）
- 雙擊 **`啟動系統.bat`**：開啟本機互動網頁（自動設定 `GPU_RADAR_LOCAL_ADMIN=1`，可直接於側邊欄觸發即時抓價與 CSV 匯入）。
- 雙擊 **`開啟公開分享網址.bat`**：同時啟動本機網站與 Cloudflare Tunnel 臨時公開網址。
- 雙擊 **`每日自動抓價.bat`**：執行三大通路每日抓價並記錄於 `data/daily_scrape.log`。

### 方式二：終端機指令
```powershell
# 1. 啟動虛擬環境
.\.venv\Scripts\Activate.ps1

# 2. 執行自動化測試
pytest -v

# 3. 補齊近 120 天原價屋歷史（含 AMD RX 9000）＋今日三大通路即時抓價＋預覽推播
python run_daily.py --stonks --days 120 --live --notify --dry-run

# 4. 啟動 Streamlit 互動查詢網頁
$env:GPU_RADAR_LOCAL_ADMIN="1"; streamlit run app.py
```

## 24 小時免費雲端永久部署與自動推播
詳細設定步驟（含 GitHub Actions 每日自動更新、Streamlit Cloud `ADMIN_PASSWORD` / `PUBLIC_APP_URL` 與 Discord / Telegram 推播 Secrets 設定）請見 [雲端永久部署教學.md](雲端永久部署教學.md)。
