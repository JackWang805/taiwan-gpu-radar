@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [%date% %time%] 開始執行每日三大通路爬蟲... >> data\daily_scrape.log
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_daily.py --live >> data\daily_scrape.log 2>&1
) else (
    python run_daily.py --live >> data\daily_scrape.log 2>&1
)
echo [%date% %time%] 執行完成。 >> data\daily_scrape.log
