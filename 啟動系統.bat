@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   顯示卡歷史價格走勢與採購時機量化分析系統 —— 啟動中
echo ============================================================
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    streamlit run app.py
)
pause
