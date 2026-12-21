@echo off
chcp 65001 >nul
cd /d "%~dp0"
set GPU_RADAR_LOCAL_ADMIN=1
echo ============================================================
echo   顯卡買手雷達 —— 本機啟動中（已自動開啟本機管理權限）
echo ============================================================
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    streamlit run app.py
)
pause
