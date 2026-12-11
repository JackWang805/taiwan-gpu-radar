@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   顯卡買手雷達 —— 一鍵啟動網站與公開分享網址 (Cloudflare Tunnel)
echo ============================================================
echo.

echo [1/2] 啟動本機 Streamlit 網站服務 (Port 8501)...
if exist ".venv\Scripts\streamlit.exe" (
    start "GPU Radar Streamlit" /min ".venv\Scripts\streamlit.exe" run app.py --server.port 8501 --server.headless true
) else (
    start "GPU Radar Streamlit" /min streamlit run app.py --server.port 8501 --server.headless true
)

timeout /t 4 /nobreak >nul

echo [2/2] 正在建立 Cloudflare 公開分享網址...
echo 出現 https://xxxx.trycloudflare.com 後即可複製傳給朋友！
echo （請保持此視窗開啟，關閉視窗或關機後臨時網址即停止連線）
echo.

if exist "C:\Program Files (x86)\cloudflared\cloudflared.exe" (
    "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8501 --no-autoupdate
) else if exist "C:\Program Files\cloudflared\cloudflared.exe" (
    "C:\Program Files\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8501 --no-autoupdate
) else (
    cloudflared tunnel --url http://127.0.0.1:8501 --no-autoupdate
)
pause
