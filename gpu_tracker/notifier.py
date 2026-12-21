"""高價值市場事件主動推播模組（支援 Discord Webhook 與 Telegram Bot）。

支援事件類型（由 metrics.detect_market_alerts 產生）：
- unbundled: 🔓 解除限搭機開放單買
- green_signal: 🟢 推薦入手綠燈
- new_hist_low: 💎 新創 120 天史低價
- big_drop: 📉 單週大幅降價

環境變數設定：
- DISCORD_WEBHOOK_URL: Discord 頻道 Webhook 網址
- TELEGRAM_BOT_TOKEN: Telegram Bot Token
- TELEGRAM_CHAT_ID: Telegram 群組／頻道 Chat ID
- PUBLIC_APP_URL: 顯卡買手雷達公開網站網址（選填，將自動附上單卡直達連結）
"""

from __future__ import annotations

import os
from typing import Iterable
from urllib.parse import urlencode

import requests

EVENT_EMBED_COLORS = {
    "unbundled": 0x7C3AED,     # 紫色：解禁單買
    "green_signal": 0x16A34A,  # 綠色：綠燈推薦
    "new_hist_low": 0x2563EB,  # 藍色：創史低
    "big_drop": 0xEA580C,      # 橘色：大降價
}


def _build_card_url(alert: dict, app_url: str) -> str:
    base = app_url.rstrip("/")
    if not base:
        return str(alert.get("best_store_url") or "")
    qs = urlencode({"chip": alert.get("chip", ""), "sku": alert.get("sku_key", "")})
    return f"{base}/?{qs}"


def format_alerts_text(alerts: list[dict], app_url: str = "") -> str:
    """將事件清單格式化為適合 Telegram / 終端機檢視的純文字摘要。"""
    if not alerts:
        return "今日無重大降價或解除限搭機事件。"
    lines = [f"🎯 顯卡買手雷達｜今日重點快報（共 {len(alerts)} 則）", ""]
    for item in alerts[:15]:
        link = _build_card_url(item, app_url)
        lines.append(f"{item['badge']}｜{item['display_name']}")
        lines.append(f"  {item['summary']}")
        if link:
            lines.append(f"  🔗 {link}")
        lines.append("")
    return "\n".join(lines).strip()


def send_discord_alerts(
    alerts: list[dict],
    webhook_url: str,
    app_url: str = "",
    timeout: int = 15,
) -> bool:
    """透過 Discord Webhook 發送卡片式降價／解禁速報（每次最多 10 則 Embed）。"""
    if not alerts or not webhook_url:
        return False

    embeds = []
    for item in alerts[:10]:
        url = _build_card_url(item, app_url)
        embed = {
            "title": f"{item['badge']}｜{item['display_name']}",
            "description": item["summary"],
            "color": EVENT_EMBED_COLORS.get(item.get("event_type", ""), 0x2563EB),
            "fields": [
                {"name": "今日最低價", "value": f"NT$ {int(item['today_min_price']):,}", "inline": True},
                {"name": "最便宜通路", "value": str(item["best_store"]), "inline": True},
                {"name": "日期", "value": str(item["as_of_date"]), "inline": True},
            ],
        }
        if url:
            embed["url"] = url
        embeds.append(embed)

    payload = {
        "username": "顯卡買手雷達",
        "content": f"📡 偵測到 **{len(alerts)} 筆** 顯卡重點買點／解禁動態：",
        "embeds": embeds,
    }
    resp = requests.post(webhook_url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return True


def send_telegram_alerts(
    alerts: list[dict],
    bot_token: str,
    chat_id: str,
    app_url: str = "",
    timeout: int = 15,
) -> bool:
    """透過 Telegram Bot API 發送文字快報。"""
    if not alerts or not bot_token or not chat_id:
        return False
    text = format_alerts_text(alerts, app_url=app_url)
    api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    resp = requests.post(
        api_url,
        json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
        timeout=timeout,
    )
    resp.raise_for_status()
    return True


def dispatch_alerts(alerts: Iterable[dict], dry_run: bool = False) -> dict:
    """讀取環境變數並派送通知；未設定 Webhook/Token 時優雅略過。"""
    alert_list = list(alerts)
    app_url = os.environ.get("PUBLIC_APP_URL", "").strip()
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    result = {
        "alert_count": len(alert_list),
        "discord_sent": False,
        "telegram_sent": False,
        "preview": format_alerts_text(alert_list, app_url=app_url),
        "errors": [],
    }
    if not alert_list or dry_run:
        return result

    if discord_url:
        try:
            result["discord_sent"] = send_discord_alerts(alert_list, discord_url, app_url=app_url)
        except Exception as exc:
            result["errors"].append(f"Discord 推播失敗: {exc}")

    if tg_token and tg_chat:
        try:
            result["telegram_sent"] = send_telegram_alerts(alert_list, tg_token, tg_chat, app_url=app_url)
        except Exception as exc:
            result["errors"].append(f"Telegram 推播失敗: {exc}")

    return result
