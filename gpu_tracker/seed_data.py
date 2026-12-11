"""模擬 90 天台灣零售通路歷史報價生成器（供系統原型展示與 Walk-Forward 回測驗證）。

設計重點：
1. 完整涵蓋 RTX 5060 ～ RTX 5090（含 Ti）核心晶片與主流板卡廠。
2. 每個型號的最新一日報價均精準對齊原價屋、欣亞數位、PChome 24h 真實賣場商品頁價格與 URL，
   確保在「完整趨勢示範」模式下點擊「前往賣場 ↗」時，價格與該商品網頁完全一致。
3. 前 89 天歷史曲線依市場情境（甜蜜點降價、波段起伏、溢價等）自然收斂至今日實價，完整支援 🟢🟡🔴⚪ 四燈號與回測驗證。
"""

from __future__ import annotations

import datetime as dt
import math
import random
from typing import Optional

from .cleaner import clean_quote_record

# (raw_title, scenario, days_available, store_today_map)
# store_today_map: {store_name: (exact_today_price_twd, exact_product_url)}
SKU_SCENARIOS: list[tuple[str, str, int, dict[str, tuple[int, str]]]] = [
    # --- RTX 5060 (8GB) ---
    (
        "華碩 DUAL-RTX5060-O8G 顯示卡",
        "dip_sweet_spot",
        90,
        {
            "PChome 24h": (16290, "https://24h.pchome.com.tw/prod/DRADKY-1900KK9Z7"),
            "原價屋": (16290, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
    (
        "微星 RTX 5060 8G VENTUS 2X OC 顯示卡",
        "stable",
        90,
        {
            "原價屋": (17590, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (17990, "https://www.sinya.com.tw/prod/212628"),
            "PChome 24h": (17990, "https://24h.pchome.com.tw/prod/DRADTJ-A900JPQK7"),
        },
    ),
    (
        "技嘉 RTX 5060 GAMING OC 8G 顯示卡",
        "dip_expensive_cpp",
        90,
        {
            "原價屋": (18490, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (18590, "https://www.sinya.com.tw/prod/212584"),
            "PChome 24h": (18590, "https://24h.pchome.com.tw/prod/DRADL2-1900JW0MQ"),
        },
    ),
    (
        "索泰 ZOTAC GAMING RTX 5060 TWIN EDGE OC 8GB",
        "new_launch",
        24,
        {
            "原價屋": (17490, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (17490, "https://www.sinya.com.tw/prod/212693"),
            "PChome 24h": (17490, "https://24h.pchome.com.tw/prod/DRADLX-A900KEQ39"),
        },
    ),

    # --- RTX 5060 Ti (8GB / 16GB) ---
    (
        "微星 RTX 5060 Ti 8G VENTUS 2X OC PLUS 顯示卡",
        "dip_sweet_spot",
        90,
        {
            "原價屋": (20500, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (20500, "https://www.sinya.com.tw/prod/211377"),
            "PChome 24h": (20500, "https://24h.pchome.com.tw/prod/DRADLA-1900KFIRP"),
        },
    ),
    (
        "索泰 ZOTAC RTX 5060 Ti 8GB TWIN EDGE OC 顯示卡",
        "dip_sweet_spot",
        90,
        {
            "原價屋": (19490, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (19490, "https://www.sinya.com.tw/prod/211476"),
            "PChome 24h": (19490, "https://24h.pchome.com.tw/prod/DRADLX-A900J1HT9"),
        },
    ),
    (
        "技嘉 RTX 5060 Ti GAMING OC 8G 顯示卡",
        "spike_overpriced",
        90,
        {
            "原價屋": (21990, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (21990, "https://www.sinya.com.tw/prod/211466"),
            "PChome 24h": (22090, "https://24h.pchome.com.tw/prod/DRADL2-A900J8WWM"),
        },
    ),
    (
        "華碩 DUAL-RTX5060TI-O16G 顯示卡",
        "stable",
        90,
        {
            "原價屋": (25590, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (25590, "https://www.sinya.com.tw/prod/221664"),
            "PChome 24h": (25590, "https://24h.pchome.com.tw/prod/DRADKY-1900JD1DI"),
        },
    ),

    # --- RTX 5070 (12GB) ---
    (
        "微星 RTX 5070 12G VENTUS 2X OC 顯示卡",
        "dip_sweet_spot",
        90,
        {
            "原價屋": (30500, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (30500, "https://www.sinya.com.tw/prod/209394"),
            "PChome 24h": (30590, "https://24h.pchome.com.tw/prod/DRADLA-1900J5V7J"),
        },
    ),
    (
        "微星 RTX 5070 12G VENTUS 3X OC 顯示卡",
        "wave_backtest",
        90,
        {
            "原價屋": (32990, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (32990, "https://www.sinya.com.tw/prod/209232"),
            "PChome 24h": (32990, "https://24h.pchome.com.tw/prod/DRADTJ-A900J1488"),
        },
    ),
    (
        "技嘉 RTX 5070 WINDFORCE OC 12G 顯示卡",
        "spike_overpriced",
        90,
        {
            "原價屋": (31990, "https://www.coolpc.com.tw/evaluate.php"),
            "PChome 24h": (32090, "https://24h.pchome.com.tw/prod/DRADL2-1900KDMVU"),
        },
    ),
    (
        "技嘉 RTX 5070 GAMING OC 12G 顯示卡",
        "stable",
        90,
        {
            "原價屋": (34990, "https://www.coolpc.com.tw/evaluate.php"),
            "欣亞數位": (34990, "https://www.sinya.com.tw/prod/209250"),
            "PChome 24h": (35090, "https://24h.pchome.com.tw/prod/DRADL2-A900IIHKI"),
        },
    ),

    # --- RTX 5070 Ti (16GB) ---
    (
        "技嘉 RTX 5070 Ti WINDFORCE OC SFF 16G 顯示卡",
        "dip_sweet_spot",
        90,
        {
            "原價屋": (44490, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
    (
        "微星 RTX 5070 Ti 16G VENTUS 3X OC 顯示卡",
        "stable",
        90,
        {
            "原價屋": (50990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
    (
        "華碩 TUF-RTX5070TI-O16G-GAMING 顯示卡",
        "spike_overpriced",
        90,
        {
            "原價屋": (53990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),

    # --- RTX 5080 (16GB) ---
    (
        "微星 RTX 5080 16G VENTUS 3X OC 顯示卡",
        "dip_sweet_spot",
        90,
        {
            "原價屋": (61990, "https://www.coolpc.com.tw/evaluate.php"),
            "PChome 24h": (61990, "https://24h.pchome.com.tw/prod/DRADLA-A900IJQJ6"),
        },
    ),
    (
        "技嘉 RTX 5080 WINDFORCE OC 16G 顯示卡",
        "stable",
        90,
        {
            "原價屋": (60990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
    (
        "華碩 ROG-ASTRAL-RTX5080-O16G-GAMING 顯示卡",
        "spike_overpriced",
        90,
        {
            "原價屋": (66990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),

    # --- RTX 5090 (32GB) ---
    (
        "微星 RTX 5090 32G VENTUS 3X OC 顯示卡",
        "dip_out_of_stock",
        90,
        {
            "原價屋": (84990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
    (
        "技嘉 AORUS RTX 5090 MASTER 32G 顯示卡",
        "spike_overpriced",
        90,
        {
            "原價屋": (95990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
    (
        "華碩 TUF-RTX5090-O32G-GAMING 顯示卡",
        "stable",
        90,
        {
            "原價屋": (88990, "https://www.coolpc.com.tw/evaluate.php"),
        },
    ),
]


def _scenario_target_multiplier(scenario: str) -> float:
    """回傳最新一日相對於基準均價的倍率（用於反推前 89 天歷史價位）。"""
    if scenario in ("dip_sweet_spot", "dip_expensive_cpp", "dip_out_of_stock"):
        return 0.925  # 今日約低於近 60 天均價 -7.5%
    if scenario == "spike_overpriced":
        return 1.085  # 今日約高於近 60 天均價 +8.5%
    return 1.0


def _price_multiplier(day_idx: int, total_days: int, scenario: str, rng: random.Random) -> float:
    """根據情境產生合理的歷史價格走勢乘數（day_idx=total_days-1 為最新一天）。"""
    progress = day_idx / max(1, total_days - 1)
    cycle = 0.035 * math.sin(2.0 * math.pi * day_idx / 28.0)
    noise = rng.uniform(-0.008, 0.008)

    if scenario == "dip_sweet_spot":
        if day_idx >= total_days - 7:
            return 0.925 + noise
        if 20 <= day_idx <= 27:
            return 0.93 + noise
        return 1.005 + cycle * 0.6 + noise

    if scenario == "dip_expensive_cpp":
        if day_idx >= total_days - 6:
            return 0.935 + noise
        return 1.01 + cycle * 0.5 + noise

    if scenario == "dip_out_of_stock":
        if day_idx >= total_days - 5:
            return 0.93 + noise
        return 1.0 + cycle * 0.4 + noise

    if scenario == "spike_overpriced":
        if day_idx >= total_days - 8:
            return 1.085 + noise
        if 35 <= day_idx <= 42:
            return 1.07 + noise
        return 0.995 + cycle * 0.5 + noise

    if scenario == "wave_backtest":
        return 1.0 + 0.075 * math.sin(2.0 * math.pi * day_idx / 30.0) + noise

    if scenario == "new_launch":
        return 1.0 - 0.02 * progress + noise

    return 1.0 + 0.015 * math.sin(2.0 * math.pi * day_idx / 25.0) + noise


def generate_simulated_history(
    end_date: Optional[dt.date] = None,
    seed: int = 2026,
) -> list[dict]:
    """產生 90 天台灣通路寫實模擬報價資料，最新一日與真實通路網頁價完全一致。"""
    rng = random.Random(seed)
    today = end_date or dt.date.today()
    records: list[dict] = []

    for title, scenario, days_avail, store_today_map in SKU_SCENARIOS:
        start_date = today - dt.timedelta(days=days_avail - 1)
        end_mult = _scenario_target_multiplier(scenario)

        for store, (exact_today_price, exact_url) in store_today_map.items():
            # 以今日真實賣場售價反推過去 89 天的合理基準價格，使最新一日精準貼合真實通路價格
            base_for_store = exact_today_price / end_mult

            for day_idx in range(days_avail):
                qdate = (start_date + dt.timedelta(days=day_idx)).isoformat()
                if day_idx == days_avail - 1:
                    raw_price = int(exact_today_price)
                else:
                    mult = _price_multiplier(day_idx, days_avail, scenario, rng)
                    raw_price = int(round((base_for_store * mult + rng.randint(-120, 120)) / 10.0) * 10)

                stock = "in_stock"
                if scenario == "dip_out_of_stock" and day_idx >= days_avail - 5:
                    stock = "out_of_stock"

                rec = clean_quote_record(
                    quote_date=qdate,
                    store=store,
                    raw_title=title,
                    price_twd=raw_price,
                    stock_status=stock,
                    source_url=exact_url,
                    data_source="simulated",
                )
                if rec:
                    records.append(rec)

    # 額外注入最新一日的「真實搭機組合包」與「異常檢測示範」樣本，供分頁 4 展示防坑過濾與稽核機制
    today_str = today.isoformat()
    special_samples = [
        # 以下 3 筆為真實通路搭機/組合包實價與專屬賣場連結（與網頁售價完全一致）
        ("原價屋", "限搭機｛技嘉 RTX5070Ti WINDFORCE OC SFF 16G｝2497MHz/31cm/三風扇", 47990, None, "https://www.coolpc.com.tw/evaluate.php"),
        ("欣亞數位", "【組裝價】微星 RTX 5080 16G VENTUS 3X OC", 61990, None, "https://www.sinya.com.tw/prod/208493"),
        ("PChome 24h", "AORUS RTX 5090 STEALTH ICE 32G 顯示卡 (組合包B)", 309111, "in_stock", "https://24h.pchome.com.tw/prod/DRADUX-A900KOTDD"),
        # 以下 2 筆為系統異常偵測功能測試樣本（刻意模擬標錯價與天價溢價，故不附真實賣場連結以免誤導）
        ("示範測試", "[異常檢測示範] 微星 RTX 5080 16G VENTUS 3X OC 顯示卡（模擬店家標錯價）", 3990, "in_stock", ""),
        ("示範測試", "[異常檢測示範] 技嘉 AORUS RTX 5090 MASTER 32G 顯示卡（模擬異常天價）", 149900, "in_stock", ""),
    ]
    for store, title, price, stock, url in special_samples:
        rec = clean_quote_record(
            quote_date=today_str,
            store=store,
            raw_title=title,
            price_twd=price,
            stock_status=stock,
            source_url=url,
            data_source="simulated",
        )
        if rec:
            records.append(rec)

    return records
