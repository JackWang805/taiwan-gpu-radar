"""系統設定與常數定義（支援 NVIDIA RTX 50 系列 + AMD Radeon RX 9000 系列）。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "gpu_prices.db"

# 鎖定主流至旗艦新世代晶片：NVIDIA RTX 5060～5090（含 Ti / 預留 Ti SUPER）+ AMD RX 9060～9070 系列
TARGET_CHIPS = [
    "RTX 5060",
    "RTX 5060 Ti",
    "RTX 5060 Ti SUPER",
    "RTX 5070",
    "RTX 5070 Ti",
    "RTX 5070 Ti SUPER",
    "RTX 5080",
    "RTX 5080 Ti",
    "RTX 5080 Ti SUPER",
    "RTX 5090",
    "RX 9060 XT",
    "RX 9070",
    "RX 9070 GRE",
    "RX 9070 XT",
]

CHIP_VENDOR = {
    chip: ("AMD" if chip.startswith("RX ") else "NVIDIA")
    for chip in TARGET_CHIPS
}

# 各晶片官方建議最低電源瓦數（供裝機相容性提示）
RECOMMENDED_PSU_W = {
    "RTX 5060": 550,
    "RTX 5060 Ti": 600,
    "RTX 5060 Ti SUPER": 650,
    "RTX 5070": 650,
    "RTX 5070 Ti": 750,
    "RTX 5070 Ti SUPER": 750,
    "RTX 5080": 850,
    "RTX 5080 Ti": 850,
    "RTX 5080 Ti SUPER": 1000,
    "RTX 5090": 1000,
    "RX 9060 XT": 550,
    "RX 9070": 650,
    "RX 9070 GRE": 650,
    "RX 9070 XT": 750,
}

# 各晶片常見供電接頭與 3A 遊戲高畫質預估平均 FPS（原生光柵參考，不含畫格生成）
CHIP_CONSUMER_SPECS = {
    "RTX 5060": {"connector": "單 8-pin（舊電源友善）", "fps_1080p": 98, "fps_1440p": 68, "fps_4k": 36},
    "RTX 5060 Ti": {"connector": "單 8-pin / 12V-2x6", "fps_1080p": 115, "fps_1440p": 82, "fps_4k": 44},
    "RTX 5060 Ti SUPER": {"connector": "16-pin (12V-2x6)", "fps_1080p": 130, "fps_1440p": 95, "fps_4k": 52},
    "RTX 5070": {"connector": "16-pin (12V-2x6)", "fps_1080p": 145, "fps_1440p": 108, "fps_4k": 60},
    "RTX 5070 Ti": {"connector": "16-pin (12V-2x6)", "fps_1080p": 172, "fps_1440p": 132, "fps_4k": 76},
    "RTX 5070 Ti SUPER": {"connector": "16-pin (12V-2x6)", "fps_1080p": 184, "fps_1440p": 144, "fps_4k": 84},
    "RTX 5080": {"connector": "16-pin (12V-2x6)", "fps_1080p": 195, "fps_1440p": 154, "fps_4k": 92},
    "RTX 5080 Ti": {"connector": "16-pin (12V-2x6)", "fps_1080p": 215, "fps_1440p": 176, "fps_4k": 108},
    "RTX 5080 Ti SUPER": {"connector": "16-pin (12V-2x6)", "fps_1080p": 225, "fps_1440p": 185, "fps_4k": 115},
    "RTX 5090": {"connector": "16-pin (12V-2x6)", "fps_1080p": 245, "fps_1440p": 210, "fps_4k": 138},
    "RX 9060 XT": {"connector": "單 8-pin（舊電源友善）", "fps_1080p": 114, "fps_1440p": 81, "fps_4k": 43},
    "RX 9070": {"connector": "雙 8-pin（舊電源友善）", "fps_1080p": 140, "fps_1440p": 104, "fps_4k": 58},
    "RX 9070 GRE": {"connector": "雙 8-pin（舊電源友善）", "fps_1080p": 142, "fps_1440p": 105, "fps_4k": 58},
    "RX 9070 XT": {"connector": "雙/三 8-pin（多數免轉接）", "fps_1080p": 180, "fps_1440p": 138, "fps_4k": 82},
}

# GTA 6 PC 版（高畫質＋光追預設）預估平均幀率（依架構算力、RAGE 引擎開放世界負載推估，非官方實測）
# 欄位：(native_1080p, native_1440p, native_4k, fg_1080p, fg_1440p, fg_4k)
GTA6_FPS_BASE = {
    "RTX 5060": (52, 34, 18, 88, 58, 30),
    "RTX 5060 Ti": (64, 48, 27, 106, 80, 46),
    "RTX 5060 Ti SUPER": (74, 55, 32, 122, 92, 54),
    "RTX 5070": (82, 62, 36, 135, 102, 62),
    "RTX 5070 Ti": (98, 76, 46, 160, 125, 78),
    "RTX 5070 Ti SUPER": (106, 83, 51, 172, 136, 86),
    "RTX 5080": (114, 90, 56, 185, 148, 96),
    "RTX 5080 Ti": (130, 106, 68, 210, 172, 115),
    "RTX 5080 Ti SUPER": (138, 112, 73, 220, 182, 124),
    "RTX 5090": (152, 126, 84, 240, 205, 145),
    "RX 9060 XT": (60, 45, 25, 98, 74, 42),
    "RX 9070": (76, 58, 34, 122, 94, 56),
    "RX 9070 GRE": (76, 57, 33, 122, 92, 54),
    "RX 9070 XT": (96, 74, 45, 152, 118, 74),
}


def estimate_gta6_fps(chip: str, vram_gb: int | None = None) -> dict:
    """依晶片等級與實際 VRAM 容量推估 GTA 6 PC 版（高畫質＋光追）原生與開超解析＋畫格生成幀率。"""
    base = GTA6_FPS_BASE.get(chip)
    if not base:
        return {}
    n1080, n1440, n4k, f1080, f1440, f4k = base
    is_amd = chip.startswith("RX ")
    upscaler = "FSR 4" if is_amd else "DLSS 4"

    # 8GB 顯存在 1440p / 4K 高畫質開放世界光追易遇顯存瓶頸，給予寫實修正與提醒
    low_vram_8g = vram_gb is not None and int(vram_gb) <= 8
    if low_vram_8g and chip in ("RTX 5060 Ti", "RX 9060 XT"):
        n1080 = max(48, n1080 - 2)
        n1440 = max(32, n1440 - 6)
        n4k = max(16, n4k - 5)
        f1080 = max(80, f1080 - 4)
        f1440 = max(54, f1440 - 10)
        f4k = max(28, f4k - 10)

    if f4k >= 90:
        badge = "🏆 4K 光追極致暢玩"
    elif f4k >= 70:
        badge = "🔥 2K 高幀暢玩 / 4K 順跑"
    elif f1440 >= 90:
        badge = "✅ 2K 高畫質 60+ 順玩主力"
    elif not low_vram_8g:
        badge = "✅ 1080p 暢玩 / 2K 順跑（16GB 顯存充裕）"
    else:
        badge = "⚠️ 1080p 高畫質順玩（8GB 顯存 2K 建議降材質）"

    # NVIDIA RTX 50 系列獨佔支援 DLSS 5（3D 引導神經渲染＋多畫格生成）：
    # 神經渲染提升寫實光影約需 20%~30% 額外算力與顯存開銷，8GB 卡在高解析度降幅較明顯
    if chip.startswith("RTX 50"):
        if low_vram_8g:
            d5_1080 = max(45, int(round(f1080 * 0.74)))
            d5_1440 = max(30, int(round(f1440 * 0.68)))
            d5_4k = max(16, int(round(f4k * 0.62)))
        else:
            d5_1080 = int(round(f1080 * 0.78))
            d5_1440 = int(round(f1440 * 0.78))
            d5_4k = int(round(f4k * 0.76))
    else:
        d5_1080 = None
        d5_1440 = None
        d5_4k = None

    return {
        "gta6_native_1080p": n1080,
        "gta6_native_1440p": n1440,
        "gta6_native_4k": n4k,
        "gta6_fg_1080p": f1080,
        "gta6_fg_1440p": f1440,
        "gta6_fg_4k": f4k,
        "gta6_dlss5_1080p": d5_1080,
        "gta6_dlss5_1440p": d5_1440,
        "gta6_dlss5_4k": d5_4k,
        "gta6_upscaler": upscaler,
        "gta6_badge": badge,
    }

# PChome 搜尋關鍵字（涵蓋主型號即可一併搜出對應之 Ti / XT / GRE 商品）
PCHOME_SEARCH_QUERIES = [
    "RTX 5060",
    "RTX 5060 Ti",
    "RTX 5070",
    "RTX 5070 Ti",
    "RTX 5080",
    "RTX 5090",
    "RX 9060 XT",
    "RX 9070",
    "RX 9070 XT",
]

# 3DMark Time Spy 圖形項目基準跑分（統一相同解析度與預設設定）
BENCHMARK_SCORES = {
    "RTX 5060": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 13700,
        "vram_gb": 8,
        "msrp_twd": 10990,
    },
    "RTX 5060 Ti": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 16400,
        "vram_gb": 16,
        "msrp_twd": 15590,
    },
    "RTX 5060 Ti SUPER": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 19500,
        "vram_gb": 16,
        "msrp_twd": 16990,
    },
    "RTX 5070": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 22500,
        "vram_gb": 12,
        "msrp_twd": 19990,
    },
    "RTX 5070 Ti": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 27800,
        "vram_gb": 16,
        "msrp_twd": 26990,
    },
    "RTX 5070 Ti SUPER": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 30200,
        "vram_gb": 16,
        "msrp_twd": 29990,
    },
    "RTX 5080": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 32800,
        "vram_gb": 16,
        "msrp_twd": 35990,
    },
    "RTX 5080 Ti": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 38500,
        "vram_gb": 24,
        "msrp_twd": 46990,
    },
    "RTX 5080 Ti SUPER": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 41000,
        "vram_gb": 24,
        "msrp_twd": 49990,
    },
    "RTX 5090": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 47000,
        "vram_gb": 32,
        "msrp_twd": 71990,
    },
    # --- AMD Radeon RX 9000 系列 ---
    "RX 9060 XT": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 16400,
        "vram_gb": 16,
        "msrp_twd": 11990,
    },
    "RX 9070": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 21000,
        "vram_gb": 16,
        "msrp_twd": 19990,
    },
    "RX 9070 GRE": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 21300,
        "vram_gb": 12,
        "msrp_twd": 17990,
    },
    "RX 9070 XT": {
        "benchmark_name": "3DMark Time Spy Graphics",
        "score": 29800,
        "vram_gb": 16,
        "msrp_twd": 22990,
    },
}

# 各晶片合理單卡市價範圍（用於異常高低價標記，保留原始網址供回查，不盲目刪除）
PRICE_SANITY_BOUNDS = {
    "RTX 5060": (8000, 26000),
    "RTX 5060 Ti": (11000, 38000),
    "RTX 5060 Ti SUPER": (13000, 42000),
    "RTX 5070": (15000, 46000),
    "RTX 5070 Ti": (22000, 65000),
    "RTX 5070 Ti SUPER": (25000, 70000),
    "RTX 5080": (28000, 85000),
    "RTX 5080 Ti": (36000, 98000),
    "RTX 5080 Ti SUPER": (38000, 110000),
    "RTX 5090": (58000, 185000),
    "RX 9060 XT": (8500, 30000),
    "RX 9070": (14000, 38000),
    "RX 9070 GRE": (12000, 34000),
    "RX 9070 XT": (17000, 46000),
}

# 量化評估預設參數
DEFAULT_PDR_WINDOW_DAYS = 60
MIN_VALID_DAYS_FOR_SIGNAL = 45
DEFAULT_BUY_THRESHOLD_PCT = -5.0
DEFAULT_WAIT_THRESHOLD_PCT = 5.0

# 燈號常數
SIGNAL_BUY = "推薦入手"
SIGNAL_HOLD = "中立觀望"
SIGNAL_WAIT = "建議緩買"
SIGNAL_INSUFFICIENT = "資料不足"

SIGNAL_META = {
    SIGNAL_BUY: {"emoji": "🟢", "color": "#16a34a"},
    SIGNAL_HOLD: {"emoji": "🟡", "color": "#ca8a04"},
    SIGNAL_WAIT: {"emoji": "🔴", "color": "#dc2626"},
    SIGNAL_INSUFFICIENT: {"emoji": "⚪", "color": "#64748b"},
}

# 目標通路名稱
STORES = ["原價屋", "欣亞數位", "PChome 24h"]

# NVIDIA + AMD 顯示卡效能天梯圖基準資料（統一採 3DMark Time Spy 圖形項目平均分數）
GPU_TIER_LADDER: list[dict] = [
    # --- NVIDIA GeForce ---
    {"brand": "NVIDIA", "model": "RTX 5090", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "32 GB", "score": 47000, "tier": "T0 旗艦卡皇", "resolution": "4K 極致光追 / 本地 AI", "tracked": True},
    {"brand": "NVIDIA", "model": "RTX 4090", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "24 GB", "score": 37000, "tier": "T1 次旗艦 4K", "resolution": "4K 高幀率光追", "tracked": False},
    {"brand": "NVIDIA", "model": "RTX 5080", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "16 GB", "score": 32800, "tier": "T1 次旗艦 4K", "resolution": "4K 高畫質暢玩", "tracked": True},
    {"brand": "NVIDIA", "model": "RTX 4080 SUPER", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "16 GB", "score": 28800, "tier": "T2 高階 2K/4K", "resolution": "4K 順跑 / 2K 高幀率", "tracked": False},
    {"brand": "NVIDIA", "model": "RTX 5070 Ti", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "16 GB", "score": 27800, "tier": "T2 高階 2K/4K", "resolution": "2K 極致 / 入門 4K", "tracked": True},
    {"brand": "NVIDIA", "model": "RTX 5070", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "12 GB", "score": 22500, "tier": "T3 主力 2K", "resolution": "2K 高畫質 3A 大作", "tracked": True},
    {"brand": "NVIDIA", "model": "RTX 4070 SUPER", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "12 GB", "score": 21200, "tier": "T3 主力 2K", "resolution": "2K 高畫質 3A 大作", "tracked": False},
    {"brand": "NVIDIA", "model": "RTX 5060 Ti", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "8 / 16 GB", "score": 16400, "tier": "T3 入門 2K", "resolution": "進階 1080p / 入門 2K", "tracked": True},
    {"brand": "NVIDIA", "model": "RTX 5060", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "8 GB", "score": 13700, "tier": "T4 主流 1080p", "resolution": "1080p 高幀率電競", "tracked": True},
    {"brand": "NVIDIA", "model": "RTX 4060", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "8 GB", "score": 10600, "tier": "T4 入門 1080p", "resolution": "1080p 順玩主流遊戲", "tracked": False},
    {"brand": "NVIDIA", "model": "RTX 5050", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "8 GB", "score": 10200, "tier": "T4 入門 1080p", "resolution": "1080p 輕量電競 / DLSS 4", "tracked": False},

    # --- AMD Radeon ---
    {"brand": "AMD", "model": "RX 7900 XTX", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "24 GB", "score": 30200, "tier": "T1 次旗艦 4K", "resolution": "4K 傳統光柵化強卡", "tracked": False},
    {"brand": "AMD", "model": "RX 9070 XT", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "16 GB", "score": 29800, "tier": "T2 高階 2K/4K", "resolution": "2K 極致 / 4K 暢玩", "tracked": True},
    {"brand": "AMD", "model": "RX 7900 XT", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "20 GB", "score": 27500, "tier": "T2 高階 2K/4K", "resolution": "2K 極致 / 4K 入門", "tracked": False},
    {"brand": "AMD", "model": "RX 9070 GRE", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "12 GB", "score": 21300, "tier": "T3 主力 2K", "resolution": "2K 高畫質對標 RTX 5070", "tracked": True},
    {"brand": "AMD", "model": "RX 9070", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "16 GB", "score": 21000, "tier": "T3 主力 2K", "resolution": "2K 大顯存主力卡", "tracked": True},
    {"brand": "AMD", "model": "RX 7800 XT", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "16 GB", "score": 20200, "tier": "T3 主力 2K", "resolution": "2K 高畫質經典卡", "tracked": False},
    {"brand": "AMD", "model": "RX 7700 XT", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "12 GB", "score": 17200, "tier": "T3 入門 2K", "resolution": "1080p 高幀率 / 入門 2K", "tracked": False},
    {"brand": "AMD", "model": "RX 9060 XT", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "8 / 16 GB", "score": 16400, "tier": "T3 入門 2K", "resolution": "1080p 極致 / 入門 2K", "tracked": True},
    {"brand": "AMD", "model": "RX 7650 GRE", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "8 GB", "score": 11150, "tier": "T4 入門 1080p", "resolution": "1080p 甜品級平價卡", "tracked": False},
    {"brand": "AMD", "model": "RX 7600", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "8 GB", "score": 10800, "tier": "T4 入門 1080p", "resolution": "1080p 主流網遊", "tracked": False},
]
