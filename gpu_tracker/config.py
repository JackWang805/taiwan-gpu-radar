"""系統設定與常數定義。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "gpu_prices.db"

# 鎖定 NVIDIA RTX 5060 ～ 5090 全系列（含已上市之 Ti 與預留支援之 Ti SUPER 型號）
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
]

# PChome 搜尋關鍵字（涵蓋主型號即可一併搜出對應之 Ti / Ti SUPER 商品）
PCHOME_SEARCH_QUERIES = [
    "RTX 5060",
    "RTX 5060 Ti",
    "RTX 5070",
    "RTX 5070 Ti",
    "RTX 5080",
    "RTX 5090",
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
}

# 各晶片合理單卡市價範圍（用於異常高低價標記，標記後供回查原始網頁，不盲目刪除）
PRICE_SANITY_BOUNDS = {
    "RTX 5060": (8000, 24000),
    "RTX 5060 Ti": (11000, 35000),
    "RTX 5060 Ti SUPER": (13000, 38000),
    "RTX 5070": (15000, 42000),
    "RTX 5070 Ti": (22000, 58000),
    "RTX 5070 Ti SUPER": (25000, 62000),
    "RTX 5080": (28000, 72000),
    "RTX 5080 Ti": (36000, 88000),
    "RTX 5080 Ti SUPER": (38000, 92000),
    "RTX 5090": (58000, 135000),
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
    {"brand": "AMD", "model": "RX 9070 XT", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "16 GB", "score": 29800, "tier": "T2 高階 2K/4K", "resolution": "2K 極致 / 4K 暢玩", "tracked": False},
    {"brand": "AMD", "model": "RX 7900 XT", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "20 GB", "score": 27500, "tier": "T2 高階 2K/4K", "resolution": "2K 極致 / 4K 入門", "tracked": False},
    {"brand": "AMD", "model": "RX 9070 GRE", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "12 GB", "score": 21300, "tier": "T3 主力 2K", "resolution": "2K 高畫質對標 RTX 5070", "tracked": False},
    {"brand": "AMD", "model": "RX 9070", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "16 GB", "score": 21000, "tier": "T3 主力 2K", "resolution": "2K 大顯存主力卡", "tracked": False},
    {"brand": "AMD", "model": "RX 7800 XT", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "16 GB", "score": 20200, "tier": "T3 主力 2K", "resolution": "2K 高畫質經典卡", "tracked": False},
    {"brand": "AMD", "model": "RX 7700 XT", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "12 GB", "score": 17200, "tier": "T3 入門 2K", "resolution": "1080p 高幀率 / 入門 2K", "tracked": False},
    {"brand": "AMD", "model": "RX 9060 XT", "gen": "最新世代 (RTX 50 / RX 9000)", "vram": "8 / 16 GB", "score": 16400, "tier": "T3 入門 2K", "resolution": "1080p 極致 / 入門 2K", "tracked": False},
    {"brand": "AMD", "model": "RX 7650 GRE", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "8 GB", "score": 11150, "tier": "T4 入門 1080p", "resolution": "1080p 甜品級平價卡", "tracked": False},
    {"brand": "AMD", "model": "RX 7600", "gen": "前代對照 (RTX 40 / RX 7000)", "vram": "8 GB", "score": 10800, "tier": "T4 入門 1080p", "resolution": "1080p 主流網遊", "tracked": False},
]
