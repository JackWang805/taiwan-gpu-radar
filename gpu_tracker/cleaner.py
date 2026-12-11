"""資料清洗與歸一化模組（對應專題計畫書第二節）。

核心職責：
1. 統一各通路品名格式，嚴格切分核心晶片（避免 RTX 5060 Ti 混入 RTX 5060 等）。
2. 提取品牌、散熱器系列與 VRAM，產生嚴格一致的 SKU 識別鍵（sku_key）。
3. 分離「單卡零售價」與「限組裝搭機價、福利品、二手品」。
4. 遇到異常高低價時加上異常稽核標記與原因，保留原始網址供人工回查，不直接盲目刪除。
"""

from __future__ import annotations

import re
from typing import Optional

from .config import BENCHMARK_SCORES, PRICE_SANITY_BOUNDS, TARGET_CHIPS

# 品牌對應表（順序重要：子品牌需優先比對；無字界限制以支援中英混排）
BRAND_PATTERNS: list[tuple[str, str]] = [
    (r"(?:ASUS|ROG|TUF)|華碩", "ASUS"),
    (r"(?:MSI)|微星", "MSI"),
    (r"(?:GIGABYTE|AORUS)|技嘉", "GIGABYTE"),
    (r"(?:ZOTAC)|索泰", "ZOTAC"),
    (r"(?:PNY)|必恩威", "PNY"),
    (r"(?:INNO3D)|映眾", "INNO3D"),
    (r"(?:GALAX)|影馳", "GALAX"),
    (r"(?:PALIT)|同德", "PALIT"),
    (r"(?:GAINWARD)|耕宇", "GAINWARD"),
    (r"(?:COLORFUL)|七彩虹", "COLORFUL"),
    (r"(?:LEADTEK|WinFast)|麗臺", "LEADTEK"),
]

# 台灣通路標題省略品牌時，可由獨家散熱系列名稱精準反推板卡廠
SERIES_TO_BRAND: dict[str, str] = {
    "ROG ASTRAL LC": "ASUS",
    "ROG ASTRAL": "ASUS",
    "ROG STRIX": "ASUS",
    "TUF GAMING": "ASUS",
    "PRIME": "ASUS",
    "DUAL": "ASUS",
    "SUPRIM LIQUID": "MSI",
    "SUPRIM": "MSI",
    "VANGUARD": "MSI",
    "GAMING TRIO": "MSI",
    "INSPIRE": "MSI",
    "VENTUS 3X": "MSI",
    "VENTUS 2X": "MSI",
    "VENTUS": "MSI",
    "SHADOW 3X": "MSI",
    "SHADOW 2X": "MSI",
    "SHADOW": "MSI",
    "AORUS XTREME WATERFORCE": "GIGABYTE",
    "AORUS MASTER": "GIGABYTE",
    "AORUS ELITE": "GIGABYTE",
    "AERO": "GIGABYTE",
    "EAGLE": "GIGABYTE",
    "WINDFORCE": "GIGABYTE",
    "GAMING OC": "GIGABYTE",
    "AMP EXTREME": "ZOTAC",
    "AMP": "ZOTAC",
    "APOCALYPSE": "ZOTAC",
    "SOLID": "ZOTAC",
    "TWIN EDGE": "ZOTAC",
    "SOLO": "ZOTAC",
    "ICHILL": "INNO3D",
    "TWIN X2": "INNO3D",
    "X3": "INNO3D",
    "HURRICANE": "LEADTEK",
    "AORUS INFINITY": "GIGABYTE",
}

# 常見板卡廠系列名稱（長名稱與品牌專用型號放前面優先比對；泛用 GAMING 放後面避免誤搶 ZOTAC Twin Edge / SOLO）
SERIES_PATTERNS: list[tuple[str, str]] = [
    (r"ROG[\s\-_]*ASTRAL[\s\-_]*LC", "ROG ASTRAL LC"),
    (r"ROG[\s\-_]*ASTRAL", "ROG ASTRAL"),
    (r"ROG[\s\-_]*STRIX", "ROG STRIX"),
    (r"TUF[\s\-_]*GAMING|\bTUF\b", "TUF GAMING"),
    (r"\bPRIME\b", "PRIME"),
    (r"\bDUAL\b", "DUAL"),
    (r"SUPRIM[\s\-_]*LIQUID", "SUPRIM LIQUID"),
    (r"\bSUPRIM\b", "SUPRIM"),
    (r"\bVANGUARD\b", "VANGUARD"),
    (r"GAMING[\s\-_]*TRIO", "GAMING TRIO"),
    (r"\bINSPIRE[\s\-_]*3X\b|\bINSPIRE\b", "INSPIRE"),
    (r"VENTUS[\s\-_]*3X", "VENTUS 3X"),
    (r"VENTUS[\s\-_]*2X", "VENTUS 2X"),
    (r"\bVENTUS\b", "VENTUS"),
    (r"\bSHADOW[\s\-_]*3X\b", "SHADOW 3X"),
    (r"\bSHADOW[\s\-_]*2X\b|\bSHADOW\b", "SHADOW"),
    (r"AORUS[\s\-_]*XTREME[\s\-_]*WATERFORCE|AORUS.*WATERFORCE", "AORUS XTREME WATERFORCE"),
    (r"AORUS[\s\-_]*MASTER|AORUS.*MASTER", "AORUS MASTER"),
    (r"AORUS[\s\-_]*ELITE|AORUS.*ELITE", "AORUS ELITE"),
    (r"AORUS.*INFINITY", "AORUS INFINITY"),
    (r"\bAERO\b", "AERO"),
    (r"\bEAGLE(?:[\s\-_]*OC)?\b|\bEAGLE", "EAGLE"),
    (r"WINDFORCE[\s\-_]*SFF|WINDFORCE[\s\-_]*MAX|WINDFORCE", "WINDFORCE"),
    (r"AMP[\s\-_]*EXTREME[\s\-_]*INFINITY|AMP[\s\-_]*EXTREME", "AMP EXTREME"),
    (r"\bAMP\b", "AMP"),
    (r"天啟", "APOCALYPSE"),
    (r"\bSOLID\b", "SOLID"),
    (r"TWIN[\s\-_]*EDGE", "TWIN EDGE"),
    (r"\bSOLO\b", "SOLO"),
    (r"EPIC[\s\-_]*X", "EPIC-X"),
    (r"\bXLR8\b", "XLR8"),
    (r"\bVERTO\b", "VERTO"),
    (r"ICHILL[\s\-_]*X3|ICHILL", "ICHILL"),
    (r"TWIN[\s\-_]*X2|\bX2\b", "TWIN X2"),
    (r"\bX3\b", "X3"),
    (r"\bHURRICANE\b", "HURRICANE"),
    (r"GAMEROCK", "GAMEROCK"),
    (r"GAMINGPRO", "GAMINGPRO"),
    (r"INFINITY[\s\-_]*3|INFINITY[\s\-_]*2", "INFINITY"),
    (r"GAMING[\s\-_]*OC|\bGAMING\b", "GAMING"),
]

# 非獨立顯示卡（整機、筆電、周邊配件）過濾關鍵字
NON_GPU_KEYWORDS = re.compile(
    r"筆電|筆記型|電競主機|套裝主機|桌上型電腦|品牌電腦|準系統|"
    r"水冷頭|冷頭|轉接線|延長線|支架|顯卡架|外接盒|外接式顯示卡|外接顯卡|AI\s*BOX|散熱膏|導熱墊|保護貼|"
    r"處理器|工作站|Win11|Windows\s*11|Altos|Zephyrus|NBLM|NBLO|\b\d+TB\b|290HX|386H|9955H|"
    r"\bLaptop\b|\bNotebook\b|\bDesktop\b|\bPC\s*主機\b",
    re.IGNORECASE,
)

# 銷售型態分類關鍵字（注意：原價屋「↓任搭188↓」屬選配折價而非限組裝，不列入 bundle_only）
USED_KEYWORDS = re.compile(r"二手|礦卡|拆機卡|良品|9成新|九成新|過保|中古", re.IGNORECASE)
REFURBISHED_KEYWORDS = re.compile(r"福利品|展示品|拆封品|整新品|盒損", re.IGNORECASE)
BUNDLE_KEYWORDS = re.compile(
    r"限組裝|限搭機|搭機價|大禮包|組合包|限搭|需搭|限購組裝|組裝價|合購|搭主機|套組|金牌電源|銅牌電源|電源供應器|"
    r"(?:顯示卡|顯卡)\s*\+|\+\s*(?:主機板|電源|機殼|水冷|螢幕|XPG|威剛|海韻|振華|全漢|酷碼|君主)",
    re.IGNORECASE,
)
OUT_OF_STOCK_KEYWORDS = re.compile(
    r"缺貨|補貨中|售完|完售|暫無庫存|無貨|預購|停產|已售罄",
    re.IGNORECASE,
)

# 嚴格晶片正規表達式：必須包含 RTX（避免 AMD RX 卡價格如 $15090 誤匹配 5090）並明確捕捉 Ti / SUPER / D 後綴
CHIP_REGEX = re.compile(
    r"(?<![A-Za-z0-9])RTX[\s\-_]*(5060|5070|5080|5090)(?:[\s\-_]*(Ti\s*SUPER|Ti|SUPER|D))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

VRAM_REGEX = re.compile(r"(?<![A-Za-z0-9])(8|12|16|24|32)\s*(?:GB|GD|G)(?![A-Za-z0-9])", re.IGNORECASE)


def is_standalone_gpu_product(title: str) -> bool:
    """判斷商品標題是否為獨立顯示卡（過濾筆電、整機與水冷頭等配件）。"""
    if not title or NON_GPU_KEYWORDS.search(title):
        return False
    return bool(CHIP_REGEX.search(title))


def extract_chip(title: str) -> Optional[str]:
    """嚴格提取 GPU 晶片名稱。

    範例：
    - '華碩 PRIME-RTX5060-O8G' -> 'RTX 5060'
    - '微星 RTX 5060 Ti 16G VENTUS 2X' -> 'RTX 5060 Ti'（不會誤歸為 RTX 5060）
    - '技嘉 RTX5090D GAMING OC 32G' -> 'RTX 5090D'（不會誤歸為 RTX 5090）
    """
    match = CHIP_REGEX.search(title)
    if not match:
        return None
    base = match.group(1)
    suffix = match.group(2)
    if suffix:
        norm_suffix = re.sub(r"\s+", " ", suffix.strip()).upper()
        if norm_suffix == "TI":
            return f"RTX {base} Ti"
        if norm_suffix == "TI SUPER":
            return f"RTX {base} Ti SUPER"
        if norm_suffix == "D":
            return f"RTX {base}D"
        return f"RTX {base} {norm_suffix}"
    return f"RTX {base}"


def extract_brand(title: str, series: str = "") -> str:
    for pattern, brand in BRAND_PATTERNS:
        if re.search(pattern, title, re.IGNORECASE):
            return brand
    if series in SERIES_TO_BRAND:
        return SERIES_TO_BRAND[series]
    base_series = re.sub(r"\s+OC$", "", series).strip()
    if base_series in SERIES_TO_BRAND:
        return SERIES_TO_BRAND[base_series]
    return "OTHER"


def extract_series(title: str) -> str:
    series = "STANDARD"
    for pattern, name in SERIES_PATTERNS:
        if re.search(pattern, title, re.IGNORECASE):
            series = name
            break

    # 偵測是否為 OC 版（支援中英混排如 '2X OC顯示卡'、'EAGLEOC' 或 'PRIME-RTX5070-O12G'）
    has_oc = bool(re.search(r"(?<![A-Z0-9])OC(?![A-Z0-9])|OC\b|-O(?:8|12|16|24|32)G\b", title, re.IGNORECASE))
    if has_oc and not series.endswith(" OC"):
        series = f"{series} OC"
    return series


def extract_vram_gb(title: str, chip: Optional[str]) -> Optional[int]:
    # 先比對常見型號尾碼如 O12G / -8GD / 16G / 32GB
    m_code = re.search(r"(?:O|-)(8|12|16|24|32)(?:GB|GD|G)\b", title, re.IGNORECASE)
    if m_code:
        return int(m_code.group(1))
    m_std = VRAM_REGEX.search(title)
    if m_std:
        return int(m_std.group(1))
    if chip and chip in BENCHMARK_SCORES:
        return int(BENCHMARK_SCORES[chip]["vram_gb"])
    return None


def classify_sale_type(title: str) -> str:
    if USED_KEYWORDS.search(title):
        return "used"
    if REFURBISHED_KEYWORDS.search(title):
        return "refurbished"
    if BUNDLE_KEYWORDS.search(title):
        return "bundle_only"
    return "retail_single"


def classify_stock_status(title: str, sale_type: str, explicit_stock: Optional[str] = None) -> str:
    if sale_type == "bundle_only":
        return "bundle_only"
    if explicit_stock in ("in_stock", "out_of_stock", "bundle_only"):
        return explicit_stock
    if OUT_OF_STOCK_KEYWORDS.search(title):
        return "out_of_stock"
    return "in_stock"


def build_sku_key(brand: str, chip: str, series: str, vram_gb: Optional[int]) -> str:
    """建立跨通路嚴格一致的 SKU 鍵值，確保歷史比對僅限「同品牌、同系列型號」。"""
    vram_part = f"{vram_gb}GB" if vram_gb else "UNK"
    return f"{brand} {chip} {series} {vram_part}"


def detect_price_anomaly(chip: Optional[str], price_twd: int, sale_type: str) -> tuple[int, str]:
    """檢查報價是否異常偏高或偏低。回傳 (anomaly_flag, reason)，不直接刪除資料。"""
    if price_twd <= 0:
        return 1, "報價小於或等於 0，需回查原始網頁"
    if sale_type != "retail_single":
        return 0, ""
    if chip in PRICE_SANITY_BOUNDS:
        low, high = PRICE_SANITY_BOUNDS[chip]
        if price_twd < low:
            return 1, f"異常低價（低於 {chip} 參考下限 NT${low:,}，疑標錯價或配件誤抓）"
        if price_twd > high:
            return 1, f"異常高價（高於 {chip} 參考上限 NT${high:,}，疑黃牛溢價或搭售組合）"
    return 0, ""


def clean_quote_record(
    quote_date: str,
    store: str,
    raw_title: str,
    price_twd: int,
    stock_status: Optional[str] = None,
    source_url: str = "",
    data_source: str = "live",
    target_chips_only: bool = True,
) -> Optional[dict]:
    """將單筆原始報價清洗並歸一化為標準字典；若非目標顯卡則回傳 None。"""
    if not is_standalone_gpu_product(raw_title):
        return None

    chip = extract_chip(raw_title)
    if not chip:
        return None
    if target_chips_only and chip not in TARGET_CHIPS:
        return None

    # 搭售組合包若以 '+' 串接主機板/電源/螢幕，先去掉開頭【顯卡+主機板】等前綴標籤再以 '+' 切分，僅取顯卡主體
    no_prefix = re.sub(r"^(?:【[^】]*】|\[[^\]]*\])\s*", "", raw_title.strip())
    gpu_title = no_prefix.split("+", 1)[0].strip() if "+" in no_prefix else no_prefix
    series = extract_series(gpu_title)
    brand = extract_brand(gpu_title, series=series)
    vram_gb = extract_vram_gb(gpu_title, chip)
    sale_type = classify_sale_type(raw_title)
    norm_stock = classify_stock_status(raw_title, sale_type, stock_status)
    sku_key = build_sku_key(brand, chip, series, vram_gb)
    anomaly_flag, anomaly_reason = detect_price_anomaly(chip, int(price_twd), sale_type)

    return {
        "quote_date": quote_date,
        "store": store,
        "raw_title": raw_title.strip(),
        "brand": brand,
        "chip": chip,
        "series": series,
        "vram_gb": vram_gb,
        "sku_key": sku_key,
        "price_twd": int(price_twd),
        "sale_type": sale_type,
        "stock_status": norm_stock,
        "anomaly_flag": anomaly_flag,
        "anomaly_reason": anomaly_reason,
        "source_url": source_url,
        "data_source": data_source,
    }
