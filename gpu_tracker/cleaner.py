"""資料清洗與歸一化模組（支援 NVIDIA RTX 50 + AMD RX 9000 跨陣營與硬體規格自動萃取）。

核心職責：
1. 統一各通路品名格式，嚴格切分核心晶片（支援 RTX 5060～5090 與 RX 9060～9070，避免 Ti/SUPER/XT/GRE 混淆）。
2. 提取品牌、散熱器系列、VRAM、卡長 (cm)、散熱型態與保固年限，產生嚴格一致的 SKU 識別鍵（sku_key）。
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
    # AMD 陣營主要板卡廠
    (r"(?:SAPPHIRE)|藍寶石", "SAPPHIRE"),
    (r"(?:POWERCOLOR)|撼訊", "POWERCOLOR"),
    (r"(?:ASROCK)|華擎", "ASROCK"),
    (r"(?:XFX)|訊景", "XFX"),
    (r"(?:ACER|PREDATOR)|宏碁", "ACER"),
    (r"(?:VASTARMOR)|瀚鎧", "VASTARMOR"),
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
    "AORUS INFINITY": "GIGABYTE",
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
    # AMD 陣營獨家系列反推
    "NITRO+": "SAPPHIRE",
    "PURE": "SAPPHIRE",
    "PULSE": "SAPPHIRE",
    "RED DEVIL": "POWERCOLOR",
    "HELLHOUND": "POWERCOLOR",
    "REAPER": "POWERCOLOR",
    "FIGHTER": "POWERCOLOR",
    "TAICHI": "ASROCK",
    "STEEL LEGEND": "ASROCK",
    "CHALLENGER": "ASROCK",
    "PHANTOM GAMING": "ASROCK",
    "MERC": "XFX",
    "QUICKSILVER": "XFX",
    "SWIFT": "XFX",
    "PREDATOR BIFROST": "ACER",
    "SUPER ALLOY": "VASTARMOR",
    "ALLOY": "VASTARMOR",
}

# 常見板卡廠系列名稱（長名稱與品牌專用型號放前面優先比對；泛用 GAMING 放後面）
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
    # AMD 專屬系列
    (r"NITRO\s*\+|氮動", "NITRO+"),
    (r"\bPURE\b|極地", "PURE"),
    (r"\bPULSE\b|脈動", "PULSE"),
    (r"RED[\s\-_]*DEVIL|紅魔", "RED DEVIL"),
    (r"HELLHOUND|暗黑犬|雪白犬", "HELLHOUND"),
    (r"\bREAPER\b|死神", "REAPER"),
    (r"\bFIGHTER\b|競技", "FIGHTER"),
    (r"\bTAICHI\b|太極", "TAICHI"),
    (r"STEEL[\s\-_]*LEGEND|鋼鐵傳奇", "STEEL LEGEND"),
    (r"\bCHALLENGER\b|挑戰者", "CHALLENGER"),
    (r"PHANTOM[\s\-_]*GAMING", "PHANTOM GAMING"),
    (r"\bMERC\b", "MERC"),
    (r"\bQUICKSILVER\b", "QUICKSILVER"),
    (r"\bSWIFT\b", "SWIFT"),
    (r"PREDATOR[\s\-_]*BIFROST|BIFROST", "PREDATOR BIFROST"),
    (r"SUPER[\s\-_]*ALLOY|超合金", "SUPER ALLOY"),
    (r"\bALLOY\b|合金", "ALLOY"),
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

# 嚴格晶片正規表達式：
# - NVIDIA: RTX 5060/5070/5080/5090 (+ Ti SUPER / Ti / SUPER / D)
# - AMD: RX 9060/9070 (+ XT / GRE / XTX)
NVIDIA_CHIP_REGEX = re.compile(
    r"(?<![A-Za-z0-9])RTX[\s\-_]*(5060|5070|5080|5090)(?:[\s\-_]*(Ti\s*SUPER|Ti|SUPER|D))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
AMD_CHIP_REGEX = re.compile(
    r"(?<![A-Za-z0-9])RX[\s\-_]*(9060|9070)(?:[\s\-_]*(XTX|XT|GRE))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

VRAM_REGEX = re.compile(r"(?<![A-Za-z0-9])(8|12|16|24|32)\s*(?:GB|GD|G)(?![A-Za-z0-9])", re.IGNORECASE)

# 硬體裝機規格萃取（卡長 cm / mm、散熱風扇、保固年限、白色外觀）
LENGTH_CM_REGEX = re.compile(r"(\d{2}(?:\.\d{1,2})?)\s*cm", re.IGNORECASE)
LENGTH_MM_REGEX = re.compile(r"(\d{3})\s*mm", re.IGNORECASE)
WARRANTY_ZH_MAP = {"三": 3, "四": 4, "五": 5, "六": 6, "3": 3, "4": 4, "5": 5, "6": 6}
WARRANTY_REGEX = re.compile(
    r"(?:註|註冊|保固|延長|登錄)?\s*([三四五六3456])\s*年(?:保|保固)?",
    re.IGNORECASE,
)
WHITE_CARD_REGEX = re.compile(
    r"白色|白化|雪白|極地|\bWHITE\b|\bICE\b|\bAERO\b|\bSNOW\b|STEEL[\s\-_]*LEGEND|\bPURE\b",
    re.IGNORECASE,
)


def is_standalone_gpu_product(title: str) -> bool:
    """判斷商品標題是否為獨立顯示卡（過濾筆電、整機與水冷頭等配件）。"""
    if not title or NON_GPU_KEYWORDS.search(title):
        return False
    return bool(NVIDIA_CHIP_REGEX.search(title) or AMD_CHIP_REGEX.search(title))


def extract_chip(title: str) -> Optional[str]:
    """嚴格提取 GPU 晶片名稱（支援 NVIDIA RTX 50 系列與 AMD RX 9000 系列）。

    範例：
    - '華碩 PRIME-RTX5060-O8G' -> 'RTX 5060'
    - '微星 RTX 5060 Ti 16G VENTUS 2X' -> 'RTX 5060 Ti'
    - '技嘉 RTX5090D GAMING OC 32G' -> 'RTX 5090D'
    - '藍寶石 PULSE RX 9070 XT 16G' -> 'RX 9070 XT'
    """
    m_nv = NVIDIA_CHIP_REGEX.search(title)
    if m_nv:
        base = m_nv.group(1)
        suffix = m_nv.group(2)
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

    m_amd = AMD_CHIP_REGEX.search(title)
    if m_amd:
        base = m_amd.group(1)
        suffix = m_amd.group(2)
        if suffix:
            norm_suffix = suffix.strip().upper()
            return f"RX {base} {norm_suffix}"
        return f"RX {base}"

    return None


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


def extract_card_length_cm(title: str) -> Optional[float]:
    """從商品標題萃取顯示卡長度（公分），合理區間 14.0 ~ 42.0 cm。"""
    if not title:
        return None
    m_cm = LENGTH_CM_REGEX.search(title)
    if m_cm:
        val = float(m_cm.group(1))
        if 14.0 <= val <= 42.0:
            return round(val, 1)
    m_mm = LENGTH_MM_REGEX.search(title)
    if m_mm:
        val_cm = float(m_mm.group(1)) / 10.0
        if 14.0 <= val_cm <= 42.0:
            return round(val_cm, 1)
    return None


def extract_cooling_type(title: str) -> str:
    """萃取散熱器型態：水冷 / 三風扇 / 雙風扇 / 單風扇（無資訊則回傳空字串）。"""
    if not title:
        return ""
    if re.search(r"水冷|LIQUID|WATERFORCE|\bLC\b|AIO", title, re.IGNORECASE):
        return "水冷"
    if re.search(r"三風扇|3風扇|TRIPLE[\s\-]*FAN|\b3X\b|TRIO", title, re.IGNORECASE):
        return "三風扇"
    if re.search(r"雙風扇|2風扇|DUAL[\s\-]*FAN|\b2X\b|TWIN[\s\-]*(?:EDGE|X2)", title, re.IGNORECASE):
        return "雙風扇"
    if re.search(r"單風扇|1風扇|\bSOLO\b|SINGLE[\s\-]*FAN|ITX", title, re.IGNORECASE):
        return "單風扇"
    return ""


def extract_warranty_years(title: str) -> Optional[int]:
    """萃取通路標註之最高保固年限（例如「註五年」「四年保」-> 5 / 4）。"""
    if not title:
        return None
    matches = WARRANTY_REGEX.findall(title)
    if not matches:
        return None
    years = [WARRANTY_ZH_MAP[m] for m in matches if m in WARRANTY_ZH_MAP]
    return max(years) if years else None


def is_white_edition(title: str) -> bool:
    """判斷是否為白色系外觀顯卡。"""
    return bool(title and WHITE_CARD_REGEX.search(title))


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
    if explicit_stock in ("out_of_stock", "bundle_only"):
        return explicit_stock
    if OUT_OF_STOCK_KEYWORDS.search(title):
        return "out_of_stock"
    if explicit_stock == "in_stock":
        return "in_stock"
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
    image_url: str = "",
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
    length_cm = extract_card_length_cm(gpu_title)
    cooling_type = extract_cooling_type(gpu_title)
    warranty_years = extract_warranty_years(gpu_title)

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
        "image_url": image_url or "",
        "length_cm": length_cm,
        "cooling_type": cooling_type,
        "warranty_years": warranty_years,
        "data_source": data_source,
    }
