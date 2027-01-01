"""量化指標計算引擎（支援 NVIDIA + AMD 跨陣營、VRAM 分級 CPP、AI 顯存成本、硬體規格彙整與降價/解禁事件偵測）。

核心邏輯：
1. PDR (%) = [(當日有效中位價 - 過去 60 日均價) / 過去 60 日均價] * 100%
   - 每日先取各通路有效單卡報價的中位數，確保分子分母口徑完全一致。
   - 60 日內有效紀錄未滿 45 天 -> ⚪ 資料不足（但資料庫已累積 >= 45 天時會以最近 60 個交易日回補）。
2. CPP (元/分) = 目前通路有效最低價 (NT$) / 3DMark Time Spy 圖形項目跑分
   - 同級比較基準：以 `peer_group` 分組（同晶片若存在多種 VRAM 如 5060 Ti 8GB vs 16GB，自動切分為獨立同級距），避免高容量顯存版本被低容量版本拉低基準而永遠無法亮綠燈。
3. AI 顯存成本 (NT$/GB) = 目前通路有效最低價 (NT$) / VRAM (GB)，供本地端 AI / LLM 玩家評估。
4. 綜合採購建議燈號：🟢 推薦入手 / 🟡 中立觀望（含缺貨與僅限組裝處理） / 🔴 建議緩買 / ⚪ 資料不足。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .cleaner import (
    extract_card_length_cm,
    extract_cooling_type,
    extract_warranty_years,
    is_white_edition,
)
from .config import (
    CHIP_CONSUMER_SPECS,
    CHIP_VENDOR,
    DEFAULT_BUY_THRESHOLD_PCT,
    DEFAULT_PDR_WINDOW_DAYS,
    DEFAULT_WAIT_THRESHOLD_PCT,
    MIN_VALID_DAYS_FOR_SIGNAL,
    RECOMMENDED_PSU_W,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_INSUFFICIENT,
    SIGNAL_META,
    SIGNAL_WAIT,
    TARGET_CHIPS,
    estimate_gta6_fps,
)

BRAND_ZH_MAP = {
    "ASUS": "華碩 ASUS",
    "MSI": "微星 MSI",
    "GIGABYTE": "技嘉 GIGABYTE",
    "ZOTAC": "索泰 ZOTAC",
    "PNY": "必恩威 PNY",
    "INNO3D": "映眾 INNO3D",
    "GALAX": "影馳 GALAX",
    "PALIT": "同德 PALIT",
    "GAINWARD": "耕宇 GAINWARD",
    "COLORFUL": "七彩虹 COLORFUL",
    "LEADTEK": "麗臺 LEADTEK",
    "SAPPHIRE": "藍寶石 SAPPHIRE",
    "POWERCOLOR": "撼訊 PowerColor",
    "ASROCK": "華擎 ASRock",
    "XFX": "訊景 XFX",
    "ACER": "宏碁 Acer",
    "VASTARMOR": "瀚鎧 VASTARMOR",
    "OTHER": "其他品牌",
}


def format_friendly_sku_name(brand: str, chip: str, series: str, vram_gb: Optional[int]) -> str:
    """將工程用 SKU 鍵值轉換為一般消費者易讀的品牌與型號名稱。"""
    brand_zh = BRAND_ZH_MAP.get(brand, brand)
    if series == "STANDARD":
        series_zh = "標準版"
    elif series == "STANDARD OC":
        series_zh = "OC 超頻版"
    else:
        series_zh = series
    vram_str = f" ({int(vram_gb)}GB)" if vram_gb else ""
    return f"{brand_zh}｜{chip} {series_zh}{vram_str}"


def assign_peer_groups(df: pd.DataFrame) -> pd.Series:
    """為每列分配 CPP 同級距分組：若同一晶片有多種 VRAM 版本（如 5060 Ti 8GB vs 16GB），自動依 VRAM 切分。"""
    if df.empty:
        return pd.Series(dtype=str)
    vram_counts = df.dropna(subset=["vram_gb"]).groupby("chip")["vram_gb"].nunique().to_dict()

    def _mk(row) -> str:
        chip = str(row["chip"])
        vram = row["vram_gb"]
        if vram_counts.get(chip, 0) > 1 and pd.notna(vram):
            return f"{chip} ({int(vram)}GB)"
        return chip

    return df.apply(_mk, axis=1)


def _first_non_empty(series: pd.Series) -> str:
    if series is None or series.empty:
        return ""
    for val in series:
        s = str(val or "").strip()
        if s and s.lower() != "nan":
            return s
    return ""


def _is_multi_combo_title(title: str) -> bool:
    t = str(title or "")
    return any(k in t for k in ("+", "＋", "組合包", "主機板", "電源", "PSU", "螢幕", "套裝"))


def _pick_best_image_url(df: pd.DataFrame) -> str:
    """從報價列挑選最佳商品圖：優先單卡非組合包品名、再依最新日期排序。"""
    if df is None or df.empty or "image_url" not in df.columns:
        return ""
    valid = df[df["image_url"].fillna("").astype(str).str.strip().ne("")].copy()
    if valid.empty:
        return ""
    valid["_is_combo_img"] = valid["raw_title"].astype(str).map(_is_multi_combo_title)
    valid = valid.sort_values(["_is_combo_img", "quote_date"], ascending=[True, False])
    return _first_non_empty(valid["image_url"])


def _resolve_sku_specs(grp: pd.DataFrame) -> dict:
    """從該 SKU 的所有報價列（優先較新日期與具規格欄位者）彙整商品圖、卡長、散熱型態、保固與白色標籤。"""
    ordered = grp.sort_values("quote_date", ascending=False)
    titles = ordered["raw_title"].astype(str).tolist()

    image_url = _pick_best_image_url(ordered)

    length_cm: Optional[float] = None
    if "length_cm" in ordered.columns:
        valid_len = ordered["length_cm"].dropna()
        if not valid_len.empty:
            length_cm = round(float(valid_len.iloc[0]), 1)
    if length_cm is None:
        for t in titles:
            parsed = extract_card_length_cm(t)
            if parsed is not None:
                length_cm = parsed
                break

    cooling_type = _first_non_empty(ordered["cooling_type"]) if "cooling_type" in ordered.columns else ""
    if not cooling_type:
        for t in titles:
            parsed = extract_cooling_type(t)
            if parsed:
                cooling_type = parsed
                break

    warranty_years: Optional[int] = None
    if "warranty_years" in ordered.columns:
        valid_w = ordered["warranty_years"].dropna()
        if not valid_w.empty:
            warranty_years = int(valid_w.max())
    if warranty_years is None:
        w_vals = [w for t in titles if (w := extract_warranty_years(t)) is not None]
        if w_vals:
            warranty_years = max(w_vals)

    is_white = any(is_white_edition(t) for t in titles)

    return {
        "image_url": image_url,
        "length_cm": length_cm,
        "cooling_type": cooling_type,
        "warranty_years": warranty_years,
        "is_white": is_white,
    }


@dataclass
class SKUEvaluation:
    sku_key: str
    chip: str
    brand: str
    series: str
    vram_gb: Optional[int]
    as_of_date: str
    today_median_price: Optional[float]
    today_min_price: Optional[int]
    best_store: str
    ma60_price: Optional[float]
    pdr_pct: Optional[float]
    valid_days_60d: int
    benchmark_score: Optional[float]
    cpp: Optional[float]
    peer_cpp_median: Optional[float]
    has_retail_in_stock: bool
    signal: str
    signal_emoji: str
    advice: str
    missing_reason: str = ""


def filter_valid_retail_quotes(quotes_df: pd.DataFrame) -> pd.DataFrame:
    """只保留全新單卡零售且無異常標記的報價，供 PDR / CPP 核心運算使用。"""
    if quotes_df.empty:
        return quotes_df.copy()
    mask = (quotes_df["sale_type"] == "retail_single") & (quotes_df["anomaly_flag"] == 0)
    return quotes_df.loc[mask].copy()


def build_daily_sku_series(
    quotes_df: pd.DataFrame,
    sku_key: str,
    window_days: int = DEFAULT_PDR_WINDOW_DAYS,
) -> pd.DataFrame:
    """為單一 SKU 建立逐日價格序列（含每日有效中位價、每日最低價、60 日滾動均價與 PDR）。"""
    valid = filter_valid_retail_quotes(quotes_df)
    sub = valid[valid["sku_key"] == sku_key].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=[
                "quote_date",
                "daily_median",
                "daily_min",
                "daily_max",
                "store_count",
                "has_in_stock",
                "ma60",
                "valid_days_60d",
                "pdr_pct",
            ]
        )

    sub["quote_dt"] = pd.to_datetime(sub["quote_date"])
    grouped = (
        sub.groupby("quote_dt", as_index=False)
        .agg(
            daily_median=("price_twd", "median"),
            daily_min=("price_twd", "min"),
            daily_max=("price_twd", "max"),
            store_count=("store", "nunique"),
            has_in_stock=("stock_status", lambda s: bool((s == "in_stock").any())),
        )
        .sort_values("quote_dt")
        .reset_index(drop=True)
    )

    indexed = grouped.set_index("quote_dt")
    roll = indexed["daily_median"].rolling(f"{window_days}D", min_periods=1)
    grouped["ma60"] = roll.mean().values
    grouped["valid_days_60d"] = roll.count().astype(int).values
    grouped["pdr_pct"] = ((grouped["daily_median"] - grouped["ma60"]) / grouped["ma60"]) * 100.0
    grouped["quote_date"] = grouped["quote_dt"].dt.strftime("%Y-%m-%d")
    return grouped.drop(columns=["quote_dt"])


def build_store_daily_series(quotes_df: pd.DataFrame, sku_key: str) -> pd.DataFrame:
    """為單一 SKU 建立各通路（原價屋 / 欣亞數位 / PChome 24h）獨立逐日最低報價序列，供分線比價圖使用。"""
    valid = filter_valid_retail_quotes(quotes_df)
    sub = valid[valid["sku_key"] == sku_key].copy()
    if sub.empty:
        return pd.DataFrame(columns=["quote_date", "store", "price_twd"])
    grouped = (
        sub.groupby(["quote_date", "store"], as_index=False)
        .agg(price_twd=("price_twd", "min"))
        .sort_values(["store", "quote_date"])
        .reset_index(drop=True)
    )
    return grouped


def build_chip_floor_series(
    quotes_df: pd.DataFrame,
    chip: str,
    vram_gb: Optional[int] = None,
) -> pd.DataFrame:
    """建立「同晶片（可指定 VRAM）不限品牌每日最低單卡入手門檻線」（類 PCPartPicker Parametric Floor）。"""
    valid = filter_valid_retail_quotes(quotes_df)
    if valid.empty:
        return pd.DataFrame(columns=["quote_date", "floor_price", "median_price", "cheapest_sku", "cheapest_store"])
    sub = valid[valid["chip"] == chip].copy()
    if vram_gb is not None:
        sub = sub[sub["vram_gb"] == int(vram_gb)]
    if sub.empty:
        return pd.DataFrame(columns=["quote_date", "floor_price", "median_price", "cheapest_sku", "cheapest_store"])

    # 優先看有現貨，若當日全無標示現貨則退回全部有效單卡
    rows = []
    for qdate, grp in sub.groupby("quote_date"):
        in_stock = grp[grp["stock_status"] == "in_stock"]
        pool = in_stock if not in_stock.empty else grp
        best = pool.loc[pool["price_twd"].idxmin()]
        rows.append(
            {
                "quote_date": str(qdate),
                "floor_price": int(best["price_twd"]),
                "median_price": round(float(pool["price_twd"].median()), 0),
                "cheapest_sku": format_friendly_sku_name(
                    str(best["brand"]),
                    str(best["chip"]),
                    str(best["series"]),
                    int(best["vram_gb"]) if pd.notna(best["vram_gb"]) else None,
                ),
                "cheapest_store": str(best["store"]),
            }
        )
    return pd.DataFrame(rows).sort_values("quote_date").reset_index(drop=True)


def evaluate_all_skus(
    quotes_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    as_of_date: Optional[str] = None,
    window_days: int = DEFAULT_PDR_WINDOW_DAYS,
    min_valid_days: int = MIN_VALID_DAYS_FOR_SIGNAL,
    buy_threshold_pct: float = DEFAULT_BUY_THRESHOLD_PCT,
    wait_threshold_pct: float = DEFAULT_WAIT_THRESHOLD_PCT,
    ecommerce_cashback_pct: float = 0.0,
) -> pd.DataFrame:
    """在指定基準日評估所有 SKU 的 PDR、CPP（依 VRAM 分級）、AI 顯存成本、硬體規格與採購建議燈號。"""
    if quotes_df.empty:
        return pd.DataFrame()

    valid = filter_valid_retail_quotes(quotes_df)
    if valid.empty:
        return pd.DataFrame()

    valid["quote_dt"] = pd.to_datetime(valid["quote_date"])
    target_dt = pd.to_datetime(as_of_date) if as_of_date else valid["quote_dt"].max()
    window_start = target_dt - pd.Timedelta(days=window_days - 1)

    hist = valid[valid["quote_dt"] <= target_dt].copy()
    if hist.empty:
        return pd.DataFrame()

    bench_map = {
        row["chip"]: float(row["score"])
        for _, row in benchmarks_df.iterrows()
        if pd.notna(row["score"]) and float(row["score"]) > 0
    }
    msrp_map = {
        row["chip"]: int(row["msrp_twd"])
        for _, row in benchmarks_df.iterrows()
        if "msrp_twd" in benchmarks_df.columns and pd.notna(row["msrp_twd"]) and float(row["msrp_twd"]) > 0
    }

    cb_ratio = max(0.0, min(0.30, float(ecommerce_cashback_pct) / 100.0))

    # 若部分單卡型號（如僅原價屋販售）於單卡列無商品圖，可安全借用同 SKU 非異常報價（如欣亞／PChome 搭機列）之官方圖
    fallback_image_map: dict[str, str] = {}
    if "image_url" in quotes_df.columns:
        img_pool = quotes_df[
            (quotes_df["anomaly_flag"] == 0)
            & quotes_df["image_url"].fillna("").astype(str).str.strip().ne("")
        ]
        for s_key, s_grp in img_pool.groupby("sku_key"):
            picked = _pick_best_image_url(s_grp)
            if picked:
                fallback_image_map[str(s_key)] = picked

    pre_rows: list[dict] = []
    for sku_key, grp in hist.groupby("sku_key"):
        daily_all = (
            grp.groupby("quote_dt", as_index=False)
            .agg(
                daily_median=("price_twd", "median"),
                daily_min=("price_twd", "min"),
                has_in_stock=("stock_status", lambda s: bool((s == "in_stock").any())),
            )
            .sort_values("quote_dt")
            .reset_index(drop=True)
        )
        if daily_all.empty:
            continue

        total_tracked_days = int(len(daily_all))
        daily_win = daily_all[daily_all["quote_dt"] >= window_start]
        if daily_win.empty:
            continue

        # 若近 60 個日曆天內曾因缺貨或限搭機導致天數不足，但資料庫已有 >= min_valid_days 天真實歷史，
        # 則往回補齊最近 window_days 個實際報價交易日計算均價，避免誤把老卡判成資料不足。
        if len(daily_win) >= min_valid_days:
            daily_ref = daily_win
        elif len(daily_all) >= min_valid_days:
            daily_ref = daily_all.tail(window_days)
        else:
            daily_ref = daily_all

        latest_dt = daily_ref["quote_dt"].max()
        latest_day_quotes = grp[grp["quote_dt"] == latest_dt].copy()

        today_median = float(latest_day_quotes["price_twd"].median())
        in_stock_quotes = latest_day_quotes[latest_day_quotes["stock_status"] == "in_stock"].copy()
        has_in_stock = not in_stock_quotes.empty
        price_pool = in_stock_quotes if has_in_stock else latest_day_quotes.copy()

        # 若使用者開啟電商刷卡回饋試算，僅針對 PChome 24h 套用回饋折算到手價
        if cb_ratio > 0:
            price_pool["_eff_price"] = price_pool.apply(
                lambda r: int(round(float(r["price_twd"]) * (1.0 - cb_ratio)))
                if str(r["store"]) == "PChome 24h"
                else int(r["price_twd"]),
                axis=1,
            )
        else:
            price_pool["_eff_price"] = price_pool["price_twd"].astype(int)

        best_row = price_pool.loc[price_pool["_eff_price"].idxmin()]
        today_min = int(best_row["_eff_price"])
        today_list_min = int(best_row["price_twd"])
        best_store = str(best_row["store"])
        best_store_url = str(best_row.get("source_url") or "")

        valid_days_60d = int(len(daily_ref))
        ma60 = float(daily_ref["daily_median"].mean())
        pdr_pct = ((today_median - ma60) / ma60) * 100.0 if ma60 > 0 else np.nan
        price_diff_twd = int(round(today_median - ma60))

        # 精準區分「近 120 天近期行情史低／位階」與「全歷史（如 365 天）全年史低」，避免半年前舊低價讓近期溫度計永久失真
        cutoff_120d = latest_dt - pd.Timedelta(days=120)
        daily_120 = daily_all[daily_all["quote_dt"] >= cutoff_120d]
        if daily_120.empty:
            daily_120 = daily_all

        hist_low_price = int(daily_120["daily_min"].min())
        hist_high_price = int(daily_120["daily_min"].max())
        hist_low_rows = daily_120[daily_120["daily_min"] == hist_low_price]
        hist_low_date = hist_low_rows["quote_dt"].max().strftime("%Y-%m-%d")

        all_time_low_price = int(daily_all["daily_min"].min())
        all_time_low_rows = daily_all[daily_all["daily_min"] == all_time_low_price]
        all_time_low_date = all_time_low_rows["quote_dt"].max().strftime("%Y-%m-%d")

        diff_from_hist_low = int(today_min - hist_low_price)
        pct_above_hist_low = (
            round(((today_min - hist_low_price) / hist_low_price) * 100.0, 2) if hist_low_price > 0 else np.nan
        )
        if hist_high_price > hist_low_price:
            price_percentile_120d = round(
                max(0.0, min(100.0, ((today_min - hist_low_price) / (hist_high_price - hist_low_price)) * 100.0)),
                1,
            )
        else:
            price_percentile_120d = 0.0

        prior_7d = daily_all[daily_all["quote_dt"] <= (latest_dt - pd.Timedelta(days=7))]
        if not prior_7d.empty:
            ref_7d_price = int(prior_7d.iloc[-1]["daily_min"])
            change_7d_twd: Optional[int] = int(today_list_min - ref_7d_price)
        elif len(daily_all) >= 2:
            change_7d_twd = int(today_list_min - int(daily_all.iloc[0]["daily_min"]))
        else:
            change_7d_twd = None

        meta_row = latest_day_quotes.iloc[0]
        chip = str(meta_row["chip"])
        brand = str(meta_row["brand"])
        series = str(meta_row["series"])
        vram_gb = int(meta_row["vram_gb"]) if pd.notna(meta_row["vram_gb"]) else None
        vendor = CHIP_VENDOR.get(chip, "AMD" if chip.startswith("RX ") else "NVIDIA")
        score = bench_map.get(chip)
        msrp_twd = msrp_map.get(chip)
        cpp = (today_min / score) if score else np.nan
        cost_per_vram_gb = round(today_min / vram_gb, 1) if vram_gb and vram_gb > 0 else np.nan
        disp_name = format_friendly_sku_name(brand, chip, series, vram_gb)

        specs = _resolve_sku_specs(grp)
        latest_titles_joined = " ".join(latest_day_quotes["raw_title"].astype(str).unique().tolist())
        extra_tags = " ".join(
            [
                specs["cooling_type"],
                "白色 white" if specs["is_white"] else "",
                f"{specs['warranty_years']}年保" if specs["warranty_years"] else "",
                vendor,
            ]
        )
        search_text = f"{disp_name} {sku_key} {best_store} {latest_titles_joined} {extra_tags}".lower()

        src_set = set(grp["data_source"].unique()) if "data_source" in grp.columns else {"live"}
        if src_set == {"simulated"}:
            src_label = "模擬回測"
        elif "pc_stonks" in src_set and "live" in src_set:
            src_label = "原價屋歷史＋今日三通路"
        elif src_set == {"pc_stonks"}:
            src_label = "原價屋時光機歷史"
        elif "csv_import" in src_set and "live" in src_set:
            src_label = "即時＋外部匯入"
        elif "csv_import" in src_set:
            src_label = "外部歷史匯入"
        else:
            src_label = "即時通路實價"

        c_spec = CHIP_CONSUMER_SPECS.get(chip, {})
        gta6_spec = estimate_gta6_fps(chip, vram_gb)
        pre_rows.append(
            {
                "sku_key": sku_key,
                "display_name": disp_name,
                "vendor": vendor,
                "chip": chip,
                "brand": brand,
                "brand_zh": BRAND_ZH_MAP.get(brand, brand),
                "series": series,
                "vram_gb": vram_gb,
                "as_of_date": latest_dt.strftime("%Y-%m-%d"),
                "data_source_label": src_label,
                "today_median_price": round(today_median, 1),
                "today_min_price": today_min,
                "today_list_min_price": today_list_min,
                "best_store": best_store,
                "best_store_url": best_store_url,
                "ma60_price": round(ma60, 1),
                "msrp_twd": msrp_twd,
                "price_diff_twd": price_diff_twd,
                "pdr_pct": round(pdr_pct, 2) if pd.notna(pdr_pct) else np.nan,
                "hist_low_price": hist_low_price,
                "hist_high_price": hist_high_price,
                "hist_low_date": hist_low_date,
                "all_time_low_price": all_time_low_price,
                "all_time_low_date": all_time_low_date,
                "diff_from_hist_low": diff_from_hist_low,
                "pct_above_hist_low": pct_above_hist_low,
                "price_percentile_120d": price_percentile_120d,
                "change_7d_twd": change_7d_twd,
                "valid_days_60d": valid_days_60d,
                "total_tracked_days": total_tracked_days,
                "benchmark_score": score,
                "cpp": round(cpp, 4) if pd.notna(cpp) else np.nan,
                "perf_per_1k_twd": round((score / today_min) * 1000.0, 1) if (score and today_min > 0) else np.nan,
                "cost_per_vram_gb": cost_per_vram_gb,
                "recommended_psu_w": RECOMMENDED_PSU_W.get(chip, 650),
                "power_connector": c_spec.get("connector", ""),
                "fps_1080p": c_spec.get("fps_1080p"),
                "fps_1440p": c_spec.get("fps_1440p"),
                "fps_4k": c_spec.get("fps_4k"),
                **gta6_spec,
                "image_url": specs["image_url"] or fallback_image_map.get(str(sku_key), ""),
                "length_cm": specs["length_cm"],
                "cooling_type": specs["cooling_type"],
                "warranty_years": specs["warranty_years"],
                "is_white": specs["is_white"],
                "has_retail_in_stock": has_in_stock,
                "search_text": search_text,
            }
        )

    if not pre_rows:
        return pd.DataFrame()

    df = pd.DataFrame(pre_rows)

    # 計算「同晶片（含 VRAM 分級）」的 CPP 中位數、同級排名，以及直覺正向「超值分數 (0~100，越高越超值)」
    df["peer_group"] = assign_peer_groups(df)
    peer_medians = df.groupby("peer_group")["cpp"].median().to_dict()
    df["peer_cpp_median"] = df["peer_group"].map(peer_medians).round(4)
    df["peer_rank"] = df.groupby("peer_group")["cpp"].rank(method="min", ascending=True).fillna(0).astype(int)
    df["peer_count"] = df.groupby("peer_group")["sku_key"].transform("count").astype(int)

    max_perf_per_1k = float(df["perf_per_1k_twd"].max()) if df["perf_per_1k_twd"].notna().any() else 0.0
    if max_perf_per_1k > 0:
        df["value_score"] = ((df["perf_per_1k_twd"] / max_perf_per_1k) * 100.0).round(1)
    else:
        df["value_score"] = np.nan

    min_vram_cost = float(df["cost_per_vram_gb"].min()) if df["cost_per_vram_gb"].notna().any() else 0.0
    if min_vram_cost > 0:
        df["ai_value_score"] = ((min_vram_cost / df["cost_per_vram_gb"]) * 100.0).round(1)
    else:
        df["ai_value_score"] = np.nan

    # 依規則判定四種燈號與淺顯易懂的白話採購建議
    signals = []
    emojis = []
    advices = []
    missing_reasons = []

    for _, row in df.iterrows():
        missing_items = []
        if row["valid_days_60d"] < min_valid_days:
            missing_items.append(f"目前僅累積 {row['valid_days_60d']} 天報價（系統需滿 {min_valid_days} 天才能準確判斷歷史高低點）")
        if pd.isna(row["benchmark_score"]):
            missing_items.append("缺少對應之 3DMark 效能跑分資料")

        diff_abs = abs(int(row["price_diff_twd"]))
        pg_label = row["peer_group"]

        if missing_items:
            sig = SIGNAL_INSUFFICIENT
            adv = (
                f"這張卡{'；'.join(missing_items)}。目前已為您列出「{row['best_store']}」最新單卡最低價 "
                f"NT$ {row['today_min_price']:,} 供比價參考，待歷史天數足夠後將自動點亮買賣燈號。"
            )
            miss = "；".join(missing_items)
        elif row["pdr_pct"] >= wait_threshold_pct:
            sig = SIGNAL_WAIT
            adv = (
                f"目前市場價比近兩個月平均貴了約 NT$ {diff_abs:,}（偏高 {row['pdr_pct']:+.1f}%），"
                "可能正逢短期缺貨或溢價。除非電腦故障急著裝機，否則建議先別下手，等價格回穩再買。"
            )
            miss = ""
        elif (
            row["pdr_pct"] <= buy_threshold_pct
            and pd.notna(row["cpp"])
            and pd.notna(row["peer_cpp_median"])
            and row["cpp"] <= row["peer_cpp_median"]
            and bool(row["has_retail_in_stock"])
        ):
            sig = SIGNAL_BUY
            adv = (
                f"現在買比近兩個月均價省下約 NT$ {diff_abs:,}（便宜 {abs(row['pdr_pct']):.1f}%），"
                f"而且在同級 {pg_label} 中 CP 值排第 {row['peer_rank']} 名！"
                f"目前「{row['best_store']}」有單卡現貨（NT$ {row['today_min_price']:,}），是很划算的入手好時機。"
            )
            miss = ""
        else:
            sig = SIGNAL_HOLD
            miss = ""
            if row["pdr_pct"] <= buy_threshold_pct and not bool(row["has_retail_in_stock"]):
                adv = (
                    f"帳面價格雖然比近兩個月便宜了約 NT$ {diff_abs:,}（{row['pdr_pct']:+.1f}%），"
                    "但目前各通路單卡缺貨或僅限搭機組裝（有價無市），建議先觀望等單卡補貨。"
                )
            elif row["pdr_pct"] <= buy_threshold_pct and row["cpp"] > row["peer_cpp_median"]:
                adv = (
                    f"這張卡雖比自己前陣子便宜約 NT$ {diff_abs:,}（{row['pdr_pct']:+.1f}%），"
                    f"但因屬高階散熱／超頻版，同級 {pg_label} 還有更划算的型號（目前排第 {row['peer_rank']}/{row['peer_count']} 名），"
                    "建議可先切到「CP 值划算排行榜」比對看看。"
                )
            else:
                low_hint = (
                    "目前正貼近 120 天史低區間，有裝機需求可視為相對安全買點。"
                    if int(row["diff_from_hist_low"]) <= 300 and int(row["total_tracked_days"]) >= 30
                    else f"若近期有裝機需求可直接至「{row['best_store']}」（NT$ {row['today_min_price']:,}）購買；不急則可等促銷折扣。"
                )
                adv = (
                    f"目前價格與近兩個月平均差不多（波動僅 {row['pdr_pct']:+.1f}%），屬於正常平穩行情、沒有買貴。{low_hint}"
                )

        signals.append(sig)
        emojis.append(SIGNAL_META[sig]["emoji"])
        advices.append(adv)
        missing_reasons.append(miss)

    df["signal"] = signals
    df["signal_emoji"] = emojis
    df["signal_label"] = df["signal_emoji"] + " " + df["signal"]
    df["advice"] = advices
    df["missing_reason"] = missing_reasons

    chip_order = {c: idx for idx, c in enumerate(TARGET_CHIPS, start=1)}
    df["_chip_ord"] = df["chip"].map(chip_order).fillna(99)
    df = df.sort_values(["_chip_ord", "cpp", "today_min_price"]).drop(columns=["_chip_ord"]).reset_index(drop=True)
    return df


def summarize_active_bundle_skus(
    quotes_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    exclude_sku_keys: Optional[set[str]] = None,
    active_days: int = 3,
) -> pd.DataFrame:
    """整理近期通路僅提供「限搭機／組裝價／組合包」販售（目前無單卡現貨）之現役型號，供使用者對照查詢。"""
    if quotes_df.empty:
        return pd.DataFrame()

    b_df = quotes_df[
        (quotes_df["sale_type"] == "bundle_only") & (quotes_df["anomaly_flag"] == 0)
    ].copy()
    if b_df.empty:
        return pd.DataFrame()

    b_df["quote_dt"] = pd.to_datetime(b_df["quote_date"])
    global_latest = pd.to_datetime(quotes_df["quote_date"]).max()
    b_df = b_df[b_df["quote_dt"] >= (global_latest - pd.Timedelta(days=active_days))]
    if b_df.empty:
        return pd.DataFrame()

    if exclude_sku_keys:
        b_df = b_df[~b_df["sku_key"].isin(exclude_sku_keys)]
    if b_df.empty:
        return pd.DataFrame()

    bench_map = {
        row["chip"]: float(row["score"])
        for _, row in benchmarks_df.iterrows()
        if pd.notna(row["score"]) and float(row["score"]) > 0
    }

    rows: list[dict] = []
    for sku_key, grp in b_df.groupby("sku_key"):
        latest_dt = grp["quote_dt"].max()
        latest_grp = grp[grp["quote_dt"] == latest_dt].copy()

        # 優先取「純顯卡限搭機/組裝價」（未包含主機板/機殼組合包價），再以價格排序
        latest_grp["_is_multi_combo"] = latest_grp["raw_title"].str.contains(
            r"\+|組合包|大禮包|顯卡\+主機板", regex=True, na=False
        )
        latest_grp = latest_grp.sort_values(["_is_multi_combo", "price_twd"], ascending=[True, True])
        best = latest_grp.iloc[0]

        is_multi_combo = bool(best["_is_multi_combo"])
        bundle_mode_label = "📦 含主機板/周邊組合包" if is_multi_combo else "🔒 限搭機／需整機組裝"

        brand = str(best["brand"])
        chip = str(best["chip"])
        series = str(best["series"])
        vram_gb = int(best["vram_gb"]) if pd.notna(best["vram_gb"]) else None
        vendor = CHIP_VENDOR.get(chip, "AMD" if chip.startswith("RX ") else "NVIDIA")
        score = bench_map.get(chip)
        price_val = int(best["price_twd"])
        specs = _resolve_sku_specs(grp)

        disp_name = format_friendly_sku_name(brand, chip, series, vram_gb)
        raw_t = str(best["raw_title"])
        c_spec = CHIP_CONSUMER_SPECS.get(chip, {})
        gta6_spec = estimate_gta6_fps(chip, vram_gb)
        rows.append(
            {
                "sku_key": sku_key,
                "display_name": disp_name,
                "vendor": vendor,
                "chip": chip,
                "brand": brand,
                "brand_zh": BRAND_ZH_MAP.get(brand, brand),
                "series": series,
                "vram_gb": vram_gb,
                "as_of_date": latest_dt.strftime("%Y-%m-%d"),
                "today_min_price": price_val,
                "best_store": str(best["store"]),
                "best_store_url": str(best.get("source_url") or ""),
                "bundle_mode_label": bundle_mode_label,
                "is_multi_combo": is_multi_combo,
                "raw_title": raw_t,
                "image_url": specs["image_url"],
                "length_cm": specs["length_cm"],
                "cooling_type": specs["cooling_type"],
                "warranty_years": specs["warranty_years"],
                "is_white": specs["is_white"],
                "recommended_psu_w": RECOMMENDED_PSU_W.get(chip, 650),
                "power_connector": c_spec.get("connector", ""),
                "fps_1080p": c_spec.get("fps_1080p"),
                "fps_1440p": c_spec.get("fps_1440p"),
                "fps_4k": c_spec.get("fps_4k"),
                **gta6_spec,
                "search_text": f"{disp_name} {sku_key} {best['store']} {raw_t} {vendor}".lower(),
                "benchmark_score": score,
                "signal": SIGNAL_HOLD,
                "signal_emoji": "🔒",
                "signal_label": f"🔒 {bundle_mode_label}",
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["chip", "is_multi_combo", "today_min_price"]).reset_index(drop=True)
    return out


def detect_market_alerts(
    quotes_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    big_drop_twd: int = 1000,
    unbundle_lookback_days: int = 14,
) -> list[dict]:
    """偵測值得主動推播給玩家的高價值市場事件：
    1. 🔓 解除限搭機（原本僅限搭機販售，今日開放單卡現貨）
    2. 🟢 觸發綠燈推薦入手
    3. 💎 新創 120 天史低價（累計 >= 30 天且近 7 天有降價）
    4. 📉 7 天內大降超過 big_drop_twd
    """
    if eval_df.empty or quotes_df.empty:
        return []

    alerts: list[dict] = []
    q_all = quotes_df[quotes_df["anomaly_flag"] == 0].copy()
    q_all["quote_dt"] = pd.to_datetime(q_all["quote_date"])
    latest_dt = q_all["quote_dt"].max()

    # 1. 檢查「解除限搭機」：最近 14 天內曾為 bundle_only、先前無 retail_single、但最新日出現 retail_single 現貨
    recent_window = q_all[q_all["quote_dt"] >= (latest_dt - pd.Timedelta(days=unbundle_lookback_days))]
    prior_days = recent_window[recent_window["quote_dt"] < latest_dt]
    prior_bundle_skus = set(prior_days[prior_days["sale_type"] == "bundle_only"]["sku_key"].unique())
    prior_retail_skus = set(prior_days[prior_days["sale_type"] == "retail_single"]["sku_key"].unique())
    unbundled_candidates = prior_bundle_skus - prior_retail_skus

    latest_str = latest_dt.strftime("%Y-%m-%d")
    active_today = eval_df[eval_df["as_of_date"] == latest_str]

    for _, row in active_today.iterrows():
        sku = row["sku_key"]
        base_info = {
            "sku_key": sku,
            "display_name": row["display_name"],
            "chip": row["chip"],
            "today_min_price": int(row["today_min_price"]),
            "best_store": row["best_store"],
            "best_store_url": row.get("best_store_url", ""),
            "as_of_date": row["as_of_date"],
        }

        if sku in unbundled_candidates and bool(row["has_retail_in_stock"]):
            alerts.append(
                {
                    **base_info,
                    "event_type": "unbundled",
                    "badge": "🔓 解除限搭機開放單買",
                    "summary": f"原本限搭機／組裝，今日於「{row['best_store']}」開放單卡現貨 NT$ {int(row['today_min_price']):,}！",
                }
            )
            continue

        if row["signal"] == SIGNAL_BUY:
            alerts.append(
                {
                    **base_info,
                    "event_type": "green_signal",
                    "badge": "🟢 推薦入手綠燈",
                    "summary": f"比近 60 天均價省 NT$ {abs(int(row['price_diff_twd'])):,}（{row['pdr_pct']:+.1f}%），同級 CP 第 {int(row['peer_rank'])} 名！",
                }
            )
            continue

        chg_7d = row.get("change_7d_twd")
        if (
            int(row["total_tracked_days"]) >= 30
            and int(row["diff_from_hist_low"]) <= 0
            and pd.notna(chg_7d)
            and int(chg_7d) < 0
        ):
            alerts.append(
                {
                    **base_info,
                    "event_type": "new_hist_low",
                    "badge": "💎 新創 120 天史低價",
                    "summary": f"今日下探 NT$ {int(row['today_min_price']):,}（近 7 天降 NT$ {abs(int(chg_7d)):,}），刷新 {int(row['total_tracked_days'])} 天追蹤新低！",
                }
            )
        elif pd.notna(chg_7d) and int(chg_7d) <= -abs(big_drop_twd):
            alerts.append(
                {
                    **base_info,
                    "event_type": "big_drop",
                    "badge": "📉 單週大幅降價",
                    "summary": f"近 7 天大降 NT$ {abs(int(chg_7d)):,}，目前「{row['best_store']}」最低 NT$ {int(row['today_min_price']):,}！",
                }
            )

    return alerts
