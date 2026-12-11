"""量化指標計算引擎。

核心邏輯：
1. PDR (%) = [(當日有效中位價 - 過去 60 日均價) / 過去 60 日均價] * 100%
   - 每日先取各通路有效單卡報價的中位數，確保分子分母口徑完全一致。
   - 60 日內有效紀錄未滿 45 天 -> ⚪ 資料不足。
2. CPP (元/分) = 目前通路有效最低價 (NT$) / 3DMark Time Spy 圖形項目跑分
   - 同級比較基準：同一 GPU 晶片級距（如所有 RTX 5070 市售型號）之 CPP 中位數與同級排名。
3. 綜合採購建議燈號：🟢 推薦入手 / 🟡 中立觀望（含缺貨與僅限組裝處理） / 🔴 建議緩買 / ⚪ 資料不足。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_BUY_THRESHOLD_PCT,
    DEFAULT_PDR_WINDOW_DAYS,
    DEFAULT_WAIT_THRESHOLD_PCT,
    MIN_VALID_DAYS_FOR_SIGNAL,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_INSUFFICIENT,
    SIGNAL_META,
    SIGNAL_WAIT,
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


def evaluate_all_skus(
    quotes_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    as_of_date: Optional[str] = None,
    window_days: int = DEFAULT_PDR_WINDOW_DAYS,
    min_valid_days: int = MIN_VALID_DAYS_FOR_SIGNAL,
    buy_threshold_pct: float = DEFAULT_BUY_THRESHOLD_PCT,
    wait_threshold_pct: float = DEFAULT_WAIT_THRESHOLD_PCT,
) -> pd.DataFrame:
    """在指定基準日評估所有 SKU 的 PDR、CPP、同級排名、價差金額與採購建議燈號。"""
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
        # 則往回補齊最近 window_days 個實際報價交易日計算均價，避免誤把有 60~110 天歷史的老卡判成資料不足。
        if len(daily_win) >= min_valid_days:
            daily_ref = daily_win
        elif len(daily_all) >= min_valid_days:
            daily_ref = daily_all.tail(window_days)
        else:
            daily_ref = daily_all

        latest_dt = daily_ref["quote_dt"].max()
        latest_day_quotes = grp[grp["quote_dt"] == latest_dt]

        today_median = float(latest_day_quotes["price_twd"].median())
        in_stock_quotes = latest_day_quotes[latest_day_quotes["stock_status"] == "in_stock"]
        has_in_stock = not in_stock_quotes.empty
        price_pool = in_stock_quotes if has_in_stock else latest_day_quotes
        best_row = price_pool.loc[price_pool["price_twd"].idxmin()]
        today_min = int(best_row["price_twd"])
        best_store = str(best_row["store"])
        best_store_url = str(best_row.get("source_url") or "")

        valid_days_60d = int(len(daily_ref))
        ma60 = float(daily_ref["daily_median"].mean())
        pdr_pct = ((today_median - ma60) / ma60) * 100.0 if ma60 > 0 else np.nan
        price_diff_twd = int(round(today_median - ma60))

        # 計算 120 天內（資料庫全部紀錄）歷史最低價與近 7 天漲跌（用於「距史低最近」與「近期降價王」排行）
        hist_low_price = int(daily_all["daily_min"].min())
        hist_low_rows = daily_all[daily_all["daily_min"] == hist_low_price]
        hist_low_date = hist_low_rows["quote_dt"].max().strftime("%Y-%m-%d")
        diff_from_hist_low = int(today_min - hist_low_price)
        pct_above_hist_low = round(((today_min - hist_low_price) / hist_low_price) * 100.0, 2) if hist_low_price > 0 else np.nan

        prior_7d = daily_all[daily_all["quote_dt"] <= (latest_dt - pd.Timedelta(days=7))]
        if not prior_7d.empty:
            ref_7d_price = int(prior_7d.iloc[-1]["daily_min"])
            change_7d_twd: Optional[int] = int(today_min - ref_7d_price)
        elif len(daily_all) >= 2:
            change_7d_twd = int(today_min - int(daily_all.iloc[0]["daily_min"]))
        else:
            change_7d_twd = None

        meta_row = latest_day_quotes.iloc[0]
        chip = str(meta_row["chip"])
        brand = str(meta_row["brand"])
        series = str(meta_row["series"])
        vram_gb = int(meta_row["vram_gb"]) if pd.notna(meta_row["vram_gb"]) else None
        score = bench_map.get(chip)
        cpp = (today_min / score) if score else np.nan
        disp_name = format_friendly_sku_name(brand, chip, series, vram_gb)
        latest_titles_joined = " ".join(latest_day_quotes["raw_title"].astype(str).unique().tolist())
        search_text = f"{disp_name} {sku_key} {best_store} {latest_titles_joined}".lower()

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

        pre_rows.append(
            {
                "sku_key": sku_key,
                "display_name": disp_name,
                "chip": chip,
                "brand": brand,
                "brand_zh": BRAND_ZH_MAP.get(brand, brand),
                "series": series,
                "vram_gb": vram_gb,
                "as_of_date": latest_dt.strftime("%Y-%m-%d"),
                "data_source_label": src_label,
                "today_median_price": round(today_median, 1),
                "today_min_price": today_min,
                "best_store": best_store,
                "best_store_url": best_store_url,
                "ma60_price": round(ma60, 1),
                "price_diff_twd": price_diff_twd,
                "pdr_pct": round(pdr_pct, 2) if pd.notna(pdr_pct) else np.nan,
                "hist_low_price": hist_low_price,
                "hist_low_date": hist_low_date,
                "diff_from_hist_low": diff_from_hist_low,
                "pct_above_hist_low": pct_above_hist_low,
                "change_7d_twd": change_7d_twd,
                "valid_days_60d": valid_days_60d,
                "total_tracked_days": total_tracked_days,
                "benchmark_score": score,
                "cpp": round(cpp, 4) if pd.notna(cpp) else np.nan,
                "has_retail_in_stock": has_in_stock,
                "search_text": search_text,
            }
        )

    if not pre_rows:
        return pd.DataFrame()

    df = pd.DataFrame(pre_rows)

    # 計算「同一 GPU 晶片級距」的 CPP 中位數與同級划算度排名（1 代表最划算）
    peer_medians = df.groupby("chip")["cpp"].median().to_dict()
    df["peer_cpp_median"] = df["chip"].map(peer_medians).round(4)
    df["peer_rank"] = df.groupby("chip")["cpp"].rank(method="min", ascending=True).fillna(0).astype(int)
    df["peer_count"] = df.groupby("chip")["sku_key"].transform("count").astype(int)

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
                f"而且在同級 {row['chip']} 中 CP 值排第 {row['peer_rank']} 名！"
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
                    f"但因屬高階散熱／超頻版，同級 {row['chip']} 還有更划算的型號（目前排第 {row['peer_rank']}/{row['peer_count']} 名），"
                    "建議可先切到「CP 值划算排行榜」比對看看。"
                )
            else:
                adv = (
                    f"目前價格與近兩個月平均差不多（波動僅 {row['pdr_pct']:+.1f}%），屬於正常平穩行情、沒有買貴。"
                    f"若近期有裝機需求可直接至「{row['best_store']}」（NT$ {row['today_min_price']:,}）購買；不急則可等促銷折扣。"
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

    chip_order = {c: idx for idx, c in enumerate([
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
    ], start=1)}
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
        latest_grp["_is_multi_combo"] = latest_grp["raw_title"].str.contains(r"\+|組合包|大禮包|顯卡\+主機板", regex=True, na=False)
        latest_grp = latest_grp.sort_values(["_is_multi_combo", "price_twd"], ascending=[True, True])
        best = latest_grp.iloc[0]

        is_multi_combo = bool(best["_is_multi_combo"])
        bundle_mode_label = "📦 含主機板/周邊組合包" if is_multi_combo else "🔒 限搭機／需整機組裝"

        brand = str(best["brand"])
        chip = str(best["chip"])
        series = str(best["series"])
        vram_gb = int(best["vram_gb"]) if pd.notna(best["vram_gb"]) else None
        score = bench_map.get(chip)
        price_val = int(best["price_twd"])

        disp_name = format_friendly_sku_name(brand, chip, series, vram_gb)
        raw_t = str(best["raw_title"])
        rows.append(
            {
                "sku_key": sku_key,
                "display_name": disp_name,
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
                "search_text": f"{disp_name} {sku_key} {best['store']} {raw_t}".lower(),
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
