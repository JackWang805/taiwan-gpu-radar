"""歷史資料回測驗證模組（無前視偏差 Walk-Forward 回測＋事件去重複＋嚴格/未續漲雙口徑統計）。

方法：
採用 Walk-Forward（逐日向前滾動）回測：
對於每一個可評估的歷史日期 t，僅使用日期 <= t 的歷史報價計算 PDR、同級距（含 VRAM 分級）CPP 與燈號（零前視偏差），
再對照 t + horizon_days（預設 14 天）後的實際市場價格變化，檢驗「🟢 推薦入手」與「🔴 建議緩買」的實證效果。

統計口徑透明化：
- 紅燈「實質回跌率」：嚴格計算 future_change_pct < 0（排除持平 0.00%）。
- 紅燈「未再續漲率」：計算 future_change_pct <= 0（含持平，反映沒有買在起漲點）。
- 同時輸出「去重複訊號事件數（Episodes）」與「全體隨機買進基準（Baseline）」，避免時間序列連續多日重複計數造成自相關偏誤。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_BUY_THRESHOLD_PCT,
    DEFAULT_PDR_WINDOW_DAYS,
    DEFAULT_WAIT_THRESHOLD_PCT,
    MIN_VALID_DAYS_FOR_SIGNAL,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_META,
    SIGNAL_WAIT,
)
from .metrics import assign_peer_groups, filter_valid_retail_quotes


def _prepare_daily_panel(
    quotes_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    window_days: int,
) -> pd.DataFrame:
    """預先彙整每個 (sku_key, quote_dt) 的無前視偏差滾動指標，供高速回測使用。"""
    valid = filter_valid_retail_quotes(quotes_df)
    if valid.empty:
        return pd.DataFrame()

    valid["quote_dt"] = pd.to_datetime(valid["quote_date"])
    bench_map = {
        row["chip"]: float(row["score"])
        for _, row in benchmarks_df.iterrows()
        if pd.notna(row["score"]) and float(row["score"]) > 0
    }

    rows = []
    for (sku_key, qdt), grp in valid.groupby(["sku_key", "quote_dt"]):
        in_stock = grp[grp["stock_status"] == "in_stock"]
        has_in_stock = not in_stock.empty
        pool = in_stock if has_in_stock else grp
        chip = str(grp["chip"].iloc[0])
        vram_val = grp["vram_gb"].dropna().iloc[0] if "vram_gb" in grp.columns and not grp["vram_gb"].dropna().empty else None
        score = bench_map.get(chip)
        today_min = int(pool["price_twd"].min())
        rows.append(
            {
                "sku_key": sku_key,
                "chip": chip,
                "vram_gb": int(vram_val) if vram_val is not None else np.nan,
                "quote_dt": qdt,
                "daily_median": float(grp["price_twd"].median()),
                "today_min": today_min,
                "has_in_stock": has_in_stock,
                "benchmark_score": score,
                "cpp": (today_min / score) if score else np.nan,
            }
        )

    panel = pd.DataFrame(rows).sort_values(["sku_key", "quote_dt"]).reset_index(drop=True)
    panel["peer_group"] = assign_peer_groups(panel)

    # 逐 SKU 計算嚴格向後（<= t）的 60 日滾動均價與有效天數
    ma_list = []
    cnt_list = []
    for _, grp in panel.groupby("sku_key", sort=False):
        s = grp.set_index("quote_dt")["daily_median"]
        roll = s.rolling(f"{window_days}D", min_periods=1)
        ma_list.append(pd.Series(roll.mean().values, index=grp.index))
        cnt_list.append(pd.Series(roll.count().astype(int).values, index=grp.index))

    panel["ma60"] = pd.concat(ma_list).sort_index()
    panel["valid_days_60d"] = pd.concat(cnt_list).sort_index()
    panel["pdr_pct"] = ((panel["daily_median"] - panel["ma60"]) / panel["ma60"]) * 100.0

    # 計算每日「同級距（含 VRAM 分級）」的 CPP 中位數（僅看當日市場）
    panel["peer_cpp_median"] = panel.groupby(["quote_dt", "peer_group"])["cpp"].transform("median")
    return panel


def _count_signal_episodes(bt_df: pd.DataFrame, target_signal: str) -> int:
    """將同一 SKU 連續多日觸發相同燈號合併為 1 次獨立波段事件（降低時間序列自相關高估）。"""
    if bt_df.empty:
        return 0
    episodes = 0
    for _, grp in bt_df.sort_values(["sku_key", "eval_date"]).groupby("sku_key"):
        prev = None
        for sig in grp["signal"]:
            if sig == target_signal and prev != target_signal:
                episodes += 1
            prev = sig
    return episodes


def run_walk_forward_backtest(
    quotes_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    horizon_days: int = 14,
    window_days: int = DEFAULT_PDR_WINDOW_DAYS,
    min_valid_days: int = MIN_VALID_DAYS_FOR_SIGNAL,
    buy_threshold_pct: float = DEFAULT_BUY_THRESHOLD_PCT,
    wait_threshold_pct: float = DEFAULT_WAIT_THRESHOLD_PCT,
) -> tuple[pd.DataFrame, dict]:
    """執行全歷史逐日無前視偏差回測，回傳 (逐日回測明細表, 彙總績效指標)。"""
    panel = _prepare_daily_panel(quotes_df, benchmarks_df, window_days=window_days)
    if panel.empty:
        return pd.DataFrame(), {}

    all_dates = sorted(panel["quote_dt"].unique())
    if len(all_dates) <= min_valid_days + horizon_days:
        return pd.DataFrame(), {
            "total_evaluated": 0,
            "message": f"歷史天數不足以完成回測（目前 {len(all_dates)} 天，至少需 {min_valid_days + horizon_days + 1} 天）",
        }

    price_map = {
        (row["sku_key"], row["quote_dt"]): float(row["daily_median"])
        for _, row in panel.iterrows()
    }

    max_eval_dt = all_dates[len(all_dates) - horizon_days - 1]
    eligible = panel[
        (panel["valid_days_60d"] >= min_valid_days)
        & (panel["benchmark_score"].notna())
        & (panel["quote_dt"] <= max_eval_dt)
    ]

    records: list[dict] = []
    for _, row in eligible.iterrows():
        qdt = row["quote_dt"]
        future_dt = qdt + pd.Timedelta(days=horizon_days)
        future_price = None
        for offset in (0, 1, -1, 2, -2):
            cand = price_map.get((row["sku_key"], future_dt + pd.Timedelta(days=offset)))
            if cand is not None:
                future_price = cand
                break
        if future_price is None:
            continue

        pdr = float(row["pdr_pct"])
        if pdr >= wait_threshold_pct:
            sig = SIGNAL_WAIT
        elif (
            pdr <= buy_threshold_pct
            and pd.notna(row["cpp"])
            and pd.notna(row["peer_cpp_median"])
            and float(row["cpp"]) <= float(row["peer_cpp_median"])
            and bool(row["has_in_stock"])
        ):
            sig = SIGNAL_BUY
        else:
            sig = SIGNAL_HOLD

        entry_price = float(row["daily_median"])
        future_change_pct = ((future_price - entry_price) / entry_price) * 100.0
        hit_relative_low = future_change_pct >= -1.0

        records.append(
            {
                "eval_date": pd.Timestamp(qdt).strftime("%Y-%m-%d"),
                "sku_key": row["sku_key"],
                "chip": row["chip"],
                "peer_group": row["peer_group"],
                "signal": sig,
                "signal_label": f"{SIGNAL_META[sig]['emoji']} {sig}",
                "entry_price": round(entry_price, 1),
                "future_price": round(future_price, 1),
                "future_change_pct": round(future_change_pct, 2),
                "pdr_pct": round(pdr, 2),
                "cpp": round(float(row["cpp"]), 4),
                "hit_relative_low": hit_relative_low,
            }
        )

    bt_df = pd.DataFrame(records)
    if bt_df.empty:
        return bt_df, {"total_evaluated": 0, "message": "無符合回測條件之樣本"}

    buy_rows = bt_df[bt_df["signal"] == SIGNAL_BUY]
    hold_rows = bt_df[bt_df["signal"] == SIGNAL_HOLD]
    wait_rows = bt_df[bt_df["signal"] == SIGNAL_WAIT]

    wait_strict_drop = round(float((wait_rows["future_change_pct"] < 0).mean() * 100), 1) if len(wait_rows) else None
    wait_non_rise = round(float((wait_rows["future_change_pct"] <= 0).mean() * 100), 1) if len(wait_rows) else None

    summary = {
        "horizon_days": horizon_days,
        "buy_threshold_pct": buy_threshold_pct,
        "wait_threshold_pct": wait_threshold_pct,
        "total_evaluated": int(len(bt_df)),
        "buy_count": int(len(buy_rows)),
        "buy_episodes": _count_signal_episodes(bt_df, SIGNAL_BUY),
        "hold_count": int(len(hold_rows)),
        "wait_count": int(len(wait_rows)),
        "wait_episodes": _count_signal_episodes(bt_df, SIGNAL_WAIT),
        "baseline_avg_future_change_pct": round(float(bt_df["future_change_pct"].mean()), 2),
        "buy_hit_rate_pct": round(float(buy_rows["hit_relative_low"].mean() * 100), 1) if len(buy_rows) else None,
        "buy_avg_future_change_pct": round(float(buy_rows["future_change_pct"].mean()), 2) if len(buy_rows) else None,
        "hold_avg_future_change_pct": round(float(hold_rows["future_change_pct"].mean()), 2) if len(hold_rows) else None,
        "wait_avg_future_change_pct": round(float(wait_rows["future_change_pct"].mean()), 2) if len(wait_rows) else None,
        # 嚴格下跌率 (< 0%，排除持平) 作為主要回跌率；並同步保留未再續漲率 (<= 0%，含持平)
        "wait_drop_rate_pct": wait_strict_drop,
        "wait_strict_drop_rate_pct": wait_strict_drop,
        "wait_non_rise_rate_pct": wait_non_rise,
    }
    return bt_df, summary


def run_threshold_sensitivity(
    quotes_df: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    thresholds: list[float] = (3.0, 5.0, 7.0),
    horizon_days: int = 14,
) -> pd.DataFrame:
    """比較不同 PDR 門檻（如 ±3%、±5%、±7%）在歷史回測下的表現。"""
    rows = []
    for th in thresholds:
        _, summ = run_walk_forward_backtest(
            quotes_df,
            benchmarks_df,
            horizon_days=horizon_days,
            buy_threshold_pct=-abs(th),
            wait_threshold_pct=abs(th),
        )
        rows.append(
            {
                "PDR 門檻": f"±{th:.0f}%",
                "總評估次數": summ.get("total_evaluated", 0),
                "🟢 綠燈次數 (獨立事件)": f"{summ.get('buy_count', 0)} ({summ.get('buy_episodes', 0)})",
                "綠燈低點命中率 (%)": summ.get("buy_hit_rate_pct"),
                f"綠燈後 {horizon_days} 日均變 (%)": summ.get("buy_avg_future_change_pct"),
                "🔴 紅燈次數 (獨立事件)": f"{summ.get('wait_count', 0)} ({summ.get('wait_episodes', 0)})",
                "紅燈實質下跌率 (<0%)": summ.get("wait_strict_drop_rate_pct"),
                "紅燈未再續漲率 (<=0%)": summ.get("wait_non_rise_rate_pct"),
                f"紅燈後 {horizon_days} 日均變 (%)": summ.get("wait_avg_future_change_pct"),
            }
        )
    return pd.DataFrame(rows)
