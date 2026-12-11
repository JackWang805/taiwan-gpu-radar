"""每日自動化排程腳本：執行台灣通路即時爬蟲、資料清洗並寫入 SQLite 資料庫。

用法：
  python run_daily.py                 # 抓取今日各通路公開報價並寫入資料庫
  python run_daily.py --seed          # 初始化/重置 90 天模擬歷史資料（供 Demo 與回測驗證）
  python run_daily.py --csv path.csv  # 匯入比價網或外部整理之歷史 CSV 報價
"""

from __future__ import annotations

import argparse
import datetime as dt

from gpu_tracker.db import delete_by_data_source, init_db, load_benchmarks, load_quotes, set_meta, upsert_quotes
from gpu_tracker.metrics import evaluate_all_skus
from gpu_tracker.scrapers import parse_history_csv, scrape_all_stores, scrape_pc_stonks_history
from gpu_tracker.seed_data import generate_simulated_history


def main() -> None:
    parser = argparse.ArgumentParser(description="顯示卡價格追蹤每日更新工具")
    parser.add_argument("--seed", action="store_true", help="產生並寫入 90 天模擬歷史報價資料")
    parser.add_argument("--live", action="store_true", help="執行台灣通路即時爬蟲（預設若未指定參數則執行即時爬蟲）")
    parser.add_argument("--stonks", action="store_true", help="從 pc.stonks.tw 抓取近 120 天原價屋真實歷史報價")
    parser.add_argument("--days", type=int, default=120, help="搭配 --stonks 指定回溯天數（預設 120 天）")
    parser.add_argument("--csv", type=str, default="", help="匯入歷史 CSV 檔案路徑")
    parser.add_argument("--date", type=str, default="", help="指定報價日期（YYYY-MM-DD，預設為今天）")
    args = parser.parse_args()

    init_db()

    if args.seed:
        deleted = delete_by_data_source("simulated")
        sim_records = generate_simulated_history()
        inserted = upsert_quotes(sim_records)
        print(f"[模擬資料] 已清除舊模擬資料 {deleted} 筆，寫入最新 90 天模擬報價 {inserted} 筆。")

    if args.stonks:
        print(f"[原價屋時光機] 正在從 pc.stonks.tw 擷取近 {args.days} 天真實歷史價格...")
        s_rep = scrape_pc_stonks_history(days_back=args.days)
        if s_rep.success:
            delete_by_data_source("pc_stonks")
            written = upsert_quotes(s_rep.records)
            print(f"  - {s_rep.store}: 成功（追蹤 {s_rep.raw_count} 款型號 -> 寫入 {written} 筆真實歷史報價）{s_rep.error}")
        else:
            print(f"  - {s_rep.store}: 失敗（{s_rep.error}）")

    if args.csv:
        csv_records = parse_history_csv(args.csv)
        inserted = upsert_quotes(csv_records)
        print(f"[CSV 匯入] 成功清洗並寫入 {inserted} 筆歷史報價。")

    run_live = args.live or (not args.seed and not args.csv and not args.stonks)
    if run_live:
        qdate = args.date or dt.date.today().isoformat()
        print(f"[即時爬蟲] 開始抓取 {qdate} 台灣通路公開報價（RTX 5060 ～ 5090 含 Ti / Ti SUPER）...")
        reports = scrape_all_stores(quote_date=qdate)
        total_written = 0
        for rep in reports:
            if rep.success:
                written = upsert_quotes(rep.records)
                total_written += written
                print(
                    f"  - {rep.store}: 成功（掃描 {rep.raw_count} 筆商品 -> 清洗入庫 {written} 筆目標卡）"
                )
                if rep.error:
                    print(f"    部分警告: {rep.error}")
            else:
                print(f"  - {rep.store}: 未取得資料（原因: {rep.error}）")
        if total_written > 0:
            set_meta("last_live_refresh_ts", dt.datetime.now().isoformat(timespec="seconds"))
        print(f"[即時爬蟲] 本次共寫入 {total_written} 筆即時報價。")

    # 輸出最新評估摘要
    quotes_df = load_quotes()
    bench_df = load_benchmarks()
    eval_df = evaluate_all_skus(quotes_df, bench_df)
    if not eval_df.empty:
        print("\n=== 最新採購燈號摘要 ===")
        cols = ["chip", "sku_key", "today_median_price", "today_min_price", "pdr_pct", "cpp", "signal_label"]
        print(eval_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
