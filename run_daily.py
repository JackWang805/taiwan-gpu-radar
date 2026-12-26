"""每日自動化排程腳本：執行台灣通路即時爬蟲、資料清洗、寫入 SQLite 並推播高價值買點／解禁事件。

用法：
  python run_daily.py --live                  # 抓取今日三大通路公開報價（NVIDIA RTX 50 + AMD RX 9000）
  python run_daily.py --live --notify         # 抓價並自動推播降價／創史低／解除限搭機通知至 Discord / Telegram
  python run_daily.py --live --notify --dry-run  # 預覽推播內容但不實際發送
  python run_daily.py --stonks --days 120     # 從 pc.stonks.tw 補齊近 120 天原價屋真實歷史
  python run_daily.py --seed                  # 初始化/重置 90 天模擬歷史資料（供 Demo 與回測驗證）
  python run_daily.py --csv path.csv          # 匯入比價網或外部整理之歷史 CSV 報價
"""

from __future__ import annotations

import argparse
import datetime as dt

from gpu_tracker.db import (
    delete_by_data_source,
    init_db,
    load_benchmarks,
    load_quotes,
    save_store_health,
    set_meta,
    upsert_quotes,
)
from gpu_tracker.metrics import detect_market_alerts, evaluate_all_skus
from gpu_tracker.ml_predictor import precompute_and_save_ml_forecast
from gpu_tracker.notifier import dispatch_alerts
from gpu_tracker.scrapers import parse_history_csv, scrape_all_stores, scrape_pc_stonks_history
from gpu_tracker.seed_data import generate_simulated_history


def main() -> None:
    parser = argparse.ArgumentParser(description="顯示卡價格追蹤每日更新與推播工具")
    parser.add_argument("--seed", action="store_true", help="產生並寫入 90 天模擬歷史報價資料")
    parser.add_argument("--live", action="store_true", help="執行台灣通路即時爬蟲（預設若未指定參數則執行即時爬蟲）")
    parser.add_argument("--stonks", action="store_true", help="從 pc.stonks.tw 擷取並補齊近 N 天原價屋真實歷史報價（預設增量合併不清空舊紀錄）")
    parser.add_argument("--reset-stonks", action="store_true", help="搭配 --stonks 先清空既有 pc_stonks 歷史後重建")
    parser.add_argument("--days", type=int, default=120, help="搭配 --stonks 指定回溯天數（預設 120 天）")
    parser.add_argument("--csv", type=str, default="", help="匯入歷史 CSV 檔案路徑")
    parser.add_argument("--date", type=str, default="", help="指定報價日期（YYYY-MM-DD，預設為今天）")
    parser.add_argument("--notify", action="store_true", help="偵測降價／創史低／解除限搭機並透過 Discord / Telegram 推播")
    parser.add_argument("--dry-run", action="store_true", help="搭配 --notify 僅列印推播預覽，不實際發送")
    parser.add_argument("--drop-threshold", type=int, default=1000, help="觸發大幅降價推播的 7 日降幅門檻（預設 NT$1,000）")
    args = parser.parse_args()

    init_db()

    if args.seed:
        deleted = delete_by_data_source("simulated")
        sim_records = generate_simulated_history()
        inserted = upsert_quotes(sim_records)
        print(f"[模擬資料] 已清除舊模擬資料 {deleted} 筆，寫入最新 90 天模擬報價 {inserted} 筆。")

    if args.stonks:
        print(f"[原價屋時光機] 正在從 pc.stonks.tw 擷取近 {args.days} 天真實歷史價格（含 NVIDIA + AMD）...")
        s_rep = scrape_pc_stonks_history(days_back=args.days)
        if s_rep.success:
            if args.reset_stonks:
                deleted_s = delete_by_data_source("pc_stonks")
                print(f"  - 已清除舊 pc_stonks 紀錄 {deleted_s} 筆準備重建")
            written = upsert_quotes(s_rep.records)
            print(f"  - {s_rep.store}: 成功（追蹤 {s_rep.raw_count} 款型號 -> 寫入/更新 {written} 筆真實歷史報價）{s_rep.error}")
        else:
            print(f"  - {s_rep.store}: 失敗（{s_rep.error}）")

    if args.csv:
        csv_records = parse_history_csv(args.csv)
        inserted = upsert_quotes(csv_records)
        print(f"[CSV 匯入] 成功清洗並寫入 {inserted} 筆歷史報價。")

    run_live = args.live or (not args.seed and not args.csv and not args.stonks)
    if run_live:
        qdate = args.date or dt.date.today().isoformat()
        print(f"[即時爬蟲] 開始並行抓取 {qdate} 台灣通路公開報價（NVIDIA RTX 50 + AMD RX 9000）...")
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
        save_store_health(reports)
        set_meta("last_live_refresh_ts", dt.datetime.now().isoformat(timespec="seconds"))
        print(f"[即時爬蟲] 本次共寫入 {total_written} 筆即時報價，並已更新通路健康狀態。")

    # 輸出最新評估摘要
    quotes_df = load_quotes(data_sources=["live", "pc_stonks", "csv_import"])
    if quotes_df.empty:
        quotes_df = load_quotes()
    bench_df = load_benchmarks()
    eval_df = evaluate_all_skus(quotes_df, bench_df)
    if not quotes_df.empty:
        preds_ml, rep_ml = precompute_and_save_ml_forecast(quotes_df, horizon_days=14)
        if rep_ml.get("status") == "ok":
            print(
                f"[ML 預計算快取] 已寫入 SQLite（預測 {len(preds_ml)} 款｜樣本 {rep_ml['train_samples']:,} 筆｜"
                f"AUC={rep_ml['roc_auc']}｜Top10% Lift={rep_ml['top10_lift']}x）"
            )
    if not eval_df.empty:
        print("\n=== 最新採購燈號摘要（前 20 筆） ===")
        cols = ["peer_group", "sku_key", "today_median_price", "today_min_price", "pdr_pct", "cpp", "signal_label"]
        print(eval_df[cols].head(20).to_string(index=False))

    if args.notify and not eval_df.empty:
        alerts = detect_market_alerts(quotes_df, eval_df, big_drop_twd=args.drop_threshold)
        res = dispatch_alerts(alerts, dry_run=args.dry_run)
        print(f"\n=== 市場事件推播（共 {res['alert_count']} 則，dry_run={args.dry_run}） ===")
        print(res["preview"])
        if res["discord_sent"]:
            print("  ✅ 已發送至 Discord Webhook")
        if res["telegram_sent"]:
            print("  ✅ 已發送至 Telegram 頻道")
        for err in res["errors"]:
            print(f"  ⚠️ {err}")


if __name__ == "__main__":
    main()
