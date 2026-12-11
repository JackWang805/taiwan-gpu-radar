"""顯示卡價格追蹤與採購評估系統 —— 單元與整合測試套件。"""

from __future__ import annotations

import datetime as dt
import io

import pandas as pd
import pytest

from gpu_tracker.backtest import run_threshold_sensitivity, run_walk_forward_backtest
from gpu_tracker.cleaner import (
    clean_quote_record,
    extract_brand,
    extract_chip,
    is_standalone_gpu_product,
)
from gpu_tracker.config import (
    GPU_TIER_LADDER,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_INSUFFICIENT,
    SIGNAL_WAIT,
)
from gpu_tracker.db import get_meta, init_db, load_benchmarks, load_quotes, set_meta, upsert_quotes
from gpu_tracker.metrics import build_daily_sku_series, evaluate_all_skus, summarize_active_bundle_skus
from gpu_tracker.scrapers import parse_coolpc_html, parse_history_csv, parse_sinya_api_prods, parse_stonks_product_history
from gpu_tracker.seed_data import generate_simulated_history


class TestCleanerAndNormalization:
    def test_strict_chip_separation_with_ti_and_ti_super(self):
        assert extract_chip("華碩 PRIME-RTX5060-O8G 顯示卡") == "RTX 5060"
        assert extract_chip("微星 RTX 5060 Ti 16G VENTUS 2X") == "RTX 5060 Ti"
        assert extract_chip("技嘉 RTX 5070 Ti GAMING OC 16G") == "RTX 5070 Ti"
        assert extract_chip("華碩 TUF RTX 5070 Ti SUPER 16G OC") == "RTX 5070 Ti SUPER"
        assert extract_chip("技嘉 RTX 5070 WINDFORCE OC 12G") == "RTX 5070"
        assert extract_chip("微星 RTX 5080 Ti SUPER 24G SUPRIM") == "RTX 5080 Ti SUPER"
        assert extract_chip("華碩 ROG-ASTRAL-RTX5090D-O32G") == "RTX 5090D"
        assert extract_chip("微星 RTX 5090 32G SUPRIM SOC") == "RTX 5090"

        # 5060 Ti、5070 Ti、5070 Ti SUPER 應各自精準歸類，不會誤歸為無後綴版
        r_ti = clean_quote_record("2026-12-01", "原價屋", "微星 RTX 5060 Ti 16G VENTUS 2X", 21990)
        r_tis = clean_quote_record("2026-12-01", "原價屋", "華碩 TUF RTX 5070 Ti SUPER 16G OC", 36990)
        assert r_ti is not None and r_ti["chip"] == "RTX 5060 Ti"
        assert r_tis is not None and r_tis["chip"] == "RTX 5070 Ti SUPER"

        # 非目標型號：中國特規 5090D 與 AMD 卡價格含 5090 字串者仍嚴格排除
        assert clean_quote_record("2026-12-01", "原價屋", "技嘉 RTX 5090D GAMING OC 32G", 72990) is None
        assert clean_quote_record("2026-12-01", "原價屋", "藍寶石 極地 PURE RX7650GRE GAMING 8GB, $15090", 15090) is None

    def test_filter_non_gpu_items(self):
        assert not is_standalone_gpu_product("華碩 ROG 電競筆電 RTX 5070 16吋")
        assert not is_standalone_gpu_product("微星 RTX 5080 電競主機套裝")
        assert not is_standalone_gpu_product("EKWB RTX 5090 水冷頭")
        assert is_standalone_gpu_product("華碩 TUF-RTX5080-O16G-GAMING 顯示卡")

    def test_cross_store_sku_normalization(self):
        r1 = clean_quote_record("2026-12-01", "原價屋", "華碩 PRIME-RTX5070-O12G(2587MHz/三風扇)", 20990)
        r2 = clean_quote_record("2026-12-01", "PChome 24h", "ASUS 華碩 PRIME RTX 5070 OC 12GB 顯示卡", 21290)
        assert r1 is not None and r2 is not None
        assert r1["sku_key"] == r2["sku_key"] == "ASUS RTX 5070 PRIME OC 12GB"

        # 技嘉 8GD 尾碼不得誤歸為 16GB
        r_8gd = clean_quote_record("2026-12-05", "PChome 24h", "GeForce RTX5060 Ti WINDFORCE OC-8GD 顯示卡", 20090)
        assert r_8gd is not None
        assert r_8gd["sku_key"] == "GIGABYTE RTX 5060 Ti WINDFORCE OC 8GB"

    def test_sale_type_separation_and_anomaly_audit(self):
        bundle = clean_quote_record("2026-12-01", "原價屋", "華碩 TUF-RTX5090-O32G 限組裝", 75990)
        refurb = clean_quote_record("2026-12-01", "PChome 24h", "微星 RTX 5070 VENTUS 3X 福利品", 16990)
        used = clean_quote_record("2026-12-01", "PChome 24h", "技嘉 RTX 5060 GAMING OC 二手良品", 8200)
        typo_low = clean_quote_record("2026-12-01", "PChome 24h", "微星 RTX 5080 GAMING TRIO OC", 3990, source_url="https://example.com/1")

        assert bundle["sale_type"] == "bundle_only"
        assert bundle["stock_status"] == "bundle_only"
        assert refurb["sale_type"] == "refurbished"
        assert used["sale_type"] == "used"

        # 異常低價不得直接刪除，應保留並加上 anomaly_flag=1 與原始網址
        assert typo_low is not None
        assert typo_low["anomaly_flag"] == 1
        assert "異常低價" in typo_low["anomaly_reason"]
        assert typo_low["source_url"] == "https://example.com/1"


class TestMetricsAndSignals:
    def _build_bench_df(self):
        return pd.DataFrame(
            [
                {"chip": "RTX 5070", "benchmark_name": "Time Spy", "score": 22500.0, "vram_gb": 12, "msrp_twd": 19990},
                {"chip": "RTX 5090", "benchmark_name": "Time Spy", "score": 48500.0, "vram_gb": 32, "msrp_twd": 71990},
            ]
        )

    def test_pdr_consistent_median_formula_and_all_four_signals(self):
        """驗證分子分母皆採每日中位數口徑，且四種燈號（含缺貨與資料不足）觸發正確。"""
        base = dt.date(2026, 10, 1)
        rows = []

        # 1. SKU A (🟢): 60 天平盤 20,000，最後一天降到 18,400（PDR = -7.8% <= -5%），有現貨，CPP 優於同級
        for d in range(60):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            prices = [18200, 18400, 18600] if d == 59 else [19800, 20000, 20200]
            for store, p in zip(["原價屋", "欣亞數位", "PChome 24h"], prices):
                rows.append(clean_quote_record(qdate, store, "微星 RTX 5070 12G VENTUS 3X OC", p, "in_stock"))

        # 2. SKU B (🟡 缺貨): 60 天平盤 20,000，最後一天降到 18,000 但全通路缺貨 -> 必須是 🟡 而非 🟢
        for d in range(60):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            p = 18000 if d == 59 else 20000
            st_status = "out_of_stock" if d == 59 else "in_stock"
            rows.append(clean_quote_record(qdate, "原價屋", "華碩 PRIME-RTX5070-O12G", p, st_status))

        # 3. SKU C (🔴): 60 天平盤 21,000，最後一天漲到 23,000（PDR > +5%）
        for d in range(60):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            p = 23000 if d == 59 else 21000
            rows.append(clean_quote_record(qdate, "原價屋", "華碩 TUF-RTX5070-O12G-GAMING", p, "in_stock"))

        # 4. SKU D (⚪): 只有 20 天資料（< 45 天）
        for d in range(40, 60):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            rows.append(clean_quote_record(qdate, "原價屋", "技嘉 RTX 5070 GAMING OC 12G", 19000, "in_stock"))

        df = pd.DataFrame(rows)
        eval_df = evaluate_all_skus(df, self._build_bench_df())
        sig_map = dict(zip(eval_df["sku_key"], eval_df["signal"]))

        assert sig_map["MSI RTX 5070 VENTUS 3X OC 12GB"] == SIGNAL_BUY
        assert sig_map["ASUS RTX 5070 PRIME OC 12GB"] == SIGNAL_HOLD
        assert sig_map["ASUS RTX 5070 TUF GAMING OC 12GB"] == SIGNAL_WAIT
        assert sig_map["GIGABYTE RTX 5070 GAMING OC 12GB"] == SIGNAL_INSUFFICIENT

        # 驗證同口徑：若市場完全沒降價（每天三通路皆為 19500/20000/20500），PDR 必須精確為 0.0%
        flat_rows = []
        for d in range(50):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            for store, p in zip(["原價屋", "欣亞數位", "PChome 24h"], [19500, 20000, 20500]):
                flat_rows.append(clean_quote_record(qdate, store, "微星 RTX 5070 12G VENTUS 3X OC", p, "in_stock"))
        flat_eval = evaluate_all_skus(pd.DataFrame(flat_rows), self._build_bench_df())
        assert flat_eval.iloc[0]["pdr_pct"] == pytest.approx(0.0, abs=1e-6)


class TestScrapersDatabaseAndBacktest:
    def test_coolpc_html_parser(self):
        sample_html = """
        <html><body>
        <select name="n12">
            <option>華碩 PRIME-RTX5060-O8G(2565MHz/雙風扇), $10990 ★</option>
            <option disabled>微星 RTX 5090 32G VENTUS 3X OC, $74990</option>
            <option>技嘉 RTX 5070 Ti GAMING OC 16G, $28990</option>
            <option>華碩 TUF-RTX5080-O16G-GAMING 限組裝, $38990</option>
        </select>
        </body></html>
        """
        raw_cnt, records = parse_coolpc_html(sample_html, "2026-12-04")
        assert raw_cnt == 4
        # 5060 / 5070 Ti / 5080(限組裝) / 5090 全數正確獨立解析為 4 筆
        assert len(records) == 4
        chips = {r["chip"] for r in records}
        assert chips == {"RTX 5060", "RTX 5070 Ti", "RTX 5080", "RTX 5090"}
        rec_5090 = [r for r in records if r["chip"] == "RTX 5090"][0]
        assert rec_5090["stock_status"] == "out_of_stock"
        rec_5080 = [r for r in records if r["chip"] == "RTX 5080"][0]
        assert rec_5080["sale_type"] == "bundle_only"

    def test_sinya_api_prods_parser(self):
        sample_items = [
            {"diy_id": "5", "prod_id": "T0009019", "sortPrice": 0, "prod_name": "GeForce RTX 5090", "stockText": ""},
            {
                "diy_id": "5",
                "prod_id": "215564",
                "sortPrice": 16990,
                "prod_name": '【組裝價】PNY RTX 5060 8G OC Dual Fan<font color="#ff0000">限搭機</font>',
                "stockText": "",
            },
            {
                "diy_id": "5",
                "prod_id": "219001",
                "sortPrice": 31990,
                "prod_name": "微星 MSI RTX 5070 12G VENTUS 3X OC 顯示卡",
                "stockText": "",
            },
            {
                "diy_id": "98",
                "prod_id": "230171",
                "sortPrice": 62490,
                "prod_name": "【精選遊戲主機】RTX 5070 套裝電腦",
                "stockText": "",
            },
        ]
        raw_cnt, records = parse_sinya_api_prods(sample_items, "2026-12-04")
        assert raw_cnt == 2
        assert len(records) == 2
        by_chip = {r["chip"]: r for r in records}
        assert by_chip["RTX 5060"]["sale_type"] == "bundle_only"
        assert by_chip["RTX 5070"]["sale_type"] == "retail_single"
        assert by_chip["RTX 5070"]["source_url"] == "https://www.sinya.com.tw/prod/219001"

    def test_stonks_product_history_parser(self):
        base_dt = dt.date(2026, 12, 1)
        t1 = int(dt.datetime(2026, 11, 20, 12, 0).timestamp())
        t2 = int(dt.datetime(2026, 11, 25, 12, 0).timestamp())
        t3 = int(dt.datetime(2026, 12, 1, 12, 0).timestamp())
        payload = {
            "id": 261954,
            "kinds": [
                {"kind": "", "runs": [{"s": t1, "e": t2, "p": 16590}, {"s": t2 + 86400, "e": t3, "p": 17590}]},
                {"kind": "搭機", "runs": [{"s": t1, "e": t1, "p": 15990}]},
            ],
            "events": [
                {"t": t1, "kind": "", "text": "｛華碩 ATS-RTX5060-O8G｝2595MHz/三風扇, $16590"},
            ],
        }
        recs = parse_stonks_product_history(
            pid=261954,
            fallback_title="華碩 ATS-RTX5060-O8G",
            history_payload=payload,
            start_date=dt.date(2026, 11, 20),
            end_date=base_dt,
        )
        retail = [r for r in recs if r["sale_type"] == "retail_single"]
        bundle = [r for r in recs if r["sale_type"] == "bundle_only"]
        assert len(retail) == 12
        assert len(bundle) == 1
        assert retail[0]["data_source"] == "pc_stonks"
        assert retail[0]["source_url"] == "https://pc.stonks.tw/history.html?product=261954"

    def test_csv_history_import(self):
        csv_text = (
            "quote_date,store,raw_title,price_twd,stock_status,source_url\n"
            "2026-11-01,比價網,華碩 PRIME-RTX5060-O8G 顯示卡,17200,in_stock,https://example.tw/1\n"
            "2026-11-02,比價網,微星 RTX 5060 Ti 16G VENTUS,21900,in_stock,https://example.tw/2\n"
            "2026-11-03,比價網,技嘉 RTX 5070 Ti SUPER 16G GAMING OC,36900,in_stock,https://example.tw/3\n"
        )
        recs = parse_history_csv(io.StringIO(csv_text))
        assert len(recs) == 3
        assert {r["chip"] for r in recs} == {"RTX 5060", "RTX 5060 Ti", "RTX 5070 Ti SUPER"}
        assert all(r["data_source"] == "csv_import" for r in recs)

    def test_end_to_end_db_seed_metrics_and_backtest(self, tmp_path):
        db_file = tmp_path / "test_gpu.db"
        init_db(db_file)
        sim_records = generate_simulated_history(end_date=dt.date(2026, 12, 4))
        real_url_recs = [r for r in sim_records if "[異常檢測示範]" not in r["raw_title"]]
        assert all(r["source_url"].startswith("https://") and "example.tw" not in r["source_url"] and "DEMO" not in r["source_url"] for r in real_url_recs)
        assert all("/prod/" in r["source_url"] for r in real_url_recs if r["store"] == "PChome 24h")
        written = upsert_quotes(sim_records, db_file)
        assert written > 1000

        quotes_df = load_quotes(db_file)
        bench_df = load_benchmarks(db_file)
        assert len(bench_df) == 10

        eval_df = evaluate_all_skus(quotes_df, bench_df)
        signals_present = set(eval_df["signal"].unique())
        # 模擬資料應完整覆蓋全部四種燈號
        assert {SIGNAL_BUY, SIGNAL_HOLD, SIGNAL_WAIT, SIGNAL_INSUFFICIENT}.issubset(signals_present)

        # 驗證每日序列建立
        s_df = build_daily_sku_series(quotes_df, eval_df.iloc[0]["sku_key"])
        assert not s_df.empty and "ma60" in s_df.columns

        # 驗證 Walk-Forward 回測與門檻敏感度分析
        bt_df, summary = run_walk_forward_backtest(quotes_df, bench_df, horizon_days=14)
        assert not bt_df.empty
        assert summary["total_evaluated"] > 0
        assert summary["buy_count"] > 0

        sens_df = run_threshold_sensitivity(quotes_df, bench_df, thresholds=[3.0, 5.0, 7.0], horizon_days=14)
        assert len(sens_df) == 3

    def test_gpu_tier_ladder_contains_nvidia_and_amd(self):
        brands = {item["brand"] for item in GPU_TIER_LADDER}
        assert brands == {"NVIDIA", "AMD"}
        models = {item["model"] for item in GPU_TIER_LADDER}
        assert {"RTX 5090", "RTX 5060", "RX 9070 XT", "RX 9060 XT"}.issubset(models)
        assert all(item["score"] > 0 for item in GPU_TIER_LADDER)

    def test_cross_store_series_alignment_and_120d_fallback(self):
        # 1) INNO3D X2 vs TWIN X2, ZOTAC Twin Edge / SOLO, LEADTEK WinFast, PChome GAMING OC, and PSU bundle
        inno_sinya = clean_quote_record("2026-12-05", "欣亞數位", "映眾 INNO3D RTX 5060 8GB GDDR7 X2 V2", 15490)
        inno_coolpc = clean_quote_record("2026-12-05", "原價屋", "INNO3D RTX5060 TWIN X2(2497MHz/雙風扇)", 15490)
        assert inno_sinya["sku_key"] == inno_coolpc["sku_key"] == "INNO3D RTX 5060 TWIN X2 8GB"

        zotac_te = clean_quote_record("2026-12-05", "PChome 24h", "GAMING GeForce RTX 5060 Twin Edge OC 8G 顯示卡", 16290)
        zotac_solo = clean_quote_record("2026-12-05", "PChome 24h", "GAMING GeForce RTX 5060 SOLO 8G 顯示卡", 15490)
        giga_pchome = clean_quote_record("2026-12-05", "PChome 24h", "GeForce RTX 5070 GAMING OC 12G 顯示卡", 32990)
        leadtek = clean_quote_record("2026-12-05", "PChome 24h", "WinFast GEFORCE RTX 5060 TI HURRICANE 8G 顯示卡", 19990)
        psu_combo = clean_quote_record("2026-12-05", "欣亞數位", "【促銷】索泰 ZOTAC GAMING RTX 5060 Twin Edge OC+XPG 威剛 CORE PYLON II 650W 金牌電源", 17490)

        assert zotac_te["sku_key"] == "ZOTAC RTX 5060 TWIN EDGE OC 8GB"
        assert zotac_solo["sku_key"] == "ZOTAC RTX 5060 SOLO 8GB"
        assert giga_pchome["sku_key"] == "GIGABYTE RTX 5070 GAMING OC 12GB"
        assert leadtek["sku_key"] == "LEADTEK RTX 5060 Ti HURRICANE 8GB"
        assert psu_combo["sale_type"] == "bundle_only"

        # 2) 若最近 60 日曆天內因短暫缺貨僅剩 5 天，但 120 天內共累積 >= 45 天歷史，應自動回補均價並顯示累計天數
        rows = []
        end = dt.date(2026, 12, 5)
        for d in range(119, 60, -1):
            rows.append(clean_quote_record((end - dt.timedelta(days=d)).isoformat(), "原價屋", "微星 RTX5080 16G VENTUS 3X OC", 54000, "in_stock"))
        for d in range(4, -1, -1):
            rows.append(clean_quote_record((end - dt.timedelta(days=d)).isoformat(), "PChome 24h", "GeForce RTX 5080 16G VENTUS 3X OC 顯示卡", 52888, "in_stock"))

        bench_df = pd.DataFrame([{"chip": "RTX 5080", "score": 32800.0, "vram_gb": 16, "msrp_twd": 35990}])
        res = evaluate_all_skus(pd.DataFrame(rows), bench_df, window_days=60, min_valid_days=45)
        row = res.iloc[0]
        assert row["total_tracked_days"] == 64
        assert row["valid_days_60d"] == 60
        assert row["signal"] != SIGNAL_INSUFFICIENT

    def test_bundle_prefix_brand_isolation_and_bundle_summary(self):
        eagle = clean_quote_record("2026-12-07", "PChome 24h", "GeForce RTX5060 Ti EAGLEOC ICE-8GD 顯示卡", 19990)
        ventus = clean_quote_record("2026-12-07", "PChome 24h", "VENTUS GeForce RTX 5060 8GB 2X OC 顯示卡", 17590)
        apocalypse = clean_quote_record("2026-12-07", "原價屋", "｛ZOTAC RTX5070Ti 16GB 天啟 OC｝2572MHz/36cm/三風扇", 52990)
        combo_prefix = clean_quote_record("2026-12-07", "PChome 24h", "【顯卡+螢幕】 華碩 PRIME RTX 5070 Ti 16GB GDDR7 OC 超頻版 顯示卡 + ZenScreen MB169CK", 47990)
        combo_coolpc = clean_quote_record("2026-12-07", "原價屋", "限搭機｛技嘉 RTX5070Ti WINDFORCE OC SFF 16G｝2497MHz/31cm", 47990)
        psu_swap = clean_quote_record("2026-12-07", "PChome 24h", "索泰 RTX 5070 Twin Edge OC 顯示卡+技嘉 GP-UD750GM PSU", 35111)

        assert eagle["sku_key"] == "GIGABYTE RTX 5060 Ti EAGLE OC 8GB"
        assert ventus["brand"] == "MSI"
        assert apocalypse["sku_key"] == "ZOTAC RTX 5070 Ti APOCALYPSE OC 16GB"
        assert combo_prefix["brand"] == "ASUS" and combo_prefix["series"] == "PRIME OC"
        assert psu_swap["brand"] == "ZOTAC" and psu_swap["series"] == "TWIN EDGE OC"

        q_df = pd.DataFrame([apocalypse, combo_prefix, combo_coolpc])
        b_df = pd.DataFrame([{"chip": "RTX 5070 Ti", "score": 27800.0, "vram_gb": 16, "msrp_twd": 26990}])
        bsum = summarize_active_bundle_skus(q_df, b_df, exclude_sku_keys={apocalypse["sku_key"]})
        assert len(bsum) == 2
        assert "GIGABYTE RTX 5070 Ti WINDFORCE OC 16GB" in set(bsum["sku_key"])
        assert "ASUS RTX 5070 Ti PRIME OC 16GB" in set(bsum["sku_key"])

    def test_aibox_filter_and_120d_low_metrics(self):
        # 外接式顯示卡盒應被排除
        assert not is_standalone_gpu_product("技嘉 AORUS RTX 5090 AI BOX(2407MHz/外接式顯示卡/Thunderbolt 5)")
        assert clean_quote_record("2026-12-11", "原價屋", "｛技嘉 AORUS RTX 5090 AI BOX｝外接式顯示卡", 179990) is None

        # 驗證 120 天史低價、距史低價差、近 7 天漲跌與 search_text
        end = dt.date(2026, 12, 11)
        rows = [
            clean_quote_record((end - dt.timedelta(days=20)).isoformat(), "原價屋", "華碩 DUAL-RTX5060-O8G-WHITE 白色雙風扇", 15500, "in_stock"),
            clean_quote_record((end - dt.timedelta(days=8)).isoformat(), "原價屋", "華碩 DUAL-RTX5060-O8G-WHITE 白色雙風扇", 16800, "in_stock"),
            clean_quote_record(end.isoformat(), "原價屋", "華碩 DUAL-RTX5060-O8G-WHITE 白色雙風扇", 16000, "in_stock"),
        ]
        bench_df = pd.DataFrame([{"chip": "RTX 5060", "score": 13700.0, "vram_gb": 8, "msrp_twd": 10990}])
        res = evaluate_all_skus(pd.DataFrame(rows), bench_df, window_days=60, min_valid_days=45)
        r0 = res.iloc[0]
        assert int(r0["hist_low_price"]) == 15500
        assert int(r0["diff_from_hist_low"]) == 500
        assert int(r0["change_7d_twd"]) == -800
        assert "白色" in r0["search_text"]

    def test_app_meta_persistence_for_auto_refresh(self, tmp_path):
        db_file = tmp_path / "meta_test.db"
        init_db(db_file)
        assert get_meta("last_live_refresh_ts", db_path=db_file) is None
        set_meta("last_live_refresh_ts", "2026-12-11T22:55:00", db_path=db_file)
        assert get_meta("last_live_refresh_ts", db_path=db_file) == "2026-12-11T22:55:00"
        set_meta("last_live_refresh_ts", "2026-12-11T23:55:00", db_path=db_file)
        assert get_meta("last_live_refresh_ts", db_path=db_file) == "2026-12-11T23:55:00"
