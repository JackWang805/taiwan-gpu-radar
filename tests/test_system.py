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
    extract_card_length_cm,
    extract_chip,
    extract_cooling_type,
    extract_warranty_years,
    is_standalone_gpu_product,
    is_white_edition,
)
from gpu_tracker.config import (
    GPU_TIER_LADDER,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_INSUFFICIENT,
    SIGNAL_WAIT,
)
from gpu_tracker.db import init_db, load_benchmarks, load_quotes, load_store_health, save_store_health, upsert_quotes
from gpu_tracker.metrics import (
    build_chip_floor_series,
    build_daily_sku_series,
    build_store_daily_series,
    detect_market_alerts,
    evaluate_all_skus,
    summarize_active_bundle_skus,
)
from gpu_tracker.notifier import format_alerts_text
from gpu_tracker.scrapers import (
    ScrapeReport,
    parse_coolpc_html,
    parse_history_csv,
    parse_sinya_api_prods,
    parse_stonks_product_history,
)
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
        assert len(bench_df) == 14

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


class TestProductV2Upgrades:
    def test_amd_rx9000_extraction_and_hardware_specs(self):
        amd_rec = clean_quote_record(
            "2026-12-19",
            "原價屋",
            "藍寶石 極地 PURE RX 9070 XT 16G(3010MHz/32cm/三風扇/註五年)",
            23990,
        )
        assert amd_rec is not None
        assert amd_rec["brand"] == "SAPPHIRE"
        assert amd_rec["chip"] == "RX 9070 XT"
        assert amd_rec["series"] == "PURE"
        assert amd_rec["vram_gb"] == 16
        assert amd_rec["length_cm"] == 32.0
        assert amd_rec["cooling_type"] == "三風扇"
        assert amd_rec["warranty_years"] == 5
        assert is_white_edition(amd_rec["raw_title"])

        va_rec = clean_quote_record("2026-12-19", "PChome 24h", "AMD 超微 VASTARMOR 瀚鎧 RX9070XT 超合金 黑 顯示卡", 29990)
        assert va_rec is not None
        assert va_rec["brand"] == "VASTARMOR"
        assert va_rec["series"] == "SUPER ALLOY"

        # 欣亞應優先採用完整 image 網址而非單純檔名 prod_img
        _, sinya_recs = parse_sinya_api_prods(
            [
                {
                    "diy_id": "5",
                    "prod_id": "219288",
                    "sortPrice": 16888,
                    "prod_name": "映眾 INNO3D RTX 5060 X3 8G",
                    "stockText": "",
                    "prod_img": "s219288.png",
                    "image": "https://www.sinya.com.tw/upload/prod/s219288.png",
                }
            ],
            "2026-12-19",
        )
        assert len(sinya_recs) == 1
        assert sinya_recs[0]["image_url"] == "https://www.sinya.com.tw/upload/prod/s219288.png"

        assert extract_card_length_cm("微星 RTX 5070 12G VENTUS 2X(245mm/雙風扇/四年保)") == 24.5
        assert extract_cooling_type("技嘉 AORUS RTX 5090 XTREME WATERFORCE") == "水冷"
        assert extract_warranty_years("華碩 TUF 註冊5年保") == 5

    def test_vram_peer_group_split_fixes_5060ti_16gb_green_signal(self):
        """驗證 RTX 5060 Ti 8GB 與 16GB 分開計算同級 CPP，16GB 降價時能正確觸發 🟢 推薦入手。"""
        base = dt.date(2026, 10, 1)
        rows = []
        for d in range(60):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            # 8GB 版本維持較低價 19,500
            rows.append(clean_quote_record(qdate, "原價屋", "微星 RTX 5060 Ti 8G VENTUS 2X OC", 19500, "in_stock"))
            # 兩款 16GB 版本：一款平盤 27,000，另一款從 26,500 降到 24,500（PDR = -7.4% <= -5%）
            rows.append(clean_quote_record(qdate, "原價屋", "華碩 TUF RTX 5060 Ti 16G GAMING OC", 27000, "in_stock"))
            p_drop = 24500 if d == 59 else 26500
            rows.append(clean_quote_record(qdate, "原價屋", "技嘉 RTX 5060 Ti 16G WINDFORCE OC", p_drop, "in_stock"))

        bench_df = pd.DataFrame([{"chip": "RTX 5060 Ti", "score": 16400.0, "vram_gb": 16, "msrp_twd": 15590}])
        eval_df = evaluate_all_skus(pd.DataFrame(rows), bench_df)
        giga_16g = eval_df[eval_df["sku_key"] == "GIGABYTE RTX 5060 Ti WINDFORCE OC 16GB"].iloc[0]
        assert giga_16g["peer_group"] == "RTX 5060 Ti (16GB)"
        assert giga_16g["signal"] == SIGNAL_BUY
        assert giga_16g["cost_per_vram_gb"] == pytest.approx(24500 / 16, abs=0.2)

    def test_stonks_sold_out_is_not_marked_in_stock(self):
        t1 = int(dt.datetime(2026, 10, 1, 12, 0).timestamp())
        payload = {
            "id": 999,
            "kinds": [{"kind": "", "runs": [{"s": t1, "e": t1, "p": 169990}]}],
            "events": [{"t": t1, "kind": "", "text": "售完.供參考｛微星 RTX5090 32G GAMING TRIO OC｝"}],
        }
        recs = parse_stonks_product_history(
            pid=999,
            fallback_title="微星 RTX5090 32G GAMING TRIO OC",
            history_payload=payload,
            start_date=dt.date(2026, 10, 1),
            end_date=dt.date(2026, 10, 1),
        )
        assert len(recs) == 1
        assert recs[0]["stock_status"] == "out_of_stock"

    def test_strict_backtest_wait_drop_rate_vs_non_rise_rate(self):
        """驗證價格黏性持平 0% 時，實質下跌率 (<0%) 不得膨脹成 100%，而未再續漲率 (<=0%) 可區分。"""
        base = dt.date(2026, 8, 1)
        rows = []
        # 前 60 天 20,000，第 60 天起漲到 22,000 並一路持平到第 85 天（14 天後漲跌皆為 0.00%）
        for d in range(85):
            qdate = (base + dt.timedelta(days=d)).isoformat()
            p = 20000 if d < 60 else 22000
            rows.append(clean_quote_record(qdate, "原價屋", "微星 RTX 5070 12G VENTUS 3X OC", p, "in_stock"))

        bench_df = pd.DataFrame([{"chip": "RTX 5070", "score": 22500.0, "vram_gb": 12, "msrp_twd": 19990}])
        _, summ = run_walk_forward_backtest(pd.DataFrame(rows), bench_df, horizon_days=14)
        assert summ["wait_count"] > 0
        assert summ["wait_episodes"] == 1
        assert summ["wait_strict_drop_rate_pct"] == 0.0
        assert summ["wait_non_rise_rate_pct"] == 100.0

    def test_unbundled_alert_store_series_and_health_persistence(self, tmp_path):
        db_file = tmp_path / "v2.db"
        init_db(db_file)
        save_store_health([ScrapeReport(store="原價屋", success=True, cleaned_count=50)], db_path=db_file)
        health = load_store_health(db_path=db_file)
        assert health["原價屋"]["success"] is True
        assert health["原價屋"]["count"] == 50

        rows = [
            clean_quote_record("2026-12-18", "原價屋", "華碩 TUF-RTX5080-O16G-GAMING 限搭機", 58990),
            clean_quote_record("2026-12-19", "原價屋", "華碩 TUF-RTX5080-O16G-GAMING 顯示卡", 58990, "in_stock"),
            clean_quote_record("2026-12-19", "PChome 24h", "ASUS TUF RTX 5080 OC 16G 顯示卡", 59990, "in_stock"),
        ]
        q_df = pd.DataFrame(rows)
        b_df = pd.DataFrame([{"chip": "RTX 5080", "score": 32800.0, "vram_gb": 16, "msrp_twd": 35990}])
        eval_df = evaluate_all_skus(q_df, b_df)
        alerts = detect_market_alerts(q_df, eval_df)
        assert any(a["event_type"] == "unbundled" for a in alerts)
        assert "解除限搭機" in format_alerts_text(alerts, app_url="https://example.streamlit.app")

        st_df = build_store_daily_series(q_df, "ASUS RTX 5080 TUF GAMING OC 16GB")
        assert set(st_df["store"].unique()) == {"原價屋", "PChome 24h"}

    def test_v3_value_score_fps_and_chip_floor_series(self):
        rows = [
            clean_quote_record("2026-12-18", "原價屋", "微星 RTX 5070 12G VENTUS 2X OC", 30990, "in_stock"),
            clean_quote_record("2026-12-18", "欣亞數位", "技嘉 RTX 5070 12G WINDFORCE OC", 29500, "in_stock"),
            clean_quote_record("2026-12-19", "原價屋", "微星 RTX 5070 12G VENTUS 2X OC", 29990, "in_stock"),
            clean_quote_record("2026-12-19", "欣亞數位", "技嘉 RTX 5070 12G WINDFORCE OC", 28990, "in_stock"),
        ]
        q_df = pd.DataFrame(rows)
        b_df = pd.DataFrame([{"chip": "RTX 5070", "score": 22500.0, "vram_gb": 12, "msrp_twd": 19990}])
        ev = evaluate_all_skus(q_df, b_df)
        best = ev.sort_values("value_score", ascending=False).iloc[0]
        assert best["value_score"] == 100.0
        assert best["ai_value_score"] == 100.0
        assert int(best["fps_1440p"]) == 108
        assert "12V-2x6" in best["power_connector"]

        floor = build_chip_floor_series(q_df, "RTX 5070")
        assert len(floor) == 2
        assert list(floor["floor_price"]) == [29500, 28990]

        # 驗證 GTA 6 預估幀率與 8GB vs 16GB 顯存差異
        assert int(best["gta6_native_1440p"]) == 62
        assert int(best["gta6_fg_1440p"]) == 102
        assert best["gta6_upscaler"] == "DLSS 4"
        from gpu_tracker.config import estimate_gta6_fps
        g8 = estimate_gta6_fps("RTX 5060 Ti", 8)
        g16 = estimate_gta6_fps("RTX 5060 Ti", 16)
        assert g16["gta6_native_1440p"] > g8["gta6_native_1440p"]
        assert "8GB" in g8["gta6_badge"]
        assert estimate_gta6_fps("RX 9070 XT", 16)["gta6_upscaler"] == "FSR 4"

    def test_ai_advisor_alternatives_fallback_and_gemini_mock(self, monkeypatch):
        from gpu_tracker.ai_advisor import ask_gemini_verdict, find_best_alternatives

        rows = [
            clean_quote_record("2026-12-26", "原價屋", "微星 RTX 5070 12G VENTUS 2X OC", 30990, "in_stock"),
            clean_quote_record("2026-12-26", "欣亞數位", "藍寶石 PULSE RX 9070 XT 16G", 29990, "in_stock"),
            clean_quote_record("2026-12-26", "原價屋", "技嘉 RTX 5070 12G WINDFORCE OC", 28990, "in_stock"),
        ]
        q_df = pd.DataFrame(rows)
        b_df = pd.DataFrame(
            [
                {"chip": "RTX 5070", "score": 22500.0, "vram_gb": 12, "msrp_twd": 19990},
                {"chip": "RX 9070 XT", "score": 29800.0, "vram_gb": 16, "msrp_twd": 22990},
            ]
        )
        ev = evaluate_all_skus(q_df, b_df)
        msi_row = ev[ev["sku_key"] == "MSI RTX 5070 VENTUS 2X OC 12GB"].iloc[0]

        alts = find_best_alternatives(msi_row, ev, max_n=2)
        assert len(alts) == 2
        assert any(a["vendor"] == "AMD" for a in alts)

        # 1) 無 API Key 時自動降級至本地規則引擎，結構完整不報錯
        fb = ask_gemini_verdict(msi_row, alts, use_case="2K 遊戲", urgency="不急可等", api_key="")
        assert fb["source"] == "rule_fallback"
        assert 1.0 <= fb["score"] <= 10.0
        assert len(fb["pros"]) >= 1 and len(fb["cons"]) >= 1
        assert fb["alternative_tip"]

        # 2) 模擬 Gemini API 成功回傳結構化 JSON
        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"score": 7.6, "verdict": "可買，但有更香選擇", "one_liner": "行情合理，但同價位隔壁 RX 9070 XT 更超值。", "pros": ["DLSS 4+5 生態完整", "單卡現貨免搭機"], "cons": ["比 RX 9070 XT 貴 $1,000"], "alternative_tip": "可考慮藍寶石 RX 9070 XT (16GB) 省 $1,000 且效能更強。"}'
                                    }
                                ]
                            }
                        }
                    ]
                }

        monkeypatch.setattr("gpu_tracker.ai_advisor.requests.post", lambda *a, **kw: _FakeResp())
        res = ask_gemini_verdict(msi_row, alts, use_case="2K 遊戲", urgency="不急可等", api_key="AIza_TEST_KEY")
        assert res["source"].startswith("gemini:")
        assert res["score"] == 7.6
        assert res["verdict"] == "可買，但有更香選擇"

    def test_ml_drop_predictor_walk_forward_and_integration(self):
        from gpu_tracker.ai_advisor import build_rule_based_verdict
        from gpu_tracker.ml_predictor import train_and_predict_drop_14d

        # 1) 小樣本時應安全回傳 insufficient_data，不可崩潰
        tiny_df = pd.DataFrame(
            [
                {
                    "quote_date": "2026-12-01",
                    "store": "原價屋",
                    "brand": "ASUS",
                    "chip": "RTX 5070",
                    "series": "DUAL",
                    "vram_gb": 12,
                    "sku_key": "ASUS RTX 5070 DUAL 12GB",
                    "price_twd": 21990,
                    "sale_type": "retail_single",
                    "stock_status": "in_stock",
                    "anomaly_flag": 0,
                    "source_url": "",
                    "data_source": "live",
                    "raw_title": "ASUS RTX 5070 DUAL",
                }
            ]
        )
        preds_tiny, rep_tiny = train_and_predict_drop_14d(tiny_df)
        assert preds_tiny == {}
        assert rep_tiny["status"] == "insufficient_data"

        # 2) 建構 90 天多款同通路價格序列（含高溢價後回檔的規律），驗證無前視偏差訓練、機率範圍與 AI 整合
        rows = []
        base_dt = pd.Timestamp("2026-09-01")
        skus = [
            ("ASUS RTX 5070 PRIME 12GB", "ASUS", "RTX 5070", "PRIME", 12, 22990),
            ("MSI RTX 5070 VENTUS 12GB", "MSI", "RTX 5070", "VENTUS", 12, 21990),
            ("GIGABYTE RX 9070 XT GAMING 16GB", "GIGABYTE", "RX 9070 XT", "GAMING", 16, 25990),
            ("ASUS RTX 5060 DUAL 8GB", "ASUS", "RTX 5060", "DUAL", 8, 12990),
        ]
        for day in range(95):
            qdate = (base_dt + pd.Timedelta(days=day)).strftime("%Y-%m-%d")
            for sku_key, brand, chip, series, vram, base_p in skus:
                # 每 25 天出現一次先漲後回檔的真實週期，確保有足夠正/負樣本
                phase = day % 25
                if phase < 8:
                    price = base_p + 1800
                elif phase < 16:
                    price = base_p
                else:
                    price = base_p - 600
                rows.append(
                    {
                        "quote_date": qdate,
                        "store": "原價屋",
                        "brand": brand,
                        "chip": chip,
                        "series": series,
                        "vram_gb": vram,
                        "sku_key": sku_key,
                        "price_twd": price,
                        "sale_type": "retail_single",
                        "stock_status": "in_stock",
                        "anomaly_flag": 0,
                        "source_url": "",
                        "data_source": "pc_stonks",
                        "raw_title": sku_key,
                    }
                )

        syn_df = pd.DataFrame(rows)
        preds, report = train_and_predict_drop_14d(syn_df, horizon_days=14, min_obs_days=14)
        assert report["status"] == "ok"
        assert report["train_samples"] >= 120
        assert report["positive_samples"] >= 10
        assert len(report["top_features"]) == 6
        assert len(preds) == len(skus)

        sample_pred = preds["ASUS RTX 5070 PRIME 12GB"]
        assert 0.0 <= sample_pred["drop_prob_pct"] <= 100.0
        assert sample_pred["risk_level"] in ("高", "中", "低")
        assert sample_pred["est_drop_twd"] >= 300
        assert sample_pred["one_liner"]

        # 3) 確認 ML 高風險預測正確連動到 AI 買手評斷（降分並產生 ML 警告）
        dummy_row = pd.Series(
            {
                "sku_key": "ASUS RTX 5070 PRIME 12GB",
                "display_name": "華碩 ASUS｜RTX 5070 PRIME (12GB)",
                "chip": "RTX 5070",
                "peer_group": "RTX 5070",
                "vendor": "NVIDIA",
                "vram_gb": 12,
                "today_min_price": 24790,
                "best_store": "原價屋",
                "pdr_pct": 1.0,
                "price_diff_twd": 200,
                "price_percentile_120d": 50.0,
                "value_score": 75.0,
                "peer_rank": 1,
                "peer_count": 5,
                "diff_from_hist_low": 1800,
                "fps_4k": 60,
            }
        )
        high_ml = {
            "horizon_days": 14,
            "drop_prob_pct": 22.5,
            "relative_risk_ratio": 4.2,
            "risk_level": "高",
            "est_drop_twd": 1200,
        }
        v_plain = build_rule_based_verdict(dummy_row, [], use_case="2K 遊戲", urgency="不急可等", ml_pred=None)
        v_ml = build_rule_based_verdict(dummy_row, [], use_case="2K 遊戲", urgency="不急可等", ml_pred=high_ml)
        assert v_ml["has_ml"] is True
        assert v_ml["score"] < v_plain["score"]
        assert any("ML 預測" in c for c in v_ml["cons"])

        # 4) 驗證 RTX 50 獨佔 DLSS 5 GTA 6 幀率推估（AMD RX 9000 應為 None）
        from gpu_tracker.config import estimate_gta6_fps
        g5070 = estimate_gta6_fps("RTX 5070", 12)
        assert g5070["gta6_native_1440p"] < g5070["gta6_dlss5_1440p"] < g5070["gta6_fg_1440p"]
        g9070 = estimate_gta6_fps("RX 9070 XT", 16)
        assert g9070["gta6_dlss5_1440p"] is None

    def test_120d_vs_365d_low_split_and_ml_sqlite_precache(self, tmp_path):
        import time
        from gpu_tracker.db import init_db, load_benchmarks
        from gpu_tracker.metrics import evaluate_all_skus
        from gpu_tracker.ml_predictor import load_or_compute_ml_forecast, precompute_and_save_ml_forecast

        test_db = tmp_path / "test_cache.db"
        init_db(test_db)
        b_df = load_benchmarks(test_db)

        # 建立一筆 220 天前的早期特價 (19,990)，以及近 60 天穩定在 22,990~23,990 的序列
        rows = [
            {
                "quote_date": "2026-05-01",
                "store": "原價屋",
                "brand": "ASUS",
                "chip": "RTX 5070",
                "series": "PRIME",
                "vram_gb": 12,
                "sku_key": "ASUS RTX 5070 PRIME 12GB",
                "price_twd": 19990,
                "sale_type": "retail_single",
                "stock_status": "in_stock",
                "anomaly_flag": 0,
                "source_url": "",
                "data_source": "pc_stonks",
                "raw_title": "ASUS RTX 5070 PRIME",
            }
        ]
        base_dt = pd.Timestamp("2026-10-25")
        for d in range(60):
            rows.append(
                {
                    "quote_date": (base_dt + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
                    "store": "原價屋",
                    "brand": "ASUS",
                    "chip": "RTX 5070",
                    "series": "PRIME",
                    "vram_gb": 12,
                    "sku_key": "ASUS RTX 5070 PRIME 12GB",
                    "price_twd": 22990 if d < 59 else 22990,
                    "sale_type": "retail_single",
                    "stock_status": "in_stock",
                    "anomaly_flag": 0,
                    "source_url": "",
                    "data_source": "pc_stonks",
                    "raw_title": "ASUS RTX 5070 PRIME",
                }
            )
        q_df = pd.DataFrame(rows)
        ev = evaluate_all_skus(q_df, b_df)
        r0 = ev.iloc[0]
        # 近 120 天史低應為 22,990（不被 220 天前的 19,990 拉偏），全年史低則誠實保留 19,990
        assert int(r0["hist_low_price"]) == 22990
        assert int(r0["all_time_low_price"]) == 19990
        assert float(r0["price_percentile_120d"]) == 0.0

        # 驗證 ML 預計算寫入 SQLite 後可於毫秒級秒讀一致結果
        p1, rep1 = precompute_and_save_ml_forecast(q_df, horizon_days=14, db_path=test_db)
        t0 = time.perf_counter()
        p2, rep2 = load_or_compute_ml_forecast(q_df, horizon_days=14, db_path=test_db)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert p1 == p2 and rep1 == rep2
        assert elapsed_ms < 100.0
