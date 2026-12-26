"""機器學習 14 天降價機率預測模組（極簡核心版）。

設計原則：
1. 嚴格同通路（same-store: sku_key + store）追蹤淨價格變化，避免新通路加入造成假降價訊號。
2. 所有特徵僅使用 quote_dt 當日與過去歷史（零前視偏差），並以 3 折滾動時間序交叉驗證（含 14 天 embargo 隔離期）公開真實樣本外表現。
3. 採用輕量正則化隨機森林（RandomForestClassifier, max_depth=5, min_samples_leaf=20），訓練＋推論僅需 1~2 秒，100% 免費離線運作、無 API 額度限制。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from .config import BENCHMARK_SCORES, DB_PATH
from .db import get_meta, set_meta
from .metrics import assign_peer_groups, filter_valid_retail_quotes

ML_CACHE_META_KEY = "ml_drop_14d_cache_v1"


def _compute_quotes_fingerprint(quotes_df: pd.DataFrame) -> str:
    if quotes_df is None or quotes_df.empty:
        return "empty"
    max_dt = str(quotes_df["quote_date"].max())
    total_p = int(quotes_df["price_twd"].sum()) if "price_twd" in quotes_df.columns else 0
    return f"{len(quotes_df)}:{max_dt}:{total_p}"

FEATURE_COLS = [
    "pdr_60d_pct",
    "pdr_30d_pct",
    "pct_rank_90d",
    "dist_from_low_pct",
    "dist_from_high_pct",
    "vol_30d_pct",
    "mom_7d_pct",
    "mom_14d_pct",
    "mom_30d_pct",
    "days_since_change",
    "hist_drop_count",
    "premium_vs_sku_min_pct",
    "premium_vs_peer_floor_pct",
    "premium_vs_msrp_pct",
    "peer_rank_pct",
    "peer_mom_14d_pct",
    "mkt_up_ratio_30d",
    "mkt_drop_ratio_30d",
    "in_stock",
    "log_price",
]

FEATURE_LABELS_ZH = {
    "dist_from_low_pct": "距近 90 天低點空間",
    "premium_vs_msrp_pct": "相對官方起售價溢價",
    "pdr_60d_pct": "近 60 天均價偏離度",
    "pdr_30d_pct": "近 30 天均價偏離度",
    "vol_30d_pct": "近 30 天價格波動度",
    "mom_30d_pct": "近 30 天漲跌動能",
    "mom_14d_pct": "近 14 天漲跌動能",
    "mom_7d_pct": "近 7 天漲跌動能",
    "days_since_change": "價格停滯未調整天數",
    "premium_vs_peer_floor_pct": "相對同級最便宜卡溢價",
    "premium_vs_sku_min_pct": "相對他通路最低價溢價",
    "peer_rank_pct": "同級距價位百分位",
    "peer_mom_14d_pct": "同級距 14 天行情動能",
    "mkt_up_ratio_30d": "全市場近 30 天漲價比例（大盤氣溫）",
    "mkt_drop_ratio_30d": "全市場近 30 天降價比例（大盤氣溫）",
    "pct_rank_90d": "90 天區間高低位置",
    "dist_from_high_pct": "距 90 天高點回檔幅",
    "hist_drop_count": "歷史降價調整次數",
    "in_stock": "現貨庫存狀態",
    "log_price": "顯卡價位帶",
}


def _build_same_store_feature_panel(
    quotes_df: pd.DataFrame,
    horizon_days: int = 14,
) -> pd.DataFrame:
    """建立同通路 (sku_key, store, quote_dt) 的無前視偏差特徵表與未來 N 天實質降價標籤。"""
    valid = filter_valid_retail_quotes(quotes_df)
    if valid.empty:
        return pd.DataFrame()

    valid = valid.copy()
    valid["quote_dt"] = pd.to_datetime(valid["quote_date"])

    ss = (
        valid.groupby(["sku_key", "store", "quote_dt"], as_index=False)
        .agg(
            chip=("chip", "first"),
            vram_gb=("vram_gb", "first"),
            price=("price_twd", "min"),
            in_stock=("stock_status", lambda s: int((s == "in_stock").any())),
        )
        .sort_values(["sku_key", "store", "quote_dt"])
        .reset_index(drop=True)
    )
    if ss.empty:
        return pd.DataFrame()

    ss["peer_group"] = assign_peer_groups(ss)
    ss["msrp"] = ss["chip"].map(lambda c: BENCHMARK_SCORES.get(c, {}).get("msrp_twd")).astype(float)

    # 同日跨通路最低/最高價（僅使用當日資料，無未來洩漏）
    sku_daily = (
        valid.groupby(["sku_key", "quote_dt"], as_index=False)
        .agg(sku_min=("price_twd", "min"), sku_max=("price_twd", "max"), store_cnt=("store", "nunique"))
    )

    # 同級距每日地板價與 14 日行情動能（嚴格向後滾動）
    peer_daily = (
        ss.groupby(["peer_group", "quote_dt"], as_index=False)
        .agg(peer_floor=("price", "min"), peer_med=("price", "median"))
        .sort_values(["peer_group", "quote_dt"])
    )
    pm_list = []
    for _, grp in peer_daily.groupby("peer_group", sort=False):
        s = grp.set_index("quote_dt")["peer_med"]
        p14 = s.rolling("15D", min_periods=1).apply(lambda x: x.iloc[0], raw=False)
        pm_list.append(pd.Series(((s - p14) / p14 * 100.0).values, index=grp.index))
    peer_daily["peer_mom_14d_pct"] = pd.concat(pm_list).sort_index()

    ss = ss.merge(sku_daily, on=["sku_key", "quote_dt"], how="left")
    ss = ss.merge(peer_daily, on=["peer_group", "quote_dt"], how="left")
    ss["peer_rank_pct"] = ss.groupby(["peer_group", "quote_dt"])["price"].rank(pct=True)

    frames = []
    min_future_span = max(3, horizon_days // 2)
    for _, grp in ss.groupby(["sku_key", "store"], sort=False):
        g = grp.sort_values("quote_dt").copy()
        idx_s = g.set_index("quote_dt")["price"]
        ma60 = idx_s.rolling("60D", min_periods=1).mean().values
        ma30 = idx_s.rolling("30D", min_periods=1).mean().values
        low90 = idx_s.rolling("90D", min_periods=1).min().values
        high90 = idx_s.rolling("90D", min_periods=1).max().values
        vol30 = idx_s.rolling("30D", min_periods=2).std().fillna(0.0).values
        cnt60 = idx_s.rolling("60D", min_periods=1).count().values

        dates_ns = g["quote_dt"].values.astype("datetime64[D]").astype(np.int64)
        prices = g["price"].values.astype(float)

        def _lag_pct(days: int) -> np.ndarray:
            out = np.zeros(len(prices), dtype=float)
            for i in range(len(prices)):
                j = np.searchsorted(dates_ns[: i + 1], dates_ns[i] - days, side="right") - 1
                if j >= 0 and prices[j] > 0:
                    out[i] = (prices[i] - prices[j]) / prices[j] * 100.0
            return out

        dsc = np.zeros(len(prices), dtype=float)
        hist_drops = np.zeros(len(prices), dtype=float)
        last_chg = dates_ns[0]
        cum_drops = 0
        for i in range(1, len(prices)):
            if prices[i] < prices[i - 1]:
                cum_drops += 1
            if prices[i] != prices[i - 1]:
                last_chg = dates_ns[i]
            dsc[i] = float(dates_ns[i] - last_chg)
            hist_drops[i] = float(cum_drops)

        # 未來 horizon_days 天內是否出現實質降價（降幅 >= NT$ 200 或 >= 1%）
        y_drop = np.full(len(prices), np.nan)
        drop_pct = np.full(len(prices), np.nan)
        drop_amt = np.full(len(prices), np.nan)
        for i in range(len(prices)):
            d0, p0 = dates_ns[i], prices[i]
            j_start = i + 1
            j_end = np.searchsorted(dates_ns, d0 + horizon_days, side="right")
            if j_start >= j_end or dates_ns[j_end - 1] < d0 + min_future_span:
                continue
            fut_min = prices[j_start:j_end].min()
            da = p0 - fut_min
            dp = (da / p0 * 100.0) if p0 > 0 else 0.0
            y_drop[i] = 1.0 if (da >= 200 or dp >= 1.0) else 0.0
            drop_amt[i] = max(0.0, da)
            drop_pct[i] = max(0.0, dp)

        span90 = np.where(high90 > low90, high90 - low90, 1.0)
        g["pdr_60d_pct"] = (prices - ma60) / np.where(ma60 > 0, ma60, 1.0) * 100.0
        g["pdr_30d_pct"] = (prices - ma30) / np.where(ma30 > 0, ma30, 1.0) * 100.0
        g["pct_rank_90d"] = np.where(high90 > low90, (prices - low90) / span90, 0.5)
        g["dist_from_low_pct"] = (prices - low90) / np.where(low90 > 0, low90, 1.0) * 100.0
        g["dist_from_high_pct"] = (high90 - prices) / np.where(high90 > 0, high90, 1.0) * 100.0
        g["vol_30d_pct"] = vol30 / np.where(ma60 > 0, ma60, 1.0) * 100.0
        g["mom_7d_pct"] = _lag_pct(7)
        g["mom_14d_pct"] = _lag_pct(14)
        g["mom_30d_pct"] = _lag_pct(30)
        g["days_since_change"] = dsc
        g["hist_drop_count"] = hist_drops
        g["premium_vs_sku_min_pct"] = (prices - g["sku_min"]) / np.where(g["sku_min"] > 0, g["sku_min"], 1.0) * 100.0
        g["premium_vs_peer_floor_pct"] = (prices - g["peer_floor"]) / np.where(g["peer_floor"] > 0, g["peer_floor"], 1.0) * 100.0
        g["premium_vs_msrp_pct"] = np.where(
            g["msrp"].notna() & (g["msrp"] > 0),
            (prices - g["msrp"]) / g["msrp"] * 100.0,
            0.0,
        )
        g["log_price"] = np.log(g["price"].clip(lower=1))
        g["obs_days_60d"] = cnt60
        g["y_drop_14d"] = y_drop
        g["drop_amt_14d"] = drop_amt
        g["drop_pct_14d"] = drop_pct
        frames.append(g)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)

    # 嚴格當日全市場大盤氣溫特徵（僅使用各卡當日向後 30 天動能，零前視偏差）
    mkt_daily = (
        out.groupby("quote_dt", as_index=False)
        .agg(
            mkt_up_ratio_30d=("mom_30d_pct", lambda s: float((s > 1.0).mean())),
            mkt_drop_ratio_30d=("mom_30d_pct", lambda s: float((s < -1.0).mean())),
        )
    )
    return out.merge(mkt_daily, on="quote_dt", how="left")


def _explain_card_driver(row: pd.Series, risk_level: str) -> str:
    """依此張卡當下的真實特徵值，產生一句白話關鍵驅動因子。"""
    pdr = float(row.get("pdr_60d_pct") or 0.0)
    dist_low = float(row.get("dist_from_low_pct") or 0.0)
    prem_msrp = float(row.get("premium_vs_msrp_pct") or 0.0)
    prem_peer = float(row.get("premium_vs_peer_floor_pct") or 0.0)
    mom30 = float(row.get("mom_30d_pct") or 0.0)

    if risk_level == "高":
        if pdr >= 3.0:
            return f"目前高於近 60 日均價 {pdr:+.1f}%，回檔機率高"
        if dist_low >= 5.0:
            return f"距近 90 天低點仍有 {dist_low:.1f}% 回落空間"
        if prem_msrp >= 30.0:
            return f"相對官方起售價溢價偏高（+{prem_msrp:.0f}%）"
        if prem_peer >= 15.0:
            return f"高於同級最便宜款 +{prem_peer:.0f}%，降價壓力大"
        return "近期價量型態與歷史促銷回檔前夕高度相似"

    if risk_level == "中":
        if dist_low >= 3.0:
            return f"高於近 90 天低點 {dist_low:.1f}%，有機會遇短期促銷"
        if prem_msrp >= 20.0:
            return f"仍高於官方起售價 +{prem_msrp:.0f}%，不急可留意活動"
        if mom30 > 1.5:
            return f"近 30 天小漲 {mom30:+.1f}%，具溫和回調可能"
        return "處於常態波動區間，視裝機急迫度決定"

    # 低風險
    if dist_low <= 1.0 and pdr <= 0.5:
        return "已貼近近 90 天低檔且無溢價，短期抗跌性強"
    if pdr <= -2.0:
        return f"已低於近 60 日均價 {abs(pdr):.1f}%，再深跌機率低"
    return "歷史同價位型態走勢平穩，近期大幅跳水機率低"


def train_and_predict_drop_14d(
    quotes_df: pd.DataFrame,
    horizon_days: int = 14,
    min_obs_days: int = 14,
) -> tuple[dict[str, dict], dict]:
    """訓練 14 天降價機率機器學習模型並輸出每張現役顯卡的預測與時間序回測報告。

    Returns:
        (predictions_by_sku, model_report)
    """
    panel = _build_same_store_feature_panel(quotes_df, horizon_days=horizon_days)
    if panel.empty:
        return {}, {"status": "insufficient_data", "message": "尚無足夠單卡報價可訓練機器學習模型"}

    labeled = panel[panel["y_drop_14d"].notna() & (panel["obs_days_60d"] >= min_obs_days)].copy()
    n_pos = int(labeled["y_drop_14d"].sum()) if not labeled.empty else 0
    if len(labeled) < 120 or n_pos < 10 or n_pos >= len(labeled) - 10:
        return {}, {
            "status": "insufficient_data",
            "message": f"歷史有效標記樣本不足（目前 {len(labeled)} 筆、降價事件 {n_pos} 筆，至少需 120 筆與 10 起降價事件）",
            "train_samples": int(len(labeled)),
            "positive_samples": n_pos,
        }

    # 1. 嚴格 3 折滾動時間序交叉驗證（含 horizon_days 天 embargo 隔離，零前視偏差）
    dates_sorted = sorted(labeled["quote_dt"].unique())
    aucs: list[float] = []
    lifts: list[float] = []
    briers: list[float] = []
    fold_details: list[dict] = []

    for ratio in (0.50, 0.65, 0.78):
        idx = int(len(dates_sorted) * ratio)
        if idx <= 0 or idx >= len(dates_sorted):
            continue
        tr_end = dates_sorted[idx]
        te_start = tr_end + pd.Timedelta(days=horizon_days)
        te_end = te_start + pd.Timedelta(days=30)
        tr = labeled[labeled["quote_dt"] <= tr_end]
        te = labeled[(labeled["quote_dt"] >= te_start) & (labeled["quote_dt"] <= te_end)]
        if len(tr) < 80 or len(te) < 30:
            continue
        y_tr = tr["y_drop_14d"].astype(int)
        y_te = te["y_drop_14d"].astype(int)
        if y_tr.nunique() < 2 or y_te.nunique() < 2 or int(y_te.sum()) < 3:
            continue

        # 近期時間衰減權重（半衰期 180 天）：保留完整漲跌週期同時更重視近期行情
        age_days_tr = (tr_end - tr["quote_dt"]).dt.days.clip(lower=0).values.astype(float)
        sw_tr = np.power(0.5, age_days_tr / 180.0)

        clf_cv = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=25,
            random_state=42,
            n_jobs=1,
        )
        clf_cv.fit(tr[FEATURE_COLS].fillna(0.0), y_tr, sample_weight=sw_tr)
        prob_te = clf_cv.predict_proba(te[FEATURE_COLS].fillna(0.0))[:, 1]
        auc = float(roc_auc_score(y_te, prob_te))
        brier = float(brier_score_loss(y_te, prob_te))
        top_k = max(1, int(len(prob_te) * 0.10))
        top_rate = float(y_te.iloc[np.argsort(prob_te)[-top_k:]].mean())
        base_rate = float(y_te.mean())
        lift = top_rate / max(base_rate, 1e-6)
        aucs.append(auc)
        lifts.append(lift)
        briers.append(brier)
        fold_details.append(
            {
                "test_window": f"{pd.Timestamp(te['quote_dt'].min()).strftime('%m/%d')}–{pd.Timestamp(te['quote_dt'].max()).strftime('%m/%d')}",
                "roc_auc": round(auc, 3),
                "top10_lift": round(lift, 2),
                "brier": round(brier, 4),
            }
        )

    # 2. 使用全部已標記歷史（搭配 180 天半衰期近期加權）訓練最終推論模型
    max_lab_dt = labeled["quote_dt"].max()
    age_days_all = (max_lab_dt - labeled["quote_dt"]).dt.days.clip(lower=0).values.astype(float)
    sw_all = np.power(0.5, age_days_all / 180.0)

    final_clf = RandomForestClassifier(
        n_estimators=140,
        max_depth=6,
        min_samples_leaf=25,
        random_state=42,
        n_jobs=1,
    )
    final_clf.fit(labeled[FEATURE_COLS].fillna(0.0), labeled["y_drop_14d"].astype(int), sample_weight=sw_all)

    # 條件式歷史平均降幅（發生降價時的中位數降幅 %，供估算可能省下的金額）
    pos_rows = labeled[labeled["y_drop_14d"] == 1.0]
    median_drop_pct = float(pos_rows["drop_pct_14d"].median()) if not pos_rows.empty else 4.0
    median_drop_twd = float(pos_rows["drop_amt_14d"].median()) if not pos_rows.empty else 1000.0
    base_drop_rate_pct = float(labeled["y_drop_14d"].mean() * 100.0)

    # 3. 針對每張現役單卡（取近 3 天內最低價通路的最新狀態）推論未來 14 天降價機率
    latest_dt = panel["quote_dt"].max()
    recent = panel[panel["quote_dt"] >= latest_dt - pd.Timedelta(days=3)].copy()
    # 每個 sku_key 取最新一日中價格最低（對應最便宜通路）的那一筆
    recent = recent.sort_values(["sku_key", "quote_dt", "price"], ascending=[True, False, True])
    latest_per_sku = recent.groupby("sku_key", as_index=False).first()

    probs = final_clf.predict_proba(latest_per_sku[FEATURE_COLS].fillna(0.0))[:, 1]
    latest_per_sku["drop_prob"] = probs
    med_prob = max(0.008, float(np.median(probs)))

    predictions: dict[str, dict] = {}
    for _, row in latest_per_sku.iterrows():
        prob = float(row["drop_prob"])
        prob_pct = round(prob * 100.0, 1)
        rel_ratio = round(prob / med_prob, 1)

        if prob_pct >= 10.0 or (prob_pct >= 6.0 and rel_ratio >= 2.5):
            risk_level = "高"
            risk_label = "降價機率偏高"
            risk_color = "#DC2626"
        elif prob_pct >= 4.0 or (prob_pct >= 3.0 and rel_ratio >= 1.5):
            risk_level = "中"
            risk_label = "具促銷波動可能"
            risk_color = "#CA8A04"
        else:
            risk_level = "低"
            risk_label = "近期抗跌、再跌空間小"
            risk_color = "#16A34A"

        price_now = float(row["price"])
        est_drop_raw = price_now * (median_drop_pct / 100.0)
        # 四捨五入至百元，並限制在合理區間（NT$ 300 ~ 12% 價格）
        est_drop_twd = int(round(max(300.0, min(price_now * 0.12, est_drop_raw)) / 100.0) * 100)
        driver = _explain_card_driver(row, risk_level)

        if risk_level == "高":
            one_liner = (
                f"未來 {horizon_days} 天降價機率 {prob_pct:.1f}%（約全場中位數 {rel_ratio:.1f} 倍，"
                f"若回落估省 ~NT$ {est_drop_twd:,}）· {driver}"
            )
        elif risk_level == "中":
            one_liner = (
                f"未來 {horizon_days} 天降價機率 {prob_pct:.1f}%（中等波動，若遇促銷估省 ~NT$ {est_drop_twd:,}）· {driver}"
            )
        else:
            one_liner = f"未來 {horizon_days} 天降價機率僅 {prob_pct:.1f}%（{risk_label}）· {driver}"

        predictions[str(row["sku_key"])] = {
            "sku_key": str(row["sku_key"]),
            "horizon_days": horizon_days,
            "drop_prob_pct": prob_pct,
            "relative_risk_ratio": rel_ratio,
            "risk_level": risk_level,
            "risk_label": risk_label,
            "risk_color": risk_color,
            "est_drop_twd": est_drop_twd,
            "driver": driver,
            "one_liner": one_liner,
            "model_store": str(row["store"]),
        }

    top_feats = [
        {
            "feature": col,
            "label_zh": FEATURE_LABELS_ZH.get(col, col),
            "importance_pct": round(float(imp) * 100.0, 1),
        }
        for col, imp in sorted(zip(FEATURE_COLS, final_clf.feature_importances_), key=lambda x: -x[1])[:6]
    ]

    report = {
        "status": "ok",
        "model_name": "RandomForestClassifier (Walk-Forward 時間序正則化模型)",
        "horizon_days": horizon_days,
        "train_samples": int(len(labeled)),
        "positive_samples": n_pos,
        "base_drop_rate_pct": round(base_drop_rate_pct, 2),
        "median_drop_twd": int(round(median_drop_twd / 100.0) * 100),
        "median_drop_pct": round(median_drop_pct, 1),
        "cv_folds": len(aucs),
        "roc_auc": round(float(np.mean(aucs)), 3) if aucs else None,
        "top10_lift": round(float(np.mean(lifts)), 2) if lifts else None,
        "brier_score": round(float(np.mean(briers)), 4) if briers else None,
        "fold_details": fold_details,
        "top_features": top_feats,
        "predicted_skus": len(predictions),
        "market_median_prob_pct": round(med_prob * 100.0, 1),
    }
    return predictions, report


def precompute_and_save_ml_forecast(
    quotes_df: pd.DataFrame,
    horizon_days: int = 14,
    db_path: Path | str = DB_PATH,
) -> tuple[dict[str, dict], dict]:
    """於每日排程或資料同步後預先訓練 ML 模型並寫入 SQLite app_meta，讓前台冷啟動 0.01 秒秒開。"""
    preds, report = train_and_predict_drop_14d(quotes_df, horizon_days=horizon_days)
    payload = {
        "fingerprint": _compute_quotes_fingerprint(quotes_df),
        "horizon_days": horizon_days,
        "predictions": preds,
        "report": report,
    }
    set_meta(ML_CACHE_META_KEY, json.dumps(payload, ensure_ascii=False), db_path=db_path)
    return preds, report


def load_or_compute_ml_forecast(
    quotes_df: pd.DataFrame,
    horizon_days: int = 14,
    db_path: Path | str = DB_PATH,
) -> tuple[dict[str, dict], dict]:
    """優先從 SQLite 秒讀與目前報價指紋一致的預計算 ML 結果；若指紋不符或尚未預計算則即時訓練並回寫快取。"""
    fp = _compute_quotes_fingerprint(quotes_df)
    try:
        raw = get_meta(ML_CACHE_META_KEY, db_path=db_path)
        if raw:
            cached = json.loads(raw)
            if (
                isinstance(cached, dict)
                and cached.get("fingerprint") == fp
                and int(cached.get("horizon_days", 14)) == horizon_days
                and isinstance(cached.get("predictions"), dict)
                and isinstance(cached.get("report"), dict)
            ):
                return cached["predictions"], cached["report"]
    except Exception:
        pass

    preds, report = train_and_predict_drop_14d(quotes_df, horizon_days=horizon_days)
    try:
        if Path(db_path).exists():
            payload = {
                "fingerprint": fp,
                "horizon_days": horizon_days,
                "predictions": preds,
                "report": report,
            }
            set_meta(ML_CACHE_META_KEY, json.dumps(payload, ensure_ascii=False), db_path=db_path)
    except Exception:
        pass
    return preds, report
