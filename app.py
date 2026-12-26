"""顯卡買手雷達 v3.0 —— 極簡消費者導向台灣顯卡比價與買點助手。

設計靈感融合 BestValueGPU、PCPartPicker、CamelCamelCamel 與 Geizhals：
- 頂部極簡 3 分頁：🔍 找顯卡・看買點 ｜ 🏆 效能與超值總榜 ｜ 📊 演算法與資料透明度
- 正向直覺「超值分數 0～100 分」（條越長越划算）＋ 1080p/2K/4K 預估遊戲 FPS ＋ 供電接頭規格
- PCPartPicker 風格「同級最低入場線（不限品牌）」＋ CamelCamelCamel 風格「120 天價格位階溫度計」與 30D/90D/全部區間切換
- 公開前台預設純唯讀秒開，零多餘工程參數滑桿，所有回測與防坑紀錄收斂至透明度專頁
"""

from __future__ import annotations

import datetime as dt
import html
import json
import os
import threading
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from gpu_tracker.ai_advisor import ask_gemini_verdict, find_best_alternatives
from gpu_tracker.backtest import run_threshold_sensitivity, run_walk_forward_backtest
from gpu_tracker.ml_predictor import load_or_compute_ml_forecast, precompute_and_save_ml_forecast
from gpu_tracker.config import (
    CHIP_CONSUMER_SPECS,
    DB_PATH,
    DEFAULT_BUY_THRESHOLD_PCT,
    DEFAULT_PDR_WINDOW_DAYS,
    DEFAULT_WAIT_THRESHOLD_PCT,
    GPU_TIER_LADDER,
    MIN_VALID_DAYS_FOR_SIGNAL,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_INSUFFICIENT,
    SIGNAL_META,
    SIGNAL_WAIT,
    STORES,
    TARGET_CHIPS,
    estimate_gta6_fps,
)
from gpu_tracker.db import (
    get_meta,
    init_db,
    load_benchmarks,
    load_quotes,
    load_store_health,
    save_store_health,
    set_meta,
    upsert_quotes,
)
from gpu_tracker.metrics import (
    build_chip_floor_series,
    build_daily_sku_series,
    build_store_daily_series,
    detect_market_alerts,
    evaluate_all_skus,
    filter_valid_retail_quotes,
    summarize_active_bundle_skus,
)
from gpu_tracker.scrapers import parse_history_csv, scrape_all_stores, scrape_pc_stonks_history

st.set_page_config(
    page_title="顯卡買手雷達｜台灣顯卡超值排行與史低買點",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 極簡現代產品設計系統 CSS ====================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+TC:wght@400;500;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.9rem;
    padding-bottom: 2.2rem;
    padding-left: 2.0rem;
    padding-right: 2.0rem;
    max-width: 1380px;
}

div.stButton > button,
div.stLinkButton > a,
div[data-testid="stPopover"] > div > button {
    padding-left: 0.5rem !important;
    padding-right: 0.5rem !important;
    font-size: 0.85rem !important;
}

header[data-testid="stHeader"] {
    background: rgba(244, 246, 250, 0.9);
    backdrop-filter: blur(8px);
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.15rem;
}

/* 極簡單行品牌頂欄（不浪費首屏垂直高度） */
.slim-header {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1D4ED8 100%);
    color: #FFFFFF;
    padding: 0.95rem 1.4rem;
    border-radius: 14px;
    margin-bottom: 0.9rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    box-shadow: 0 8px 22px -10px rgba(15, 23, 42, 0.25);
}
.slim-brand {
    font-size: 1.28rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.01em;
}
.slim-sub {
    font-size: 0.82rem;
    color: #CBD5E1;
    margin-top: 0.12rem;
}
.slim-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
}
.h-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #F8FAFC;
}
.h-pill-live {
    background: rgba(16, 185, 129, 0.2);
    border-color: rgba(52, 211, 153, 0.4);
    color: #A7F3D0;
}

/* 精簡 KPI 卡片 */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 0.82rem 0.95rem;
    border-top: 3px solid var(--accent, #2563EB);
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    min-height: 116px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    margin-bottom: 0.22rem;
}
.kpi-value {
    font-size: clamp(0.95rem, 1.15vw, 1.24rem);
    font-weight: 800;
    color: #0F172A;
    line-height: 1.25;
    word-break: break-word;
}
.kpi-sub {
    font-size: 0.73rem;
    color: #64748B;
    margin-top: 0.24rem;
}

/* 今日精選卡片 */
.pick-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3.5px solid #16A34A;
    border-radius: 14px;
    padding: 0.9rem 1.0rem;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.4rem;
    min-height: 170px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.pick-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.32rem;
    margin-bottom: 0.35rem;
    flex-wrap: nowrap;
}
.pick-tag {
    font-size: 0.71rem;
    font-weight: 700;
    color: #15803D;
    background: #DCFCE7;
    padding: 2px 7px;
    border-radius: 999px;
    white-space: nowrap;
}
.score-badge {
    font-size: 0.71rem;
    font-weight: 800;
    color: #1D4ED8;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    padding: 2px 7px;
    border-radius: 999px;
    white-space: nowrap;
}
.pick-name {
    font-size: 0.94rem;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 0.3rem;
    line-height: 1.35;
}
.pick-price {
    font-size: 1.28rem;
    font-weight: 800;
    color: #16A34A;
}
.pick-store {
    font-size: 0.76rem;
    color: #475569;
    margin-left: 0.32rem;
}
.pick-save {
    font-size: 0.76rem;
    font-weight: 600;
    color: #475569;
    margin-top: 0.28rem;
}

/* 單卡焦點卡片 */
.spotlight-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 15px;
    padding: 1.15rem 1.35rem;
    margin: 0.5rem 0 0.85rem 0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}
.spotlight-header {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.65rem;
    margin-bottom: 0.55rem;
}
.spotlight-title {
    font-size: 1.22rem;
    font-weight: 800;
    color: #0F172A;
}
.spotlight-meta {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 0.2rem;
}
.spec-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.36rem;
    margin: 0.45rem 0 0.65rem 0;
}
.spec-pill {
    display: inline-flex;
    align-items: center;
    background: #F8FAFC;
    color: #334155;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 0.16rem 0.55rem;
    font-size: 0.75rem;
    font-weight: 600;
}
.fps-pill {
    background: #EFF6FF;
    color: #1E40AF;
    border-color: #BFDBFE;
}
.ai-pill {
    background: #ECFDF5;
    color: #065F46;
    border-color: #A7F3D0;
}
.advice-box {
    border-radius: 11px;
    padding: 0.75rem 0.98rem;
    font-size: 0.9rem;
    line-height: 1.55;
    border-left: 4px solid var(--accent, #2563EB);
    background: var(--bg-soft, #EFF6FF);
    color: #1E293B;
}

/* CamelCamelCamel 風格價格位階溫度計 */
.thermo-wrap {
    margin: 0.65rem 0 0.75rem 0;
    padding: 0.62rem 0.85rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
}
.thermo-labels {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.76rem;
    font-weight: 600;
    color: #475569;
    margin-bottom: 0.38rem;
    gap: 0.4rem;
    flex-wrap: wrap;
}
.thermo-track {
    position: relative;
    height: 9px;
    border-radius: 999px;
    background: linear-gradient(90deg, #16A34A 0%, #EAB308 50%, #DC2626 100%);
}
.thermo-dot {
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 17px;
    height: 17px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 3.5px solid #0F172A;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.35);
}

/* GTA 6 PC 預估幀率膠囊區塊（極簡夕陽配色點綴） */
.gta6-box {
    margin: 0.55rem 0 0.7rem 0;
    padding: 0.62rem 0.88rem;
    border-radius: 11px;
    background: linear-gradient(135deg, #FDF4FF 0%, #FFF7ED 100%);
    border: 1px solid #F5D0FE;
    border-left: 4px solid #C026D3;
}
.gta6-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.35rem;
}
.gta6-title {
    font-size: 0.82rem;
    font-weight: 800;
    color: #86198F;
}
.gta6-badge {
    font-size: 0.74rem;
    font-weight: 700;
    color: #9A3412;
    background: #FFEDD5;
    border: 1px solid #FDBA74;
    padding: 2px 8px;
    border-radius: 999px;
}
.gta6-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem 1.15rem;
    font-size: 0.79rem;
    color: #334155;
    line-height: 1.45;
}
.gta6-note {
    font-size: 0.7rem;
    color: #64748B;
    margin-top: 0.28rem;
}

/* 極簡 AI 買手評斷結果卡 */
.ai-verdict-card {
    margin: 0.55rem 0 0.75rem 0;
    padding: 0.9rem 1.15rem;
    border-radius: 13px;
    background: #FFFFFF;
    border: 1px solid #C7D2FE;
    border-left: 4px solid #4F46E5;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.08);
}
.ai-v-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.45rem;
}
.ai-v-title {
    font-size: 0.88rem;
    font-weight: 800;
    color: #312E81;
}
.ai-v-score {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 800;
    color: #FFFFFF;
}
.ai-v-oneliner {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.55rem;
}
.ai-v-list {
    margin: 0.2rem 0 0.5rem 0;
    padding-left: 1.1rem;
    font-size: 0.83rem;
    color: #334155;
    line-height: 1.55;
}
.ai-v-alt {
    padding: 0.45rem 0.72rem;
    border-radius: 9px;
    background: #F5F3FF;
    border: 1px solid #DDD6FE;
    font-size: 0.81rem;
    color: #4C1D95;
    font-weight: 600;
}
.ai-v-foot {
    margin-top: 0.35rem;
    font-size: 0.71rem;
    color: #64748B;
}

/* 極簡 ML 14 天降價機率預測條 */
.ml-forecast-strip {
    margin-top: 0.6rem;
    padding: 0.5rem 0.85rem;
    border-radius: 10px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3.5px solid var(--ml-accent, #2563EB);
    font-size: 0.82rem;
    color: #334155;
    line-height: 1.5;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem 0.55rem;
}
.ml-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    color: #FFFFFF;
}

.section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.95rem 0 0.5rem 0;
}

.guide-banner {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 11px;
    padding: 0.72rem 1rem;
    margin-bottom: 0.85rem;
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.5;
}

/* 分頁膠囊樣式 */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background: #E2E8F0;
    padding: 0.3rem;
    border-radius: 12px;
    margin-bottom: 0.85rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.46rem 1.05rem;
    font-weight: 600;
    font-size: 0.92rem;
    color: #475569;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #0F172A !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

div[data-testid="stDataFrame"], details[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

/* 頁尾通路健康狀態列 */
.product-footer {
    margin-top: 1.8rem;
    padding: 0.95rem 1.25rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    color: #475569;
    font-size: 0.8rem;
    line-height: 1.6;
}
.health-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.5rem;
}
.health-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #E2E8F0;
}

/* 極簡今日市場異動快報條（有事件才顯示） */
.alert-ticker {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem 0.65rem;
    background: linear-gradient(90deg, #ECFDF5 0%, #EFF6FF 100%);
    border: 1px solid #A7F3D0;
    border-radius: 11px;
    padding: 0.52rem 0.9rem;
    margin-bottom: 0.65rem;
    font-size: 0.82rem;
    color: #0F172A;
}
.alert-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 999px;
    padding: 0.14rem 0.62rem;
    font-size: 0.77rem;
    font-weight: 600;
    color: #1E293B;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 2.0rem !important;
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
    }
    .slim-brand { font-size: 1.12rem; }
    .stTabs [data-baseweb="tab-list"] {
        overflow-x: auto;
        flex-wrap: nowrap;
        scrollbar-width: none;
    }
    .stTabs [data-baseweb="tab"] {
        white-space: nowrap;
        padding: 0.4rem 0.78rem;
        font-size: 0.85rem;
    }
    div[data-testid="stImage"] img {
        max-height: 145px !important;
        width: auto !important;
        object-fit: contain !important;
        margin: 0 auto !important;
        display: block !important;
    }
    .spotlight-card {
        padding: 0.88rem 0.95rem !important;
    }
    .spotlight-title {
        font-size: 1.08rem !important;
    }
    .gta6-grid {
        grid-template-columns: 1fr !important;
        gap: 0.28rem !important;
    }
    .kpi-card, .pick-card {
        padding: 0.7rem 0.82rem !important;
        margin-bottom: 0.35rem !important;
    }
    div[data-testid="stHorizontalBlock"] {
        gap: 0.42rem !important;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

init_db()

# ==================== 環境設定與安全權限控管 ====================
def _get_config_val(key: str, default: str = "") -> str:
    env_val = os.environ.get(key)
    if env_val:
        return str(env_val).strip()
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


PUBLIC_APP_URL = _get_config_val("PUBLIC_APP_URL", "https://taiwan-gpu-radar.streamlit.app").rstrip("/")
ADMIN_PASSWORD = _get_config_val("ADMIN_PASSWORD", "")
GEMINI_API_KEY = _get_config_val("GEMINI_API_KEY", "")
GEMINI_MODEL = _get_config_val("GEMINI_MODEL", "gemini-flash-latest")
IS_LOCAL_ADMIN = _get_config_val("GPU_RADAR_LOCAL_ADMIN", "") == "1"

if "watchlist_skus" not in st.session_state:
    st.session_state["watchlist_skus"] = []
if "ai_verdict_req_count" not in st.session_state:
    st.session_state["ai_verdict_req_count"] = 0


def _get_db_version() -> float:
    try:
        return os.path.getmtime(DB_PATH)
    except OSError:
        return 0.0


@st.cache_data(ttl=300, show_spinner=False)
def _cached_load_data(db_ver: float, sources_tuple: tuple[str, ...], chips_tuple: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = db_ver
    return load_quotes(data_sources=list(sources_tuple), chips=list(chips_tuple)), load_benchmarks()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_evaluate(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
    ecommerce_cashback_pct: float,
) -> pd.DataFrame:
    q_df, b_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    return evaluate_all_skus(
        q_df,
        b_df,
        window_days=DEFAULT_PDR_WINDOW_DAYS,
        min_valid_days=MIN_VALID_DAYS_FOR_SIGNAL,
        buy_threshold_pct=DEFAULT_BUY_THRESHOLD_PCT,
        wait_threshold_pct=DEFAULT_WAIT_THRESHOLD_PCT,
        ecommerce_cashback_pct=ecommerce_cashback_pct,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_backtest(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
    horizon_days: int,
) -> tuple[pd.DataFrame, dict]:
    q_df, b_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    return run_walk_forward_backtest(
        q_df,
        b_df,
        horizon_days=horizon_days,
        min_valid_days=MIN_VALID_DAYS_FOR_SIGNAL,
        buy_threshold_pct=DEFAULT_BUY_THRESHOLD_PCT,
        wait_threshold_pct=DEFAULT_WAIT_THRESHOLD_PCT,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_sensitivity(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
    horizon_days: int,
) -> pd.DataFrame:
    q_df, b_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    return run_threshold_sensitivity(q_df, b_df, thresholds=[3.0, 5.0, 7.0], horizon_days=horizon_days)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_ml_forecast(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
) -> tuple[dict[str, dict], dict]:
    q_df, _ = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    return load_or_compute_ml_forecast(q_df, horizon_days=14)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_market_alerts(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
) -> list[dict]:
    q_df, _ = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    ev_df = _cached_evaluate(db_ver, sources_tuple, chips_tuple, 0.0)
    return detect_market_alerts(q_df, ev_df, big_drop_twd=1000)


@st.cache_resource
def _get_ai_verdict_store() -> dict:
    return {}


def _cached_ai_verdict(
    sku_key: str,
    as_of_date: str,
    today_min_price: int,
    use_case: str,
    urgency: str,
    has_key: bool,
    sku_payload_json: str,
    alts_json: str,
    ml_json: str = "",
) -> dict:
    """全站共用快取：成功評斷快取 6 小時，若 API 暫時異常僅短暫快取 15 秒避免鎖死。"""
    import time as _time

    cache_key = (sku_key, as_of_date, today_min_price, use_case, urgency, has_key)
    store = _get_ai_verdict_store()
    now_ts = _time.time()
    cached = store.get(cache_key)
    if cached and cached[0] > now_ts:
        return cached[1]

    sku_series = pd.Series(json.loads(sku_payload_json))
    alts = json.loads(alts_json)
    ml_pred = json.loads(ml_json) if ml_json else None
    result = ask_gemini_verdict(
        sku_series,
        alts,
        use_case=use_case,
        urgency=urgency,
        api_key=GEMINI_API_KEY if has_key else "",
        model=GEMINI_MODEL,
        ml_pred=ml_pred,
    )
    is_transient_err = has_key and not str(result.get("source", "")).startswith("gemini:")
    ttl_sec = 15.0 if is_transient_err else 21600.0
    if len(store) >= 400:
        store.clear()
    store[cache_key] = (now_ts + ttl_sec, result)
    return result


@st.cache_resource
def _get_refresh_lock() -> threading.Lock:
    return threading.Lock()


def _perform_live_sync(check_history_gap: bool = True) -> tuple[int, list, int]:
    gap_cnt = 0
    if check_history_gap:
        existing_dates = set(
            load_quotes(data_sources=["live", "pc_stonks", "csv_import"])["quote_date"].unique().tolist()
        )
        recent_expected = {(dt.date.today() - dt.timedelta(days=d)).isoformat() for d in range(1, 6)}
        if not recent_expected.issubset(existing_dates):
            gap_rep = scrape_pc_stonks_history(days_back=7)
            if gap_rep.success and gap_rep.records:
                gap_cnt = upsert_quotes(gap_rep.records)
    reports = scrape_all_stores(dt.date.today().isoformat())
    total = 0
    for rep in reports:
        if rep.success and rep.records:
            total += upsert_quotes(rep.records)
    save_store_health(reports)
    set_meta("last_live_refresh_ts", dt.datetime.now().isoformat(timespec="seconds"))
    fresh_q = load_quotes(data_sources=["live", "pc_stonks", "csv_import"])
    if not fresh_q.empty:
        precompute_and_save_ml_forecast(fresh_q, horizon_days=14)
    st.cache_data.clear()
    return total, reports, gap_cnt


SIGNAL_BG_SOFT = {
    SIGNAL_BUY: "#ECFDF5",
    SIGNAL_HOLD: "#FEFCE8",
    SIGNAL_WAIT: "#FEF2F2",
    SIGNAL_INSUFFICIENT: "#F1F5F9",
}

CHIP_USAGE_GUIDE = {
    "RTX 5060": "NVIDIA RTX 5060｜1080p 主流電競",
    "RTX 5060 Ti": "NVIDIA RTX 5060 Ti｜1080p / 入門 2K",
    "RTX 5060 Ti SUPER": "NVIDIA RTX 5060 Ti SUPER｜2K 甜品",
    "RTX 5070": "NVIDIA RTX 5070｜2K 3A 大作主力",
    "RTX 5070 Ti": "NVIDIA RTX 5070 Ti｜2K 極致 / 4K 入門",
    "RTX 5070 Ti SUPER": "NVIDIA RTX 5070 Ti SUPER｜4K 光追",
    "RTX 5080": "NVIDIA RTX 5080｜4K 高畫質光追",
    "RTX 5080 Ti": "NVIDIA RTX 5080 Ti｜次旗艦 4K",
    "RTX 5080 Ti SUPER": "NVIDIA RTX 5080 Ti SUPER｜4K / AI",
    "RTX 5090": "NVIDIA RTX 5090｜4K 旗艦 / 本地 AI",
    "RX 9060 XT": "AMD RX 9060 XT｜1080p / 入門 2K",
    "RX 9070": "AMD RX 9070｜16GB 大顯存 2K",
    "RX 9070 GRE": "AMD RX 9070 GRE｜2K 高性價比",
    "RX 9070 XT": "AMD RX 9070 XT｜2K 極致 / 4K 暢玩",
}

STOCK_ZH_MAP = {
    "in_stock": "✅ 現貨供應",
    "out_of_stock": "⚠️ 暫時缺貨",
    "bundle_only": "📦 僅限組裝",
}


def _render_kpi_card(label: str, value: str, sub: str = "", accent: str = "#2563EB") -> str:
    return (
        f"<div class='kpi-card' style='--accent:{accent};'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(value)}</div>"
        f"<div class='kpi-sub'>{html.escape(sub)}</div>"
        f"</div>"
    )


def _render_signal_badge(signal: str) -> str:
    meta = SIGNAL_META.get(signal, {"emoji": "⚪", "color": "#64748b"})
    bg = SIGNAL_BG_SOFT.get(signal, "#F1F5F9")
    return (
        f"<span style='display:inline-flex;align-items:center;gap:5px;padding:5px 13px;"
        f"border-radius:999px;background:{bg};color:{meta['color']};font-weight:700;"
        f"border:1.5px solid {meta['color']}55;font-size:0.9rem;'>"
        f"{meta['emoji']} {html.escape(signal)}</span>"
    )


def _render_price_thermometer(row: pd.Series) -> str:
    """CamelCamelCamel 風格近 120 天近期價格位階溫度計（同步補充全年史低參考）。"""
    low_p = int(row.get("hist_low_price", row["today_min_price"]))
    high_p = int(row.get("hist_high_price", row["today_min_price"]))
    all_low_p = int(row.get("all_time_low_price") or low_p)
    cur_p = int(row["today_min_price"])
    pct = float(row.get("price_percentile_120d", 0.0))
    pct_clamped = max(2.0, min(98.0, pct))
    if high_p <= low_p:
        pos_label = "💎 近 120 天價格穩定（正處近期最低價）"
    elif pct <= 20:
        pos_label = f"🟢 位於近 120 天低檔區（{pct:.0f}% 位階，貼近近期史低）"
    elif pct <= 60:
        pos_label = f"🟡 位於近 120 天中段區（{pct:.0f}% 位階）"
    else:
        pos_label = f"🔴 位於近 120 天高檔區（{pct:.0f}% 位階，近期偏貴）"
    all_low_hint = f"（全年最低 NT$ {all_low_p:,}）" if all_low_p < low_p else ""
    return (
        "<div class='thermo-wrap'>"
        "<div class='thermo-labels'>"
        f"<span>💎 近120天低 NT$ {low_p:,}{html.escape(all_low_hint)}</span>"
        f"<span><strong>{html.escape(pos_label)}</strong>（現價 NT$ {cur_p:,}）</span>"
        f"<span>📈 近120天高 NT$ {high_p:,}</span>"
        "</div>"
        "<div class='thermo-track'>"
        f"<div class='thermo-dot' style='left:{pct_clamped:.1f}%;'></div>"
        "</div>"
        "</div>"
    )


def _render_ml_forecast_strip(ml_pred: dict | None) -> str:
    """極簡 1 行機器學習 14 天降價機率預測條。"""
    if not ml_pred:
        return ""
    accent = str(ml_pred.get("risk_color") or "#2563EB")
    prob = float(ml_pred.get("drop_prob_pct") or 0.0)
    level = html.escape(str(ml_pred.get("risk_level") or "低"))
    one_liner = html.escape(str(ml_pred.get("one_liner") or ""))
    return (
        f"<div class='ml-forecast-strip' style='--ml-accent:{accent};'>"
        f"<span class='ml-pill' style='background:{accent};'>🤖 ML 14天降價機率 {prob:.1f}%（{level}）</span>"
        f"<span>{one_liner}</span>"
        "</div>"
    )


def _render_ai_verdict_card(result: dict) -> str:
    sc = float(result.get("score", 7.0))
    badge_bg = "#16A34A" if sc >= 8.0 else ("#CA8A04" if sc >= 6.4 else "#DC2626")
    verdict = html.escape(str(result.get("verdict") or ""))
    one_liner = html.escape(str(result.get("one_liner") or ""))
    pros_html = "".join(f"<li>✅ {html.escape(str(p))}</li>" for p in (result.get("pros") or []))
    cons_html = "".join(f"<li>⚠️ {html.escape(str(c))}</li>" for c in (result.get("cons") or []))
    alt_tip = html.escape(str(result.get("alternative_tip") or ""))
    src = str(result.get("source") or "")
    has_ml = bool(result.get("has_ml"))
    if src.startswith("gemini:"):
        ml_tag = "＋ML 降價預測" if has_ml else ""
        src_lbl = f"由 {src.replace('gemini:', 'Google ')}{ml_tag} 即時評斷（6 小時全站快取）"
    else:
        src_lbl = "由內建 ML 降價預測＋量化買手引擎即時評斷" if has_ml else "由內建量化買手規則引擎即時評斷"
    note = str(result.get("note") or "").strip()
    foot_txt = f"{src_lbl}" + (f" · {note}" if note else "")
    return (
        "<div class='ai-verdict-card'>"
        "<div class='ai-v-head'>"
        "<span class='ai-v-title'>✨ AI 買手評斷結論</span>"
        f"<span class='ai-v-score' style='background:{badge_bg};'>{sc:.1f} / 10 ｜ {verdict}</span>"
        "</div>"
        f"<div class='ai-v-oneliner'>{one_liner}</div>"
        f"<ul class='ai-v-list'>{pros_html}{cons_html}</ul>"
        f"<div class='ai-v-alt'>🔄 {alt_tip}</div>"
        f"<div class='ai-v-foot'>{html.escape(foot_txt)}</div>"
        "</div>"
    )


def _render_gta6_box(row: pd.Series) -> str:
    """渲染 GTA 6 PC 版（高畫質＋光追）原生、DLSS 4 / FSR 4 與 RTX 50 獨佔 DLSS 5 預估幀率卡片。"""
    if pd.isna(row.get("gta6_native_1440p")):
        return ""
    up = html.escape(str(row.get("gta6_upscaler") or "DLSS 4"))
    badge = html.escape(str(row.get("gta6_badge") or ""))
    dlss5_line = ""
    if pd.notna(row.get("gta6_dlss5_1440p")):
        dlss5_line = (
            f"<span><strong>✨ 開 DLSS 5（神經渲染＋多畫格）：</strong>"
            f"1080p ~{int(row['gta6_dlss5_1080p'])} ｜ 2K ~{int(row['gta6_dlss5_1440p'])} ｜ 4K ~{int(row['gta6_dlss5_4k'])} FPS</span>"
        )
    return (
        "<div class='gta6-box'>"
        "<div class='gta6-head'>"
        "<span class='gta6-title'>🌴 GTA 6 PC 版預估幀率（高畫質＋光追推估）</span>"
        f"<span class='gta6-badge'>{badge}</span>"
        "</div>"
        "<div class='gta6-grid'>"
        f"<span><strong>原生高畫質：</strong>1080p ~{int(row['gta6_native_1080p'])} ｜ 2K ~{int(row['gta6_native_1440p'])} ｜ 4K ~{int(row['gta6_native_4k'])} FPS</span>"
        f"<span><strong>開 {up}＋畫格生成：</strong>1080p ~{int(row['gta6_fg_1080p'])} ｜ 2K ~{int(row['gta6_fg_1440p'])} ｜ 4K ~{int(row['gta6_fg_4k'])} FPS</span>"
        f"{dlss5_line}"
        "</div>"
        "<div class='gta6-note'>※ GTA 6 PC 版尚未發售，為依算力與 VRAM 推估；DLSS 5 神經渲染（RTX 50 獨佔）以寫實光影為主，搭配多畫格生成仍具約 20%~30% 神經算力開銷。</div>"
        "</div>"
    )


def _build_spec_pills_html(row: pd.Series) -> str:
    pills: list[str] = []
    if pd.notna(row.get("fps_1440p")):
        pills.append(
            f"<span class='spec-pill fps-pill'>🎮 預估 FPS：1080p ~{int(row['fps_1080p'])} / 2K ~{int(row['fps_1440p'])} / 4K ~{int(row['fps_4k'])}</span>"
        )
    if pd.notna(row.get("length_cm")) and float(row["length_cm"]) > 0:
        pills.append(f"<span class='spec-pill'>📏 卡長 {float(row['length_cm']):.1f} cm</span>")
    if row.get("cooling_type"):
        pills.append(f"<span class='spec-pill'>🌀 {html.escape(str(row['cooling_type']))}</span>")
    if pd.notna(row.get("warranty_years")) and int(row["warranty_years"]) > 0:
        pills.append(f"<span class='spec-pill'>🛡️ {int(row['warranty_years'])} 年保固</span>")
    if pd.notna(row.get("recommended_psu_w")):
        pills.append(f"<span class='spec-pill'>⚡ 建議 {int(row['recommended_psu_w'])}W+</span>")
    if row.get("power_connector"):
        pills.append(f"<span class='spec-pill'>🔌 {html.escape(str(row['power_connector']))}</span>")
    if row.get("vendor") == "NVIDIA":
        pills.append("<span class='spec-pill ai-pill'>✨ 支援 DLSS 4 + DLSS 5 神經渲染</span>")
    elif row.get("vendor") == "AMD":
        pills.append("<span class='spec-pill ai-pill'>✨ 支援 FSR 4 AI 超解析</span>")
    if bool(row.get("is_white", False)):
        pills.append("<span class='spec-pill'>🎨 白色版</span>")
    return f"<div class='spec-row'>{''.join(pills)}</div>" if pills else ""


def _style_plotly(fig: go.Figure, height: int = 410) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 16, "r": 16, "t": 54, "b": 22},
        font={"family": "Inter, Noto Sans TC, sans-serif", "color": "#1E293B", "size": 13},
        title={"font": {"size": 15, "color": "#0F172A"}},
        xaxis={"showgrid": False, "linecolor": "#CBD5E1"},
        yaxis={"gridcolor": "#F1F5F9", "zerolinecolor": "#E2E8F0"},
    )
    return fig


def _slice_timeframe(df: pd.DataFrame, date_col: str, tf_choice: str) -> pd.DataFrame:
    if df.empty or tf_choice.startswith("全部"):
        return df
    days = 30 if "30" in tf_choice else 90
    dts = pd.to_datetime(df[date_col])
    cutoff = dts.max() - pd.Timedelta(days=days)
    return df.loc[dts >= cutoff].copy()


def _jump_to_sku(chip: str, sku_key: str) -> None:
    st.session_state["jump_chip"] = chip
    st.session_state["jump_sku"] = sku_key
    st.query_params["chip"] = chip
    st.query_params["sku"] = sku_key


# ==================== 極簡側邊欄（零多餘工程參數） ====================
with st.sidebar:
    st.markdown("### 🎯 快速篩選顯卡")

    vendor_choice = st.radio(
        "晶片陣營",
        options=["全部（NVIDIA + AMD）", "NVIDIA GeForce", "AMD Radeon"],
        index=0,
    )

    purpose_mode = st.radio(
        "評估視角",
        options=["🎮 遊戲超值（0~100 分）", "🤖 本地 AI（每 GB 顯存）"],
        index=0,
        help="遊戲模式依「效能 ÷ 價格」換算 0～100 超值分數（越高越划算）；本地 AI 模式依每 GB 顯存成本換算。",
    )
    is_ai_mode = purpose_mode.startswith("🤖")

    budget_choice = st.selectbox(
        "💰 預算上限",
        options=[
            "不限預算",
            "NT$ 20,000 以內（1080p 主流）",
            "NT$ 36,000 以內（2K 高畫質）",
            "NT$ 65,000 以內（4K 高階）",
        ],
        index=0,
    )
    budget_limit = {
        "不限預算": None,
        "NT$ 20,000 以內（1080p 主流）": 20000,
        "NT$ 36,000 以內（2K 高畫質）": 36000,
        "NT$ 65,000 以內（4K 高階）": 65000,
    }[budget_choice]

    keyword_query = st.text_input(
        "🔎 關鍵字快搜",
        value="",
        placeholder="例：白色、三風扇、16G、SFF",
    ).strip()

    with st.expander("🧩 裝機相容與電商回饋"):
        max_len_choice = st.selectbox(
            "📏 機殼最大卡長",
            options=["不限卡長", "≤ 26 cm（ITX 短卡）", "≤ 30 cm（緊湊機殼）", "≤ 33 cm（標準中塔）"],
            index=0,
        )
        max_len_cm = {
            "不限卡長": None,
            "≤ 26 cm（ITX 短卡）": 26.0,
            "≤ 30 cm（緊湊機殼）": 30.0,
            "≤ 33 cm（標準中塔）": 33.0,
        }[max_len_choice]

        cooling_filter = st.selectbox("🌀 散熱型態", options=["不限", "三風扇", "雙風扇", "單風扇", "水冷"], index=0)
        only_white = st.checkbox("🎨 只看白色系顯卡", value=False)
        ecommerce_cashback_pct = st.slider(
            "💳 PChome 刷卡回饋折算 (%)",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=1.0,
            help="將 PChome 24h 折算成實付到手價，與原價屋／欣亞現金價直接比價。",
        )

    is_admin_unlocked = IS_LOCAL_ADMIN
    with st.expander("🔐 管理員資料同步"):
        if not is_admin_unlocked and ADMIN_PASSWORD:
            entered_pw = st.text_input("管理員密碼", type="password", key="admin_pw_input")
            if entered_pw and entered_pw == ADMIN_PASSWORD:
                is_admin_unlocked = True
                st.success("已解鎖管理員模式")
            elif entered_pw:
                st.error("密碼錯誤")
        elif not is_admin_unlocked:
            st.caption("🛡️ 公開網站處於**安全唯讀模式**（由 GitHub Actions 每日定時自動抓價）。")

        if is_admin_unlocked:
            if st.button("🔄 立即抓取三大通路最新實價", type="primary", width="stretch"):
                with st.spinner("正在並行更新原價屋、欣亞、PChome 24h..."):
                    with _get_refresh_lock():
                        total, reports, _ = _perform_live_sync(check_history_gap=True)
                    for rep in reports:
                        (st.success if rep.success else st.warning)(f"{rep.store}：{len(rep.records)} 筆" if rep.success else f"{rep.store}：{rep.error}")
                    st.toast(f"已更新 {total} 筆今日實價", icon="✅")
            uploaded_csv = st.file_uploader("匯入外部歷史 CSV", type=["csv"])
            if uploaded_csv is not None:
                try:
                    cnt = upsert_quotes(parse_history_csv(uploaded_csv))
                    st.cache_data.clear()
                    st.success(f"成功匯入 {cnt} 筆！")
                except Exception as exc:
                    st.error(f"匯入失敗：{exc}")

    wl_count = len(st.session_state.get("watchlist_skus", []))
    if wl_count > 0:
        st.divider()
        st.caption(f"⭐ 我的比較清單：已收藏 **{wl_count} 張**顯卡")
        if st.button("🗑️ 清空比較清單", width="stretch"):
            st.session_state["watchlist_skus"] = []
            st.rerun()

# ==================== 載入資料與運算 ====================
active_sources = ["live", "pc_stonks", "csv_import"]
db_ver = _get_db_version()
sources_tuple = tuple(active_sources)
chips_tuple = tuple(TARGET_CHIPS)
quotes_df, benchmarks_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)

if quotes_df.empty:
    st.warning("目前資料庫尚無報價資料，請先執行 `python run_daily.py --stonks --live`。")
    st.stop()

latest_db_date = str(quotes_df["quote_date"].max())
tracked_total_days = int(quotes_df["quote_date"].nunique())

eval_df_all = _cached_evaluate(db_ver, sources_tuple, chips_tuple, float(ecommerce_cashback_pct))
ml_preds_map, ml_model_report = _cached_ml_forecast(db_ver, sources_tuple, chips_tuple)
eval_df = eval_df_all.copy()
if not eval_df.empty:
    latest_global_dt = pd.to_datetime(eval_df["as_of_date"]).max()
    eval_df = eval_df.loc[pd.to_datetime(eval_df["as_of_date"]) >= (latest_global_dt - pd.Timedelta(days=3))].copy()

bundle_only_df = summarize_active_bundle_skus(
    quotes_df,
    benchmarks_df,
    exclude_sku_keys=set(eval_df["sku_key"]) if not eval_df.empty else None,
)

# 套用篩選條件
if vendor_choice == "NVIDIA GeForce":
    eval_df = eval_df[eval_df["vendor"] == "NVIDIA"].copy() if not eval_df.empty else eval_df
    bundle_only_df = bundle_only_df[bundle_only_df["vendor"] == "NVIDIA"].copy() if not bundle_only_df.empty else bundle_only_df
elif vendor_choice == "AMD Radeon":
    eval_df = eval_df[eval_df["vendor"] == "AMD"].copy() if not eval_df.empty else eval_df
    bundle_only_df = bundle_only_df[bundle_only_df["vendor"] == "AMD"].copy() if not bundle_only_df.empty else bundle_only_df

if budget_limit is not None:
    if not eval_df.empty:
        eval_df = eval_df[eval_df["today_min_price"] <= budget_limit].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["today_min_price"] <= budget_limit].copy()

if max_len_cm is not None:
    if not eval_df.empty:
        eval_df = eval_df[eval_df["length_cm"].isna() | (eval_df["length_cm"] <= max_len_cm)].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["length_cm"].isna() | (bundle_only_df["length_cm"] <= max_len_cm)].copy()

if cooling_filter != "不限":
    if not eval_df.empty:
        eval_df = eval_df[eval_df["cooling_type"] == cooling_filter].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["cooling_type"] == cooling_filter].copy()

if only_white:
    if not eval_df.empty:
        eval_df = eval_df[eval_df["is_white"]].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["is_white"]].copy()

if keyword_query:
    tokens = [tok.lower() for tok in keyword_query.split() if tok.strip()]
    if tokens:
        if not eval_df.empty:
            eval_df = eval_df.loc[eval_df["search_text"].apply(lambda txt: all(t in str(txt) for t in tokens))].copy()
        if not bundle_only_df.empty:
            bundle_only_df = bundle_only_df.loc[bundle_only_df["search_text"].apply(lambda txt: all(t in str(txt) for t in tokens))].copy()

# 極簡單行品牌頂欄
st.markdown(
    f"""
    <div class="slim-header">
        <div>
            <div class="slim-brand">🎯 顯卡買手雷達</div>
            <div class="slim-sub">原價屋 · 欣亞數位 · PChome 24h 單卡即時比價與買點助手</div>
        </div>
        <div class="slim-pills">
            <span class="h-pill">RTX 50 × RX 9000</span>
            <span class="h-pill-live h-pill">● 現役單卡 {len(eval_df)} 款</span>
            <span class="h-pill">📅 {tracked_total_days} 天歷史（至 {latest_db_date}）</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if eval_df.empty and bundle_only_df.empty:
    st.info("目前篩選條件下找不到符合的顯示卡，請放寬左側預算、卡長或關鍵字篩選。")
    st.stop()

# ==================== 極簡 3 分頁主導覽 ====================
tab_buy, tab_rank, tab_trust = st.tabs(
    [
        "🔍 找顯卡・看買點",
        "🏆 效能與超值總榜",
        "📊 演算法與資料透明度",
    ]
)

score_col = "ai_value_score" if is_ai_mode else "value_score"
score_title = "AI 超值分" if is_ai_mode else "超值分數"

# ==================== TAB 1：找顯卡・看買點 ====================
with tab_buy:
    # 0. 今日市場異動快報（有綠燈／解禁單買／新史低／7天大降才顯示精簡一列，平盤時自動隱藏零干擾）
    market_alerts = _cached_market_alerts(db_ver, sources_tuple, chips_tuple)
    if market_alerts:
        visible_sku_set = set(eval_df["sku_key"]) if not eval_df.empty else set()
        shown_alerts = [a for a in market_alerts if a["sku_key"] in visible_sku_set][:3] or market_alerts[:3]
        chips_html = "".join(
            f"<span class='alert-chip'>{html.escape(str(a['badge']))} · {html.escape(str(a['display_name']))}（{html.escape(str(a['best_store']))} NT$ {int(a['today_min_price']):,}）</span>"
            for a in shown_alerts
        )
        more_txt = f" <span style='font-size:0.75rem;color:#475569;'>等共 {len(market_alerts)} 則今日異動</span>" if len(market_alerts) > 3 else ""
        st.markdown(
            f"<div class='alert-ticker'><strong>📢 今日市場異動快報：</strong>{chips_html}{more_txt}</div>",
            unsafe_allow_html=True,
        )

    # 1. 首屏直出：依使用者是否選擇「預算上限」智慧切換推卡邏輯
    if not eval_df.empty:
        if budget_limit is not None:
            # 預算導向模式：優先推薦「該預算甜蜜帶內效能最強＋高超值分＋現貨無溢價」的不同晶片代表卡
            in_stock_pool = eval_df[eval_df["has_retail_in_stock"] == True].copy()  # noqa: E712
            cand_pool = in_stock_pool if not in_stock_pool.empty else eval_df.copy()
            non_red = cand_pool[cand_pool["signal"] != SIGNAL_WAIT]
            if not non_red.empty:
                cand_pool = non_red
            sweet_floor = int(budget_limit * 0.55)
            sweet_pool = cand_pool[cand_pool["today_min_price"] >= sweet_floor]
            if len(sweet_pool) >= 2:
                cand_pool = sweet_pool
            sort_cols = (["vram_gb", score_col, "benchmark_score"] if is_ai_mode else ["benchmark_score", score_col])
            cand_pool = cand_pool.sort_values(sort_cols, ascending=[False] * len(sort_cols))
            # 優先每個同級距挑最划算的 1 張代表卡，讓新手一眼比較 3 種最佳組機方案
            dedup_picks = cand_pool.drop_duplicates(subset=["peer_group"], keep="first").head(3)
            if len(dedup_picks) < min(3, len(cand_pool)):
                rem = cand_pool[~cand_pool["sku_key"].isin(set(dedup_picks["sku_key"]))].head(3 - len(dedup_picks))
                picks_df = pd.concat([dedup_picks, rem], ignore_index=True)
            else:
                picks_df = dedup_picks
            picks_heading = f"🎯 NT$ {budget_limit:,} 預算內最強超值推薦 Top {len(picks_df)}"
        else:
            green_picks = eval_df[eval_df["signal"] == SIGNAL_BUY].sort_values([score_col, "pdr_pct"], ascending=[False, True]).head(3)
            if not green_picks.empty:
                picks_df = green_picks
                picks_heading = "🔥 今日超值買點（綠燈推薦 Top 3）"
            else:
                tracked_pool = eval_df[eval_df["total_tracked_days"] >= 30].copy()
                picks_df = (tracked_pool if not tracked_pool.empty else eval_df).sort_values(
                    ["pct_above_hist_low", score_col], ascending=[True, False]
                ).head(3)
                picks_heading = "💎 今日最貼近近 120 天史低精選（點擊直接看走勢）"

        st.markdown(f"<div class='section-title'>{picks_heading}</div>", unsafe_allow_html=True)
        p_cols = st.columns(len(picks_df))
        for idx_p, (col, (_, prow)) in enumerate(zip(p_cols, picks_df.iterrows())):
            v_sc = prow.get(score_col)
            sc_txt = f"{'AI分' if is_ai_mode else '超值'} {v_sc:.0f}/100" if pd.notna(v_sc) else ""
            diff_low = int(prow["diff_from_hist_low"])
            sub_txt = (
                "💎 正處近 120 天最低點！"
                if diff_low <= 0
                else f"距120天低 +NT$ {diff_low:,} · 2K ~{int(prow['fps_1440p'])} FPS"
                if pd.notna(prow.get("fps_1440p"))
                else f"距120天低 +NT$ {diff_low:,}"
            )
            tag_txt = "🟢 推薦入手" if prow["signal"] == SIGNAL_BUY else f"低點 ${int(prow['hist_low_price']):,}"
            with col:
                st.markdown(
                    f"""
                    <div class="pick-card">
                        <div class="pick-top-row">
                            <span class="pick-tag">{html.escape(tag_txt)}</span>
                            <span class="score-badge">{html.escape(sc_txt)}</span>
                        </div>
                        <div class="pick-name">{html.escape(str(prow['display_name']))}</div>
                        <div>
                            <span class="pick-price">NT$ {int(prow['today_min_price']):,}</span>
                            <span class="pick-store">{html.escape(str(prow['best_store']))}</span>
                        </div>
                        <div class="pick-save">{html.escape(sub_txt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("🔎 看走勢 →", key=f"jump_top_{idx_p}_{prow['sku_key']}", width="stretch"):
                    _jump_to_sku(str(prow["chip"]), str(prow["sku_key"]))
                    st.rerun()

    # 2. 直覺選卡器（晶片 ＋ 品牌 ＋ VRAM 快速篩選）
    st.markdown("<div class='section-title'>🔎 選擇顯卡查看買點與歷史價格</div>", unsafe_allow_html=True)
    eval_chips_set = set(eval_df["chip"].unique()) if not eval_df.empty else set()
    bundle_chips_set = set(bundle_only_df["chip"].unique()) if not bundle_only_df.empty else set()
    available_chips = [c for c in TARGET_CHIPS if c in eval_chips_set or c in bundle_chips_set]

    qp_chip = st.session_state.pop("jump_chip", None) or st.query_params.get("chip")
    qp_sku = st.session_state.pop("jump_sku", None) or st.query_params.get("sku")
    default_chip_idx = available_chips.index(qp_chip) if qp_chip in available_chips else 0

    col_f1, col_f2, col_f3 = st.columns([1.35, 0.85, 0.7])
    with col_f1:
        selected_chip = st.selectbox(
            "步驟 1：選擇顯卡晶片",
            options=available_chips,
            index=default_chip_idx,
            format_func=lambda c: CHIP_USAGE_GUIDE.get(c, c),
        )

    chip_sub_raw = eval_df[eval_df["chip"] == selected_chip] if not eval_df.empty else pd.DataFrame()
    chip_bundle_raw = bundle_only_df[bundle_only_df["chip"] == selected_chip] if not bundle_only_df.empty else pd.DataFrame()

    combined_brands = sorted(
        set(chip_sub_raw["brand_zh"].tolist() if not chip_sub_raw.empty else [])
        | set(chip_bundle_raw["brand_zh"].tolist() if not chip_bundle_raw.empty else [])
    )
    combined_vrams = sorted(
        {
            int(v)
            for v in (chip_sub_raw["vram_gb"].dropna().tolist() if not chip_sub_raw.empty else [])
            + (chip_bundle_raw["vram_gb"].dropna().tolist() if not chip_bundle_raw.empty else [])
        }
    )

    with col_f2:
        brand_sub_filter = st.selectbox("品牌", options=["全部品牌"] + combined_brands, index=0, key=f"b_{selected_chip}")
    with col_f3:
        if len(combined_vrams) > 1:
            vram_sub_filter = st.selectbox("顯存", options=["全部"] + [f"{v} GB" for v in combined_vrams], index=0, key=f"v_{selected_chip}")
        else:
            vram_sub_filter = "全部"
            v_lbl = f"{combined_vrams[0]} GB" if combined_vrams else "標準"
            st.selectbox("顯存", options=[v_lbl], index=0, disabled=True, key=f"vd_{selected_chip}")

    chip_sub_df = chip_sub_raw.copy()
    chip_bundle_df = chip_bundle_raw.copy()
    if brand_sub_filter != "全部品牌":
        if not chip_sub_df.empty:
            chip_sub_df = chip_sub_df[chip_sub_df["brand_zh"] == brand_sub_filter]
        if not chip_bundle_df.empty:
            chip_bundle_df = chip_bundle_df[chip_bundle_df["brand_zh"] == brand_sub_filter]
    if vram_sub_filter != "全部":
        tv = int(vram_sub_filter.replace(" GB", ""))
        if not chip_sub_df.empty:
            chip_sub_df = chip_sub_df[chip_sub_df["vram_gb"] == tv]
        if not chip_bundle_df.empty:
            chip_bundle_df = chip_bundle_df[chip_bundle_df["vram_gb"] == tv]
    if chip_sub_df.empty and chip_bundle_df.empty:
        chip_sub_df, chip_bundle_df = chip_sub_raw.copy(), chip_bundle_raw.copy()

    sku_label_map: dict[str, str] = {}
    for _, row in chip_sub_df.iterrows():
        spec_hint = f" · {row['cooling_type']}" if row.get("cooling_type") else ""
        sku_label_map[row["sku_key"]] = (
            f"{row['signal_emoji']} {row['display_name']}{spec_hint} —— NT$ {int(row['today_min_price']):,}（{row['best_store']}）"
        )
    for _, row in chip_bundle_df.iterrows():
        sku_label_map[row["sku_key"]] = f"🔒 [限搭機] {row['display_name']} —— NT$ {int(row['today_min_price']):,}（{row['best_store']}）"
    sku_options = list(sku_label_map.keys())
    default_sku_idx = sku_options.index(qp_sku) if qp_sku in sku_options else 0
    selected_sku = st.selectbox(
        f"步驟 2：選擇型號版本（共 {len(sku_options)} 款）",
        options=sku_options,
        index=default_sku_idx,
        format_func=lambda k: sku_label_map.get(k, k),
    )

    if st.query_params.get("chip") != selected_chip or st.query_params.get("sku") != selected_sku:
        st.query_params["chip"] = selected_chip
        st.query_params["sku"] = selected_sku

    share_query_str = "?" + urlencode({"chip": selected_chip, "sku": selected_sku})
    full_share_url = f"{PUBLIC_APP_URL}/{share_query_str}" if PUBLIC_APP_URL else ""

    is_bundle_selected = selected_sku in set(chip_bundle_df["sku_key"]) if not chip_bundle_df.empty else False
    selected_vram_for_floor: int | None = None

    if not is_bundle_selected:
        sku_row = eval_df[eval_df["sku_key"] == selected_sku].iloc[0]
        selected_vram_for_floor = int(sku_row["vram_gb"]) if pd.notna(sku_row["vram_gb"]) and len(combined_vrams) > 1 else None
        sig = sku_row["signal"]
        sig_color = SIGNAL_META[sig]["color"]
        sig_bg = SIGNAL_BG_SOFT[sig]
        stock_badge = "✅ 單卡現貨" if sku_row["has_retail_in_stock"] else "⚠️ 暫時缺貨"
        img_url = str(sku_row.get("image_url") or "").strip()
        sku_ml_pred = ml_preds_map.get(str(sku_row["sku_key"]))

        card_html = f"""
        <div class="spotlight-card">
            <div class="spotlight-header">
                <div>
                    <div class="spotlight-title">{html.escape(str(sku_row['display_name']))}</div>
                    <div class="spotlight-meta">
                        {stock_badge} · 最便宜：{html.escape(str(sku_row['best_store']))} · 更新：{sku_row['as_of_date']}
                    </div>
                </div>
                <div>{_render_signal_badge(sig)}</div>
            </div>
            {_build_spec_pills_html(sku_row)}
            {_render_gta6_box(sku_row)}
            {_render_price_thermometer(sku_row)}
            <div class="advice-box" style="--accent:{sig_color};--bg-soft:{sig_bg};">
                <strong>💬 買手結論：</strong>{html.escape(str(sku_row['advice']))}
            </div>
            {_render_ml_forecast_strip(sku_ml_pred)}
        </div>
        """
        if img_url:
            sp_img, sp_body = st.columns([0.9, 3.7])
            with sp_img:
                st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
                st.image(img_url, caption=str(sku_row["brand_zh"]), width="stretch")
            with sp_body:
                st.markdown(card_html, unsafe_allow_html=True)
        else:
            st.markdown(card_html, unsafe_allow_html=True)

        # 4 顆俐落行動按鈕（最低價通路 ＋ momo 一鍵查券價 ＋ 收藏比較 ＋ 複製小卡）
        in_wl = selected_sku in st.session_state["watchlist_skus"]
        momo_kw = f"{sku_row['brand']} {sku_row['chip']} {str(sku_row.get('series') or '').replace(' OC', '').strip()}".strip()
        momo_url = f"https://www.momoshop.com.tw/search/searchShop.jsp?{urlencode({'keyword': momo_kw})}"
        store_short = "PChome" if sku_row["best_store"] == "PChome 24h" else ("欣亞" if sku_row["best_store"] == "欣亞數位" else str(sku_row["best_store"]))
        act_c1, act_c2, act_c3, act_c4 = st.columns([1.75, 1.0, 0.85, 0.9])
        with act_c1:
            if sku_row.get("best_store_url"):
                cb_note = "折後" if ecommerce_cashback_pct > 0 and sku_row["best_store"] == "PChome 24h" else ""
                st.link_button(
                    f"🛒 {store_short} NT$ {int(sku_row['today_min_price']):,}{cb_note} ↗",
                    url=str(sku_row["best_store_url"]),
                    type="primary",
                    width="stretch",
                )
        with act_c2:
            st.link_button(
                "🛍️ momo 查價 ↗",
                url=momo_url,
                help=f"開啟 momo 購物網搜尋「{momo_kw}」即時售價、mo 幣與折價券",
                width="stretch",
            )
        with act_c3:
            if st.button("⭐ 已藏" if in_wl else "☆ 比較", key=f"wl_{selected_sku}", width="stretch"):
                if in_wl:
                    st.session_state["watchlist_skus"].remove(selected_sku)
                else:
                    if len(st.session_state["watchlist_skus"]) >= 4:
                        st.session_state["watchlist_skus"].pop(0)
                    st.session_state["watchlist_skus"].append(selected_sku)
                st.rerun()
        with act_c4:
            with st.popover("📋 小卡", width="stretch"):
                diff_txt = (
                    f"比近60天均價省 NT$ {abs(int(sku_row['price_diff_twd'])):,}"
                    if int(sku_row["price_diff_twd"]) < 0
                    else f"比近60天均價貴 NT$ {int(sku_row['price_diff_twd']):,}"
                )
                gta6_line = (
                    f"\n・GTA 6 預估(2K高畫質)：原生 ~{int(sku_row['gta6_native_1440p'])} FPS / 開 {sku_row.get('gta6_upscaler', 'DLSS 4')} ~{int(sku_row['gta6_fg_1440p'])} FPS"
                    + (f" / 開 DLSS 5 神經渲染 ~{int(sku_row['gta6_dlss5_1440p'])} FPS" if pd.notna(sku_row.get("gta6_dlss5_1440p")) else "")
                    if pd.notna(sku_row.get("gta6_native_1440p"))
                    else ""
                )
                share_text = (
                    f"【{sku_row['display_name']}】\n"
                    f"・今日最低：NT$ {int(sku_row['today_min_price']):,}（{sku_row['best_store']}）\n"
                    f"・買點評估：{sku_row['signal_label']}（{diff_txt}，{sku_row['pdr_pct']:+.1f}%）\n"
                    f"・120天史低：NT$ {int(sku_row['hist_low_price']):,}｜超值分數 {sku_row[score_col]:.0f}/100（同級第 {int(sku_row['peer_rank'])}/{int(sku_row['peer_count'])} 名）"
                    f"{gta6_line}"
                )
                if full_share_url:
                    share_text += f"\n・走勢連結：{full_share_url}"
                st.markdown("**點右上角複製，直接貼到 LINE / PTT / Discord 問單！**")
                st.code(share_text, language="text")

        if sku_row["best_store"] == "原價屋":
            st.caption(f"🧭 原價屋估價單無單品獨立連結：點開後展開「第 12 項 顯示卡」按 `Ctrl+F` 搜尋 `{sku_row['series'].replace(' OC', '')}` 即可定位。")

        # 極簡 AI 買手深度評斷（按一下才呼叫，全站 6 小時共用快取）
        ai_c1, ai_c2, ai_c3 = st.columns([1.15, 1.0, 1.35])
        with ai_c1:
            ai_use_case = st.selectbox(
                "你的用途",
                options=["1080p 遊戲", "2K 遊戲", "4K 遊戲", "本地 AI"],
                index=3 if is_ai_mode else 1,
                key=f"ai_uc_{selected_sku}",
                label_visibility="collapsed",
            )
        with ai_c2:
            ai_urgency = st.selectbox(
                "急迫度",
                options=["不急可等", "急著裝機"],
                index=0,
                key=f"ai_ug_{selected_sku}",
                label_visibility="collapsed",
            )
        with ai_c3:
            ask_ai_clicked = st.button("✨ 問 AI 值不值得買", key=f"ask_ai_{selected_sku}", width="stretch")

        ai_state_key = f"ai_res_{selected_sku}_{ai_use_case}_{ai_urgency}"
        if ask_ai_clicked:
            if st.session_state["ai_verdict_req_count"] >= 20 and ai_state_key not in st.session_state:
                st.warning("本次瀏覽已達 AI 查詢次數上限，重新整理頁面即可重試。")
            else:
                alts = find_best_alternatives(sku_row, eval_df_all, max_n=2)
                sku_clean_dict = {
                    k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                    for k, v in sku_row.to_dict().items()
                }
                with st.spinner("🤖 AI 買手正在比對 120 天歷史價、ML 降價機率、規格與同價位競品..."):
                    st.session_state[ai_state_key] = _cached_ai_verdict(
                        sku_key=str(sku_row["sku_key"]),
                        as_of_date=str(sku_row["as_of_date"]),
                        today_min_price=int(sku_row["today_min_price"]),
                        use_case=ai_use_case,
                        urgency=ai_urgency,
                        has_key=bool(GEMINI_API_KEY),
                        sku_payload_json=json.dumps(sku_clean_dict, ensure_ascii=False),
                        alts_json=json.dumps(alts, ensure_ascii=False),
                        ml_json=json.dumps(sku_ml_pred, ensure_ascii=False) if sku_ml_pred else "",
                    )
                    st.session_state["ai_verdict_req_count"] += 1

        if ai_state_key in st.session_state:
            st.markdown(_render_ai_verdict_card(st.session_state[ai_state_key]), unsafe_allow_html=True)

        # 4 張核心白話 KPI 卡（極簡對齊）
        diff_val = int(sku_row["price_diff_twd"])
        diff_sub = f"省 NT$ {abs(diff_val):,}（{sku_row['pdr_pct']:+.1f}%）" if diff_val < 0 else f"貴 NT$ {diff_val:,}（{sku_row['pdr_pct']:+.1f}%）"
        all_low_val = int(sku_row.get("all_time_low_price") or sku_row["hist_low_price"])
        hist_low_sub = (
            f"出現於 {sku_row['hist_low_date']} · 全年低 NT$ {all_low_val:,}"
            if all_low_val < int(sku_row["hist_low_price"])
            else f"出現於 {sku_row['hist_low_date']}（亦為全年最低）"
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(_render_kpi_card("今日最低入手價", f"NT$ {int(sku_row['today_min_price']):,}", f"最便宜：{sku_row['best_store']}", "#10B981"), unsafe_allow_html=True)
        k2.markdown(_render_kpi_card("近 120 天史低價", f"NT$ {int(sku_row['hist_low_price']):,}", hist_low_sub, "#2563EB"), unsafe_allow_html=True)
        k3.markdown(_render_kpi_card("近 60 天平均價", f"NT$ {sku_row['ma60_price']:,.0f}", diff_sub, "#64748B"), unsafe_allow_html=True)
        v_score_str = f"{sku_row[score_col]:.0f} / 100 分" if pd.notna(sku_row.get(score_col)) else "N/A"
        v_sub = f"{sku_row['peer_group']} 第 {int(sku_row['peer_rank'])}/{int(sku_row['peer_count'])} 名"
        if is_ai_mode and pd.notna(sku_row.get("cost_per_vram_gb")):
            v_sub += f" · NT$ {float(sku_row['cost_per_vram_gb']):,.0f}/GB"
        k4.markdown(_render_kpi_card(score_title, v_score_str, v_sub, "#7C3AED"), unsafe_allow_html=True)
    else:
        b_row = chip_bundle_df[chip_bundle_df["sku_key"] == selected_sku].iloc[0]
        selected_vram_for_floor = int(b_row["vram_gb"]) if pd.notna(b_row["vram_gb"]) and len(combined_vrams) > 1 else None
        st.markdown(
            f"""
            <div class="spotlight-card">
                <div class="spotlight-header">
                    <div>
                        <div class="spotlight-title">{html.escape(str(b_row['display_name']))}</div>
                        <div class="spotlight-meta">{html.escape(str(b_row['bundle_mode_label']))} · {html.escape(str(b_row['best_store']))} · {b_row['as_of_date']}</div>
                    </div>
                    <div>{_render_signal_badge(SIGNAL_HOLD)}</div>
                </div>
                {_build_spec_pills_html(b_row)}
                {_render_gta6_box(b_row)}
                <div class="advice-box" style="--accent:#CA8A04;--bg-soft:#FEFCE8;">
                    <strong>💬 買手結論：</strong>此型號目前僅提供「{html.escape(str(b_row['bundle_mode_label']))}」（NT$ {int(b_row['today_min_price']):,}），尚未開放單買。建議參考下方同晶片「最低單卡入場線」或等解禁單買。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if b_row.get("best_store_url"):
            st.link_button(f"🛒 查看 {b_row['best_store']} 搭機賣場 (NT$ {int(b_row['today_min_price']):,}) ↗", url=str(b_row["best_store_url"]))
        sku_row = b_row

    # 3. 互動價格走勢圖（3 種視角 ＋ CamelCamelCamel 30D/90D/全部區間切換）
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    ctrl_c1, ctrl_c2 = st.columns([2.2, 1.0])
    with ctrl_c1:
        chart_mode = st.radio(
            "圖表模式",
            options=[
                "🏷️ 同級最低入場線（不限品牌）",
                "📈 本張卡 60 日均價走勢",
                "🏪 三通路分線比價",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )
    with ctrl_c2:
        tf_choice = st.radio(
            "時間範圍",
            options=["近 30 天", "近 90 天", "全部"],
            index=2,
            horizontal=True,
            label_visibility="collapsed",
        )

    if chart_mode.startswith("🏷️"):
        floor_df = _slice_timeframe(build_chip_floor_series(quotes_df, selected_chip, vram_gb=selected_vram_for_floor), "quote_date", tf_choice)
        floor_label = f"{selected_chip} ({selected_vram_for_floor}GB)" if selected_vram_for_floor else selected_chip
        if not floor_df.empty:
            fig_fl = go.Figure()
            fig_fl.add_trace(
                go.Scatter(
                    x=floor_df["quote_date"],
                    y=floor_df["median_price"],
                    mode="lines",
                    name="同級市場中位價",
                    line={"color": "#94A3B8", "dash": "dash", "width": 1.8},
                    hovertemplate="同級中位價: NT$ %{y:,.0f}<extra></extra>",
                )
            )
            fig_fl.add_trace(
                go.Scatter(
                    x=floor_df["quote_date"],
                    y=floor_df["floor_price"],
                    mode="lines+markers",
                    name=f"{floor_label} 全品牌最低入場價",
                    line={"color": "#16A34A", "width": 3},
                    marker={"size": 5},
                    customdata=floor_df[["cheapest_sku", "cheapest_store"]],
                    hovertemplate="最低入場價: <b>NT$ %{y:,.0f}</b><br>最低型號: %{customdata[0]}<br>通路: %{customdata[1]}<extra></extra>",
                )
            )
            _style_plotly(fig_fl, height=390)
            fig_fl.update_layout(
                title={"text": f"{floor_label} 不限品牌每日最低單卡入場線（懸停看當天最便宜款）", "y": 0.96},
                margin={"l": 16, "r": 16, "t": 76, "b": 22},
                yaxis_title="新台幣（NT$）",
                yaxis_tickformat=",",
                hovermode="x unified",
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            )
            st.plotly_chart(fig_fl, width="stretch")
        else:
            st.info(f"目前尚無 {floor_label} 的歷史單卡價格序列。")
    elif chart_mode.startswith("📈"):
        series_df = _slice_timeframe(build_daily_sku_series(quotes_df, selected_sku, window_days=DEFAULT_PDR_WINDOW_DAYS), "quote_date", tf_choice)
        if not series_df.empty:
            show_ref = st.checkbox("顯示 120 天史低與官方建議起售價 (MSRP)", value=False)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["ma60"] * 1.05, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
            fig.add_trace(
                go.Scatter(
                    x=series_df["quote_date"],
                    y=series_df["ma60"] * 0.95,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(37, 99, 235, 0.08)",
                    name="正常波動區間 (±5%)",
                )
            )
            fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["ma60"], mode="lines", name="60 日均價", line={"color": "#64748B", "dash": "dash", "width": 2}))
            fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["daily_median"], mode="lines+markers", name="市場行情價", line={"color": "#2563EB", "width": 2.8}, marker={"size": 4}))
            fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["daily_min"], mode="lines", name="最低入手價", line={"color": "#10B981", "width": 1.8, "dash": "dot"}))
            if show_ref:
                hl = float(series_df["daily_min"].min())
                fig.add_hline(y=hl, line_dash="dot", line_color="#16A34A", annotation_text=f"史低 NT$ {int(hl):,}", annotation_position="bottom right")
                msrp_v = sku_row.get("msrp_twd") if not is_bundle_selected else None
                if pd.notna(msrp_v) and float(msrp_v) > 0:
                    fig.add_hline(y=float(msrp_v), line_dash="dashdot", line_color="#F59E0B", annotation_text=f"MSRP NT$ {int(msrp_v):,}", annotation_position="top right")
            _style_plotly(fig, height=390)
            fig.update_layout(
                title={"text": f"{sku_row['display_name']} 價格走勢", "y": 0.96},
                margin={"l": 16, "r": 16, "t": 76, "b": 22},
                yaxis_title="新台幣（NT$）",
                yaxis_tickformat=",",
                hovermode="x unified",
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("此型號近期僅以限搭機販售，尚無單卡歷史走勢。")
    else:
        st_series = _slice_timeframe(build_store_daily_series(quotes_df, selected_sku), "quote_date", tf_choice)
        if not st_series.empty:
            store_colors = {"原價屋": "#2563EB", "欣亞數位": "#16A34A", "PChome 24h": "#DC2626"}
            fig_st = go.Figure()
            for st_name, sgrp in st_series.groupby("store"):
                fig_st.add_trace(
                    go.Scatter(
                        x=sgrp["quote_date"],
                        y=sgrp["price_twd"],
                        mode="lines+markers",
                        name=str(st_name),
                        line={"color": store_colors.get(str(st_name), "#7C3AED"), "width": 2.5},
                        marker={"size": 6},
                        hovertemplate=f"{st_name}: NT$ %{{y:,.0f}}<extra></extra>",
                    )
                )
            _style_plotly(fig_st, height=390)
            fig_st.update_layout(
                title={"text": f"{sku_row['display_name']} 三通路分線比價", "y": 0.96},
                margin={"l": 16, "r": 16, "t": 76, "b": 22},
                yaxis_title="新台幣（NT$）",
                yaxis_tickformat=",",
                hovermode="x unified",
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            )
            st.plotly_chart(fig_st, width="stretch")
        else:
            st.info("尚無此型號的三通路分線單卡紀錄。")

    # 4. 本張卡各通路最新單卡報價
    valid_raw_sku = filter_valid_retail_quotes(quotes_df)
    valid_raw_sku = valid_raw_sku[valid_raw_sku["sku_key"] == selected_sku]
    if not is_bundle_selected and not valid_raw_sku.empty:
        latest_d = valid_raw_sku["quote_date"].max()
        latest_tbl = valid_raw_sku[valid_raw_sku["quote_date"] == latest_d].sort_values("price_twd", ascending=True).copy()
        latest_tbl["stock_zh"] = latest_tbl["stock_status"].map(STOCK_ZH_MAP).fillna(latest_tbl["stock_status"])
        st.markdown("<div class='section-title'>🏪 各通路最新單卡報價</div>", unsafe_allow_html=True)
        if ecommerce_cashback_pct > 0:
            latest_tbl["eff_price"] = latest_tbl.apply(
                lambda r: int(round(float(r["price_twd"]) * (1.0 - ecommerce_cashback_pct / 100.0)))
                if str(r["store"]) == "PChome 24h"
                else int(r["price_twd"]),
                axis=1,
            )
            cols_s = ["store", "price_twd", "eff_price", "stock_zh", "raw_title", "source_url"]
            ren_s = {"store": "通路", "price_twd": "原始牌價", "eff_price": "回饋後到手價", "stock_zh": "狀態", "raw_title": "通路品名", "source_url": "連結"}
        else:
            cols_s = ["store", "price_twd", "stock_zh", "raw_title", "source_url"]
            ren_s = {"store": "通路", "price_twd": "單卡售價", "stock_zh": "狀態", "raw_title": "通路品名", "source_url": "連結"}
        st.dataframe(
            latest_tbl[cols_s].rename(columns=ren_s),
            width="stretch",
            hide_index=True,
            column_config={
                "單卡售價": st.column_config.NumberColumn("單卡售價", format="NT$ %d"),
                "原始牌價": st.column_config.NumberColumn("原始牌價", format="NT$ %d"),
                "回饋後到手價": st.column_config.NumberColumn("回饋後到手價", format="NT$ %d"),
                "連結": st.column_config.LinkColumn("連結", display_text="前往賣場 ↗"),
            },
        )

    # 5. 次要進階工具收合（保持首頁乾淨俐落！）
    if not eval_df.empty and len(eval_df) >= 2:
        wl_valid = [k for k in st.session_state.get("watchlist_skus", []) if k in set(eval_df["sku_key"])]
        with st.expander(f"📈 多卡走勢同圖對比（已收藏 {len(wl_valid)} 張）", expanded=(len(wl_valid) >= 2)):
            cmp_name_map = dict(zip(eval_df["sku_key"], eval_df["display_name"]))
            all_cmp_opts = eval_df["sku_key"].tolist()
            default_cmp = wl_valid[:4] if len(wl_valid) >= 2 else (chip_sub_df["sku_key"].tolist()[:3] if len(chip_sub_df) >= 2 else all_cmp_opts[:3])
            selected_cmp = st.multiselect(
                "選擇 2～4 張顯卡疊圖比較（可跨陣營 N 卡 vs A 卡）",
                options=all_cmp_opts,
                default=default_cmp,
                max_selections=4,
                format_func=lambda k: cmp_name_map.get(k, k),
                key="multi_cmp_v3",
            )
            if len(selected_cmp) >= 2:
                fig_cmp = go.Figure()
                for idx_c, c_sku in enumerate(selected_cmp):
                    cs = _slice_timeframe(build_daily_sku_series(quotes_df, c_sku), "quote_date", tf_choice)
                    if not cs.empty:
                        fig_cmp.add_trace(
                            go.Scatter(
                                x=cs["quote_date"],
                                y=cs["daily_min"],
                                mode="lines",
                                name=cmp_name_map.get(c_sku, c_sku),
                                line={"color": ["#2563EB", "#16A34A", "#DC2626", "#7C3AED"][idx_c % 4], "width": 2.5},
                            )
                        )
                _style_plotly(fig_cmp, height=360)
                fig_cmp.update_layout(yaxis_tickformat=",", hovermode="x unified", legend={"orientation": "h", "y": -0.22})
                st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False})

    dropped_7d = eval_df[eval_df["change_7d_twd"].notna() & (eval_df["change_7d_twd"] < 0)].sort_values("change_7d_twd") if not eval_df.empty else pd.DataFrame()
    if not dropped_7d.empty:
        with st.expander(f"📉 近 7 天有降價的顯卡（共 {len(dropped_7d)} 款）"):
            st.dataframe(
                dropped_7d[["display_name", "today_min_price", "change_7d_twd", "hist_low_price", "best_store", "best_store_url"]].rename(
                    columns={"display_name": "型號", "today_min_price": "今日最低價", "change_7d_twd": "近7天降幅", "hist_low_price": "120天史低", "best_store": "通路", "best_store_url": "賣場"}
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "今日最低價": st.column_config.NumberColumn("今日最低價", format="NT$ %d"),
                    "近7天降幅": st.column_config.NumberColumn("近7天降幅", format="NT$ %+d"),
                    "120天史低": st.column_config.NumberColumn("120天史低", format="NT$ %d"),
                    "賣場": st.column_config.LinkColumn("賣場", display_text="前往 ↗"),
                },
            )

    bundle_chip = quotes_df[(quotes_df["chip"] == selected_chip) & (quotes_df["sale_type"] == "bundle_only") & (quotes_df["anomaly_flag"] == 0)].copy()
    if not bundle_chip.empty:
        bundle_chip = bundle_chip[bundle_chip["quote_date"] == bundle_chip["quote_date"].max()].sort_values("price_twd")
        with st.expander(f"📦 {selected_chip} 限搭機／組裝方案參考（{len(bundle_chip)} 筆）", expanded=(len(chip_sub_df) <= 3 or is_bundle_selected)):
            st.dataframe(
                bundle_chip[["store", "brand", "price_twd", "raw_title", "source_url"]].rename(
                    columns={"store": "通路", "brand": "品牌", "price_twd": "搭機參考價", "raw_title": "原始品名", "source_url": "連結"}
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "搭機參考價": st.column_config.NumberColumn("搭機參考價", format="NT$ %d"),
                    "連結": st.column_config.LinkColumn("連結", display_text="前往 ↗"),
                },
            )

    if not eval_df.empty:
        with st.expander(f"📋 全站現役單卡完整總表與 CSV 匯出（共 {len(eval_df)} 款）"):
            export_df = eval_df[
                ["signal_label", "peer_group", "display_name", "today_min_price", "best_store", "hist_low_price", score_col, "fps_1440p", "length_cm", "power_connector", "best_store_url"]
            ].rename(
                columns={
                    "signal_label": "買點",
                    "peer_group": "同級距",
                    "display_name": "型號",
                    "today_min_price": "最低價",
                    "best_store": "通路",
                    "hist_low_price": "120天史低",
                    score_col: f"{score_title}(/100)",
                    "fps_1440p": "2K預估FPS",
                    "length_cm": "卡長(cm)",
                    "power_connector": "供電接頭",
                    "best_store_url": "賣場",
                }
            )
            st.dataframe(
                export_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "最低價": st.column_config.NumberColumn("最低價", format="NT$ %d"),
                    "120天史低": st.column_config.NumberColumn("120天史低", format="NT$ %d"),
                    f"{score_title}(/100)": st.column_config.NumberColumn(f"{score_title}", format="%.0f 分"),
                    "2K預估FPS": st.column_config.NumberColumn("2K預估FPS", format="~%d FPS"),
                    "卡長(cm)": st.column_config.NumberColumn("卡長(cm)", format="%.1f"),
                    "賣場": st.column_config.LinkColumn("賣場", display_text="前往 ↗"),
                },
            )
            st.download_button(
                "📥 下載比價總表 (CSV)",
                data=export_df.drop(columns=["賣場"]).to_csv(index=False).encode("utf-8-sig"),
                file_name=f"gpu_radar_{dt.date.today().isoformat()}.csv",
                mime="text/csv",
            )

# ==================== TAB 2：效能與超值總榜（BestValueGPU 風格合併頁） ====================
with tab_rank:
    st.markdown(
        f"""
        <div class="guide-banner">
            <strong>🏆 {'本地 AI 顯存超值總榜（100 分＝全場每 GB 顯存最便宜）' if is_ai_mode else '遊戲超值總榜（100 分＝全場每一塊錢換到最多效能，橫條越長越划算！）'}</strong>
            <br>已自動依晶片與 VRAM 容量切分同級距（例如 RTX 5060 Ti 8GB 與 16GB 分開評比），並整合 NVIDIA × AMD 跨陣營效能天梯與雙卡 PK。
        </div>
        """,
        unsafe_allow_html=True,
    )

    r_scope = st.radio(
        "排行範圍",
        options=["全站跨陣營超值總榜（推薦：一次看 N 卡 vs A 卡）", "同級距內挑最划算版本（例如只比各家 RTX 5070）"],
        horizontal=True,
    )

    if not eval_df.empty:
        if r_scope.startswith("全站"):
            rank_df = eval_df.dropna(subset=[score_col]).sort_values(score_col, ascending=False).copy()
            if is_ai_mode:
                if st.checkbox("🤖 本地 AI 建議：僅看 16GB 以上大顯存", value=True):
                    rank_df = rank_df[rank_df["vram_gb"].fillna(0) >= 16]
            top_n = st.slider("顯示前幾名最超值顯卡", min_value=10, max_value=min(50, max(10, len(rank_df))), value=min(20, max(10, len(rank_df))), step=5)
            view_r = rank_df.head(top_n).copy()
            view_r["bar_txt"] = view_r.apply(
                lambda r: f"{r[score_col]:.0f} 分 · NT$ {int(r['today_min_price']):,}"
                + (f" ({float(r['cost_per_vram_gb']):,.0f}/GB)" if is_ai_mode and pd.notna(r.get("cost_per_vram_gb")) else ""),
                axis=1,
            )
            fig_rank = px.bar(
                view_r,
                x=score_col,
                y="display_name",
                orientation="h",
                color="vendor",
                color_discrete_map={"NVIDIA": "#16A34A", "AMD": "#DC2626"},
                text="bar_txt",
                title=f"全站最超值 Top {len(view_r)}（分數越高、橫條越長＝越划算）",
                labels={score_col: f"{score_title}（滿分 100，越高越划算）", "display_name": "", "vendor": "陣營"},
            )
            fig_rank.update_traces(textposition="outside", cliponaxis=False)
            _style_plotly(fig_rank, height=max(420, len(view_r) * 32 + 100))
            fig_rank.update_layout(
                yaxis={"categoryorder": "total ascending", "dtick": 1},
                xaxis={"range": [0, 152]},
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
            )
            st.plotly_chart(fig_rank, width="stretch", config={"displayModeBar": False})
        else:
            pg_opts = eval_df["peer_group"].drop_duplicates().tolist()
            sel_pg = st.selectbox("選擇同級距（已自動區分 8GB / 16GB）", options=pg_opts)
            sub_r = eval_df[eval_df["peer_group"] == sel_pg].dropna(subset=[score_col]).sort_values(score_col, ascending=False).copy()
            sub_r["bar_txt"] = sub_r.apply(lambda r: f"{r[score_col]:.0f} 分 · NT$ {int(r['today_min_price']):,} ({r['best_store']})", axis=1)
            sig_cmap = {f"{m['emoji']} {s}": m["color"] for s, m in SIGNAL_META.items()}
            fig_pg = px.bar(
                sub_r,
                x=score_col,
                y="display_name",
                orientation="h",
                color="signal_label",
                color_discrete_map=sig_cmap,
                text="bar_txt",
                title=f"{sel_pg} 同級超值排行（越長越划算）",
                labels={score_col: f"{score_title}（滿分 100）", "display_name": "", "signal_label": "買點"},
            )
            fig_pg.update_traces(textposition="outside", cliponaxis=False)
            _style_plotly(fig_pg, height=max(340, len(sub_r) * 38 + 100))
            fig_pg.update_layout(yaxis={"categoryorder": "total ascending", "dtick": 1}, xaxis={"range": [0, max(115, float(sub_r[score_col].max()) * 1.32)]})
            st.plotly_chart(fig_pg, width="stretch", config={"displayModeBar": False})

    # 整合：🌴 GTA 6 PC 版預估幀率與最低入場成本對照
    st.divider()
    st.markdown("<div class='section-title'>🌴 GTA 6 PC 版預估幀率對照（看你的螢幕解析度該買哪張卡！）</div>", unsafe_allow_html=True)
    g_c1, g_c2 = st.columns([1.0, 2.0])
    with g_c1:
        gta6_res = st.radio(
            "目標解析度",
            options=["1080p", "2K", "4K"],
            index=1,
            horizontal=True,
        )
    with g_c2:
        gta6_mode = st.radio(
            "畫質／加速模式",
            options=[
                "⚡ DLSS 4 / FSR 4（最高幀率）",
                "✨ DLSS 5 神經渲染（RTX 50 獨佔）",
                "🎯 原生高畫質＋光追",
            ],
            index=0,
            horizontal=True,
        )

    gta6_rows = []
    # 依晶片＋代表 VRAM 整理（自動將 5060 Ti 8GB/16GB 與 9060 XT 8GB/16GB 分列顯示顯存差異）
    gta6_targets = [
        ("NVIDIA", "RTX 5090", 32),
        ("NVIDIA", "RTX 5080", 16),
        ("NVIDIA", "RTX 5070 Ti", 16),
        ("AMD", "RX 9070 XT", 16),
        ("NVIDIA", "RTX 5070", 12),
        ("AMD", "RX 9070", 16),
        ("AMD", "RX 9070 GRE", 12),
        ("NVIDIA", "RTX 5060 Ti", 16),
        ("AMD", "RX 9060 XT", 16),
        ("NVIDIA", "RTX 5060 Ti", 8),
        ("AMD", "RX 9060 XT", 8),
        ("NVIDIA", "RTX 5060", 8),
    ]
    res_key = "1080p" if gta6_res.startswith("1080") else ("1440p" if gta6_res.startswith("2K") else "4k")
    if gta6_mode.startswith("✨"):
        fps_field = f"gta6_dlss5_{res_key}"
        mode_lbl = "開啟 DLSS 5 神經渲染＋多畫格 · RTX 50 獨佔"
    elif gta6_mode.startswith("⚡"):
        fps_field = f"gta6_fg_{res_key}"
        mode_lbl = "開啟 DLSS 4 / FSR 4＋畫格生成"
    else:
        fps_field = f"gta6_native_{res_key}"
        mode_lbl = "原生高畫質＋光追"

    for vnd, chp, vrm in gta6_targets:
        g_info = estimate_gta6_fps(chp, vrm)
        if not g_info or g_info.get(fps_field) is None:
            continue
        # 抓取該 (晶片, VRAM) 目前全市場最低單卡實價
        min_p_val = None
        if not eval_df_all.empty:
            sub_m = eval_df_all[(eval_df_all["chip"] == chp) & (eval_df_all["vram_gb"] == vrm)]
            if sub_m.empty:
                sub_m = eval_df_all[eval_df_all["chip"] == chp]
            if not sub_m.empty:
                min_p_val = int(sub_m["today_min_price"].min())
        fps_v = int(g_info[fps_field])
        gta6_rows.append(
            {
                "vendor": vnd,
                "label": f"{chp} ({vrm}GB)",
                "fps": fps_v,
                "min_price": min_p_val,
                "bar_txt": f"~{fps_v} FPS" + (f" · 最低 NT$ {min_p_val:,}" if min_p_val else " · 僅限搭機"),
            }
        )
    gta6_df = pd.DataFrame(gta6_rows).sort_values("fps", ascending=True)
    fig_g6 = px.bar(
        gta6_df,
        x="fps",
        y="label",
        orientation="h",
        color="vendor",
        color_discrete_map={"NVIDIA": "#16A34A", "AMD": "#DC2626"},
        text="bar_txt",
        title=f"GTA 6 預估平均幀率｜{gta6_res}（{mode_lbl}）",
        labels={"fps": "預估平均 FPS（越高越流暢）", "label": "", "vendor": "陣營"},
    )
    fig_g6.add_vline(x=60, line_dash="dash", line_color="#C026D3", line_width=2, annotation_text="60 FPS 順玩線", annotation_position="top right")
    fig_g6.update_traces(textposition="outside", cliponaxis=False, textfont={"size": 11})
    _style_plotly(fig_g6, height=max(430, len(gta6_df) * 35 + 115))
    fig_g6.update_layout(
        title={"text": f"GTA 6 預估 FPS｜{gta6_res}（{mode_lbl}）", "y": 0.97},
        margin={"l": 16, "r": 16, "t": 86, "b": 34},
        yaxis={"categoryorder": "array", "categoryarray": gta6_df["label"].tolist(), "dtick": 1},
        xaxis={"range": [0, float(gta6_df["fps"].max()) * 1.62]},
        legend={"title_text": "", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    st.plotly_chart(fig_g6, width="stretch", config={"displayModeBar": False})
    st.caption("註：GTA 6 PC 版尚未正式發售，本圖為依架構算力、8GB/16GB 顯存瓶頸與開放世界光追負載推估之裝機參考值，實際幀率以官方 PC 版上市實測為準。")

    # 整合：NVIDIA × AMD 跨世代效能天梯 ＋ 預估 FPS ＋ 雙卡直接 PK
    st.divider()
    st.markdown("<div class='section-title'>📊 NVIDIA × AMD 效能天梯與預估遊戲 FPS（含今日單卡最低價）</div>", unsafe_allow_html=True)
    ladder_df = pd.DataFrame(GPU_TIER_LADDER).sort_values("score", ascending=False).reset_index(drop=True)
    if not eval_df_all.empty:
        live_min_map = eval_df_all.groupby("chip")["today_min_price"].min().to_dict()
        ladder_df["live_min_twd"] = ladder_df["model"].map(live_min_map)
    else:
        ladder_df["live_min_twd"] = None
    ladder_df["fps_2k"] = ladder_df["model"].map(lambda m: CHIP_CONSUMER_SPECS.get(m, {}).get("fps_1440p"))

    lf1, lf2 = st.columns(2)
    with lf1:
        gen_opt = st.radio("世代篩選", options=["僅最新世代（RTX 50 + RX 9000）", "全世代（含 RTX 40 / RX 7000 對照）"], horizontal=True)
    with lf2:
        base_opt = st.radio("基準 100%", options=["以 RTX 5060 為 100%", "以 RTX 5090 為 100%"], horizontal=True)

    vl = ladder_df[ladder_df["gen"].str.startswith("最新世代")].copy() if gen_opt.startswith("僅最新") else ladder_df.copy()
    base_model = "RTX 5060" if "5060" in base_opt else "RTX 5090"
    base_sc = float(ladder_df.loc[ladder_df["model"] == base_model, "score"].iloc[0])
    vl = vl.sort_values("score", ascending=False).reset_index(drop=True)
    vl["rank"] = range(1, len(vl) + 1)
    vl["rel_pct"] = ((vl["score"] / base_sc) * 100.0).round(0)
    vl["lbl"] = vl.apply(lambda r: f"#{r['rank']} {r['brand']} {r['model']} ({r['vram']})", axis=1)
    vl["txt"] = vl.apply(
        lambda r: f"{r['rel_pct']:.0f}%"
        + (f" · 2K ~{int(r['fps_2k'])}FPS" if pd.notna(r["fps_2k"]) else "")
        + (f" · NT$ {int(r['live_min_twd']):,}" if pd.notna(r["live_min_twd"]) else ""),
        axis=1,
    )
    fig_lad = px.bar(
        vl,
        x="score",
        y="lbl",
        orientation="h",
        color="brand",
        color_discrete_map={"NVIDIA": "#16A34A", "AMD": "#DC2626"},
        text="txt",
        labels={"score": "3DMark Time Spy 圖形分（越高越強）", "lbl": "", "brand": ""},
    )
    fig_lad.update_traces(textposition="outside", cliponaxis=False, textfont={"size": 11})
    _style_plotly(fig_lad, height=max(380, len(vl) * 34 + 90))
    fig_lad.update_layout(
        yaxis={"categoryorder": "array", "categoryarray": vl["lbl"].tolist()[::-1], "dtick": 1},
        xaxis={"range": [0, float(vl["score"].max()) * 1.62]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    st.plotly_chart(fig_lad, width="stretch", config={"displayModeBar": False})

    # 兩卡快速 PK
    with st.expander("⚔️ 兩張顯卡直接 PK 效能差距（N 卡 vs A 卡）"):
        all_models = [f"{r['brand']} {r['model']}" for _, r in ladder_df.iterrows()]
        pk1, pk2 = st.columns(2)
        with pk1:
            card_a = st.selectbox("顯卡 A", options=all_models, index=all_models.index("NVIDIA RTX 5070 Ti") if "NVIDIA RTX 5070 Ti" in all_models else 0, key="pk_a3")
        with pk2:
            card_b = st.selectbox("顯卡 B", options=all_models, index=all_models.index("AMD RX 9070 XT") if "AMD RX 9070 XT" in all_models else 1, key="pk_b3")
        ra = ladder_df[ladder_df.apply(lambda r: f"{r['brand']} {r['model']}" == card_a, axis=1)].iloc[0]
        rb = ladder_df[ladder_df.apply(lambda r: f"{r['brand']} {r['model']}" == card_b, axis=1)].iloc[0]
        dp = ((float(rb["score"]) - float(ra["score"])) / float(ra["score"])) * 100.0
        st.info(f"⚔️ **{card_b}**（{int(rb['score']):,} 分）相對於 **{card_a}**（{int(ra['score']):,} 分）：效能差距 **`{dp:+.1f}%`**")

# ==================== TAB 3：演算法與資料透明度（合併原回測＋防坑） ====================
with tab_trust:
    st.markdown(
        f"""
        <div class="guide-banner">
            <strong>📊 透明公開：我們的買點怎麼算、歷史準確度如何、濾掉了哪些假低價陷阱？</strong>
            <br>為保持首頁極簡俐落，所有量化公式、過去 <strong>{tracked_total_days} 天</strong>零前視偏差 Walk-Forward 回測與通路搭機／異常攔截稽核皆集中於此頁供查證。
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📖 四色買賣燈號與超值分數公式說明", expanded=False):
        st.markdown(
            """
- **歷史均線偏離度（PDR）**：`[(當日各通路中位價 − 過去 60 日均價) ÷ 過去 60 日均價] × 100%`（60 天內未滿 45 天標示 ⚪ 資料不足）。
- **超值分數（0～100 分）**：將每張卡的 `3DMark Time Spy 圖形分 ÷ 今日最低價` 正規化至 0～100 分（100 分＝全場最高性價比）；本地 AI 模式則依 VRAM 容量與價格換算每 GB 顯存超值分數。
- **🟢 推薦入手**：PDR ≤ -5%、同級距（同晶片＋同 VRAM）CP 值優於中位數且有單卡現貨。
- **🟡 中立觀望**：價格在 ±5% 內平穩波動、或降價但缺貨／限組裝。
- **🔴 建議緩買**：PDR ≥ +5%（明顯高於近兩月均價）。
            """
        )

    st.markdown("<div class='section-title'>🎯 Walk-Forward 歷史準確度回測（零前視偏差）</div>", unsafe_allow_html=True)
    horizon = st.selectbox("觀察買進後幾天的實際行情變化", options=[7, 14, 21, 30], index=1, format_func=lambda d: f"{d} 天後")
    bt_df, bt_summary = _cached_backtest(db_ver, sources_tuple, chips_tuple, horizon)

    if not bt_df.empty:
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(_render_kpi_card("歷史模擬總次數", f"{bt_summary['total_evaluated']:,} 次", f"隨機買進 {horizon} 日均變 {bt_summary['baseline_avg_future_change_pct']:+.2f}%", "#2563EB"), unsafe_allow_html=True)
        b2.markdown(_render_kpi_card("🟢 綠燈低點成功率", f"{bt_summary['buy_hit_rate_pct']}%" if bt_summary["buy_hit_rate_pct"] is not None else "0 次", f"{bt_summary['buy_count']} 次（{bt_summary['buy_episodes']} 起波段）", "#16A34A"), unsafe_allow_html=True)
        b3.markdown(_render_kpi_card("🔴 紅燈實質下跌率 (<0%)", f"{bt_summary['wait_strict_drop_rate_pct']}%" if bt_summary["wait_strict_drop_rate_pct"] is not None else "N/A", f"{bt_summary['wait_count']} 次（{bt_summary['wait_episodes']} 起波段）", "#DC2626"), unsafe_allow_html=True)
        b4.markdown(_render_kpi_card("🔴 紅燈未再續漲率 (≤0%)", f"{bt_summary['wait_non_rise_rate_pct']}%" if bt_summary["wait_non_rise_rate_pct"] is not None else "N/A", "含價格持平 0%（未買在起漲段）", "#CA8A04"), unsafe_allow_html=True)

        with st.expander("📊 不同門檻（±3% / ±5% / ±7%）敏感度對照表與 CSV 匯出", expanded=True):
            sens_df = _cached_sensitivity(db_ver, sources_tuple, chips_tuple, horizon)
            st.dataframe(sens_df, width="stretch", hide_index=True)
            st.download_button("📥 下載門檻回測表 (CSV)", data=sens_df.to_csv(index=False).encode("utf-8-sig"), file_name=f"gpu_backtest_{dt.date.today().isoformat()}.csv", mime="text/csv")

    st.divider()
    st.markdown("<div class='section-title'>🤖 機器學習 14 天降價機率模型（Walk-Forward 樣本外稽核）</div>", unsafe_allow_html=True)
    if ml_model_report.get("status") == "ok":
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            _render_kpi_card(
                "訓練樣本數（同通路）",
                f"{ml_model_report['train_samples']:,} 筆",
                f"實質降價事件 {ml_model_report['positive_samples']:,} 筆（{ml_model_report['base_drop_rate_pct']:.1f}%）",
                "#2563EB",
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            _render_kpi_card(
                "Top 10% 預測命中倍數",
                f"{ml_model_report['top10_lift']:.2f}x" if ml_model_report.get("top10_lift") else "N/A",
                f"{ml_model_report['cv_folds']} 折滾動時間序（含 14 天隔離期）",
                "#16A34A",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            _render_kpi_card(
                "樣本外 ROC-AUC / Brier",
                f"{ml_model_report['roc_auc']:.3f}" if ml_model_report.get("roc_auc") else "N/A",
                f"機率校準誤差 Brier = {ml_model_report['brier_score']:.4f}" if ml_model_report.get("brier_score") is not None else "",
                "#7C3AED",
            ),
            unsafe_allow_html=True,
        )
        m4.markdown(
            _render_kpi_card(
                "降價時歷史中位數省下",
                f"NT$ {ml_model_report['median_drop_twd']:,}",
                f"平均降幅約 {ml_model_report['median_drop_pct']:.1f}% · 已預測 {ml_model_report['predicted_skus']} 款",
                "#CA8A04",
            ),
            unsafe_allow_html=True,
        )
        with st.expander("🔍 查看機器學習關鍵特徵權重（Top 6）", expanded=False):
            feat_df = pd.DataFrame(ml_model_report["top_features"]).rename(
                columns={"label_zh": "價格特徵", "importance_pct": "模型權重 (%)"}
            )
            st.dataframe(feat_df[["價格特徵", "模型權重 (%)"]], width="stretch", hide_index=True)
            st.caption("模型說明：採正則化隨機森林（RandomForestClassifier, max_depth=5），嚴格僅使用同通路歷史特徵與 14 天時間序隔離驗證，確保零未來資料洩漏。")
    else:
        st.info(ml_model_report.get("message", "目前歷史樣本數不足，暫無法訓練機器學習模型。"))

    st.divider()
    st.markdown("<div class='section-title'>🛡️ 防坑過濾與異常把關統計（已隔離不污染均價）</div>", unsafe_allow_html=True)
    non_retail = quotes_df[quotes_df["sale_type"] != "retail_single"]
    anomalies = quotes_df[quotes_df["anomaly_flag"] == 1]

    a1, a2, a3 = st.columns(3)
    a1.markdown(_render_kpi_card("純淨單卡新品報價", f"{len(filter_valid_retail_quotes(quotes_df)):,} 筆", "納入行情與超值排行", "#16A34A"), unsafe_allow_html=True)
    a2.markdown(_render_kpi_card("已攔截搭機／非新品", f"{len(non_retail):,} 筆", "限組裝 / 組合包 / 福利品 / 二手", "#CA8A04"), unsafe_allow_html=True)
    a3.markdown(_render_kpi_card("已攔截異常高低價", f"{len(anomalies):,} 筆", "疑標錯價或極端溢價", "#DC2626"), unsafe_allow_html=True)

    with st.expander(f"📦 查看已隔離之搭機／非新品清單（顯示最新 200 筆，共 {len(non_retail):,} 筆）"):
        if not non_retail.empty:
            sale_label = {"bundle_only": "📦 限組裝／組合包", "refurbished": "🏷️ 福利品", "used": "♻️ 二手"}
            nr_view = non_retail.sort_values("quote_date", ascending=False).head(200).copy()
            nr_view["sale_type_zh"] = nr_view["sale_type"].map(sale_label).fillna(nr_view["sale_type"])
            st.dataframe(
                nr_view[["quote_date", "store", "sale_type_zh", "chip", "raw_title", "price_twd", "source_url"]].rename(
                    columns={"quote_date": "日期", "store": "通路", "sale_type_zh": "類型", "chip": "晶片", "raw_title": "原始品名", "price_twd": "標價", "source_url": "賣場"}
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "標價": st.column_config.NumberColumn("標價", format="NT$ %d"),
                    "賣場": st.column_config.LinkColumn("賣場", display_text="查看 ↗"),
                },
            )
    if not anomalies.empty:
        with st.expander(f"⚠️ 查看疑似異常標價清單（{len(anomalies)} 筆）"):
            st.dataframe(
                anomalies[["quote_date", "store", "chip", "raw_title", "price_twd", "anomaly_reason", "source_url"]],
                width="stretch",
                hide_index=True,
            )

# ==================== 極簡頁尾：通路同步健康燈號與免責聲明 ====================
store_health = load_store_health()
health_badges: list[str] = []
for st_name in STORES:
    h = store_health.get(st_name)
    if h:
        dot = "🟢" if h.get("success") else "🔴"
        ts_short = str(h.get("updated_at", ""))[:16].replace("T", " ")
        health_badges.append(f"<span class='health-badge'>{dot} {html.escape(st_name)}（{int(h.get('count', 0))} 筆 · {html.escape(ts_short)}）</span>")
    else:
        st_rows = quotes_df[quotes_df["store"] == st_name]
        lbl = f"🟢 {st_name}（最新 {st_rows['quote_date'].max()}）" if not st_rows.empty else f"⚪ {st_name}"
        health_badges.append(f"<span class='health-badge'>{html.escape(lbl)}</span>")

st.markdown(
    f"""
    <div class="product-footer">
        <div class="health-row">{''.join(health_badges)}</div>
        <div><strong>免責聲明：</strong>報價自動擷取自台灣零售通路公開頁面，預估 FPS 為 3DMark 換算參考值；實際售價、刷卡優惠與搭機限制請以各通路結帳頁為準。</div>
    </div>
    """,
    unsafe_allow_html=True,
)
