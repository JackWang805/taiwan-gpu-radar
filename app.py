"""顯卡買手雷達 —— 台灣通路顯示卡比價與入手時機指南（正式產品版 UI）。"""

from __future__ import annotations

import datetime as dt
import os
import threading
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from gpu_tracker.backtest import run_threshold_sensitivity, run_walk_forward_backtest
from gpu_tracker.config import (
    DB_PATH,
    DEFAULT_BUY_THRESHOLD_PCT,
    DEFAULT_PDR_WINDOW_DAYS,
    GPU_TIER_LADDER,
    MIN_VALID_DAYS_FOR_SIGNAL,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_INSUFFICIENT,
    SIGNAL_META,
    SIGNAL_WAIT,
    TARGET_CHIPS,
)
from gpu_tracker.db import (
    get_meta,
    init_db,
    load_benchmarks,
    load_quotes,
    set_meta,
    upsert_quotes,
)
from gpu_tracker.metrics import (
    build_daily_sku_series,
    evaluate_all_skus,
    filter_valid_retail_quotes,
    summarize_active_bundle_skus,
)
from gpu_tracker.scrapers import parse_history_csv, scrape_all_stores, scrape_pc_stonks_history

st.set_page_config(
    page_title="顯卡買手雷達｜台灣顯卡比價與入手時機指南",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 正式產品級設計系統 CSS ====================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+TC:wght@400;500;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 2.6rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

header[data-testid="stHeader"] {
    background: rgba(244, 246, 250, 0.85);
    backdrop-filter: blur(8px);
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.4rem;
}

/* 頂部產品主視覺 Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1D4ED8 100%);
    color: #FFFFFF;
    padding: 1.6rem 2rem;
    border-radius: 18px;
    margin-bottom: 1.15rem;
    box-shadow: 0 12px 30px -10px rgba(15, 23, 42, 0.25);
    position: relative;
    overflow: hidden;
}
.hero-banner::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -8%;
    width: 340px;
    height: 340px;
    background: radial-gradient(circle, rgba(59, 130, 246, 0.35) 0%, rgba(59, 130, 246, 0) 70%);
    pointer-events: none;
}
.hero-kicker {
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    color: #93C5FD;
    font-weight: 700;
    margin-bottom: 0.3rem;
}
.hero-title {
    font-size: 1.72rem;
    font-weight: 800;
    line-height: 1.25;
    margin: 0 0 0.45rem 0;
    color: #FFFFFF;
}
.hero-sub {
    font-size: 0.94rem;
    color: #E2E8F0;
    margin: 0 0 0.9rem 0;
    line-height: 1.5;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.chip-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #F8FAFC;
}
.store-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #A7F3D0;
}

/* KPI 總覽卡片 */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    border-top: 3.5px solid var(--accent, #2563EB);
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
}
.kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #64748B;
    margin-bottom: 0.28rem;
}
.kpi-value {
    font-size: clamp(1.02rem, 1.22vw, 1.3rem);
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
    white-space: nowrap;
}
.kpi-sub {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 0.3rem;
}

/* 今日超值推薦榜卡片 */
.pick-card {
    background: linear-gradient(180deg, #FFFFFF 0%, #F0FDF4 100%);
    border: 1px solid #BBF7D0;
    border-radius: 15px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 4px 12px rgba(22, 163, 74, 0.06);
    height: 100%;
}
.pick-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    color: #15803D;
    background: #DCFCE7;
    padding: 2px 9px;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}
.pick-name {
    font-size: 0.98rem;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 0.35rem;
    line-height: 1.35;
}
.pick-price {
    font-size: 1.38rem;
    font-weight: 800;
    color: #16A34A;
}
.pick-store {
    font-size: 0.8rem;
    color: #475569;
    margin-left: 0.35rem;
}
.pick-save {
    font-size: 0.78rem;
    font-weight: 600;
    color: #166534;
    margin-top: 0.35rem;
}

/* 單卡焦點評估卡片 */
.spotlight-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin: 0.65rem 0 1rem 0;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}
.spotlight-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.8rem;
}
.spotlight-title {
    font-size: 1.3rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0;
}
.spotlight-meta {
    font-size: 0.82rem;
    color: #64748B;
    margin-top: 0.2rem;
}
.advice-box {
    border-radius: 12px;
    padding: 0.85rem 1.05rem;
    font-size: 0.93rem;
    line-height: 1.6;
    border-left: 4px solid var(--accent, #2563EB);
    background: var(--bg-soft, #EFF6FF);
    color: #1E293B;
}

/* 白話說明橫條 */
.guide-banner {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 12px;
    padding: 0.8rem 1.1rem;
    margin-bottom: 1rem;
    font-size: 0.9rem;
    color: #334155;
    line-height: 1.55;
}

.section-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: #0F172A;
    margin: 1.1rem 0 0.55rem 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

/* 分頁膠囊樣式 */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: #E2E8F0;
    padding: 0.32rem;
    border-radius: 12px;
    margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.48rem 1.08rem;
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

div[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}

details[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}

/* 史低膠囊標籤 */
.low-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    background: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    border-radius: 999px;
    padding: 0.16rem 0.58rem;
    font-size: 0.74rem;
    font-weight: 700;
}
.low-pill-hit {
    background: #DCFCE7;
    color: #166534;
    border-color: #86EFAC;
}

/* 手機版 RWD 響應式最佳化 */
@media (max-width: 768px) {
    .block-container {
        padding-top: 2.8rem !important;
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
        padding-bottom: 1.8rem !important;
    }
    .hero-banner {
        padding: 1.05rem 1.1rem;
        border-radius: 14px;
    }
    .hero-title {
        font-size: 1.32rem;
    }
    .hero-sub {
        font-size: 0.84rem;
    }
    .hero-pills {
        gap: 0.32rem;
    }
    .chip-pill, .store-pill {
        font-size: 0.72rem;
        padding: 0.16rem 0.52rem;
    }
    .kpi-card {
        padding: 0.72rem 0.85rem;
        border-radius: 12px;
    }
    .kpi-value {
        font-size: 1.24rem;
    }
    .spotlight-card {
        padding: 0.95rem 1rem;
    }
    .spotlight-title {
        font-size: 1.06rem;
    }
    .pick-card {
        padding: 0.85rem 0.95rem;
    }
    .pick-price {
        font-size: 1.15rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        overflow-x: auto;
        flex-wrap: nowrap;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
    }
    .stTabs [data-baseweb="tab"] {
        white-space: nowrap;
        padding: 0.42rem 0.78rem;
        font-size: 0.84rem;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

init_db()


def _get_db_version() -> float:
    """以資料庫檔案最後修改時間作為快取版本鍵，寫入新資料後自動失效。"""
    try:
        return os.path.getmtime(DB_PATH)
    except OSError:
        return 0.0


@st.cache_data(ttl=300, show_spinner=False)
def _cached_load_data(db_ver: float, sources_tuple: tuple[str, ...], chips_tuple: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    _ = db_ver
    q_df = load_quotes(data_sources=list(sources_tuple), chips=list(chips_tuple))
    b_df = load_benchmarks()
    return q_df, b_df


@st.cache_data(ttl=300, show_spinner=False)
def _cached_evaluate(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
    window_days: int,
    min_valid_days: int,
    buy_threshold_pct: float,
    wait_threshold_pct: float,
) -> pd.DataFrame:
    q_df, b_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    return evaluate_all_skus(
        q_df,
        b_df,
        window_days=window_days,
        min_valid_days=min_valid_days,
        buy_threshold_pct=buy_threshold_pct,
        wait_threshold_pct=wait_threshold_pct,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_backtest(
    db_ver: float,
    sources_tuple: tuple[str, ...],
    chips_tuple: tuple[str, ...],
    horizon_days: int,
    min_valid_days: int,
    buy_threshold_pct: float,
    wait_threshold_pct: float,
) -> tuple[pd.DataFrame, dict]:
    q_df, b_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)
    return run_walk_forward_backtest(
        q_df,
        b_df,
        horizon_days=horizon_days,
        min_valid_days=min_valid_days,
        buy_threshold_pct=buy_threshold_pct,
        wait_threshold_pct=wait_threshold_pct,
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


@st.cache_resource
def _get_refresh_lock() -> threading.Lock:
    """確保多人同時開啟網站時，同一時段只會觸發一次自動抓價，不重複打通路 API。"""
    return threading.Lock()


def _parse_refresh_ts(ts_str: str | None) -> dt.datetime | None:
    if not ts_str:
        return None
    try:
        return dt.datetime.fromisoformat(ts_str)
    except ValueError:
        return None


def _needs_auto_refresh(cooldown_minutes: int) -> bool:
    last_dt = _parse_refresh_ts(get_meta("last_live_refresh_ts"))
    now = dt.datetime.now()
    if last_dt is None:
        return True
    if last_dt.date() < now.date():
        return True
    return (now - last_dt) >= dt.timedelta(minutes=cooldown_minutes)


def _perform_live_sync(check_history_gap: bool = True) -> tuple[int, list, int]:
    """並行更新三大通路今日實價，必要時順手補齊近 7 天原價屋歷史缺口並記錄更新時間戳。"""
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
    set_meta("last_live_refresh_ts", dt.datetime.now().isoformat(timespec="seconds"))
    st.cache_data.clear()
    return total, reports, gap_cnt


if load_quotes(data_sources=["live", "pc_stonks", "csv_import"]).empty:
    _hist_rep = scrape_pc_stonks_history(days_back=120)
    if _hist_rep.success and _hist_rep.records:
        upsert_quotes(_hist_rep.records)
    _perform_live_sync(check_history_gap=False)

SIGNAL_BG_SOFT = {
    SIGNAL_BUY: "#ECFDF5",
    SIGNAL_HOLD: "#FEFCE8",
    SIGNAL_WAIT: "#FEF2F2",
    SIGNAL_INSUFFICIENT: "#F1F5F9",
}

CHIP_USAGE_GUIDE = {
    "RTX 5060": "RTX 5060｜主流 1080p 高幀率電競",
    "RTX 5060 Ti": "RTX 5060 Ti｜進階 1080p / 入門 2K 主力",
    "RTX 5060 Ti SUPER": "RTX 5060 Ti SUPER｜甜品級 2K 遊戲卡",
    "RTX 5070": "RTX 5070｜主力 2K 高畫質遊戲首選",
    "RTX 5070 Ti": "RTX 5070 Ti｜高階 2K 極致 / 入門 4K",
    "RTX 5070 Ti SUPER": "RTX 5070 Ti SUPER｜準旗艦 4K 光追",
    "RTX 5080": "RTX 5080｜高階 4K 光追暢玩",
    "RTX 5080 Ti": "RTX 5080 Ti｜次旗艦 4K 高幀率",
    "RTX 5080 Ti SUPER": "RTX 5080 Ti SUPER｜次旗艦滿血 4K / AI",
    "RTX 5090": "RTX 5090｜旗艦 4K 極致效能／AI 創作",
}

STOCK_ZH_MAP = {
    "in_stock": "✅ 現貨供應",
    "out_of_stock": "⚠️ 暫時缺貨",
    "bundle_only": "📦 僅限組裝",
}

SOURCE_ZH_MAP = {
    "live": "即時通路實價",
    "pc_stonks": "原價屋時光機真實歷史",
    "csv_import": "外部歷史匯入",
}


def _render_kpi_card(label: str, value: str, sub: str = "", accent: str = "#2563EB") -> str:
    return (
        f"<div class='kpi-card' style='--accent:{accent};'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>"
        f"</div>"
    )


def _render_signal_badge(signal: str) -> str:
    meta = SIGNAL_META.get(signal, {"emoji": "⚪", "color": "#64748b"})
    bg = SIGNAL_BG_SOFT.get(signal, "#F1F5F9")
    return (
        f"<span style='display:inline-flex;align-items:center;gap:6px;padding:6px 15px;"
        f"border-radius:999px;background:{bg};color:{meta['color']};font-weight:700;"
        f"border:1.5px solid {meta['color']}55;font-size:0.96rem;'>"
        f"{meta['emoji']} {signal}</span>"
    )


def _style_plotly(fig: go.Figure, height: int = 440) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 20, "r": 20, "t": 56, "b": 24},
        font={"family": "Inter, Noto Sans TC, sans-serif", "color": "#1E293B", "size": 13},
        title={"font": {"size": 16, "color": "#0F172A"}},
        xaxis={"showgrid": False, "linecolor": "#CBD5E1"},
        yaxis={"gridcolor": "#F1F5F9", "zerolinecolor": "#E2E8F0"},
    )
    return fig


# ==================== 側邊欄：消費者優先設計 ====================
with st.sidebar:
    st.markdown("### 🎯 顯卡買手雷達")
    st.caption("快速幫您篩選預算與值得入手的顯示卡")

    budget_choice = st.selectbox(
        "💰 您的購卡預算上限",
        options=[
            "不限預算（顯示全部）",
            "NT$ 20,000 以內（主流裝機）",
            "NT$ 36,000 以內（2K 高畫質）",
            "NT$ 65,000 以內（4K 高階）",
        ],
        index=0,
    )
    budget_limit = {
        "不限預算（顯示全部）": None,
        "NT$ 20,000 以內（主流裝機）": 20000,
        "NT$ 36,000 以內（2K 高畫質）": 36000,
        "NT$ 65,000 以內（4K 高階）": 65000,
    }[budget_choice]

    only_buy_signal = st.toggle("🟢 只顯示「推薦入手」好卡", value=False)
    keyword_query = st.text_input(
        "🔎 關鍵字快搜（品牌／特色）",
        value="",
        placeholder="例：白色、三風扇、16G、SFF、微星",
        help="支援空白分隔多組關鍵字同時篩選（例如輸入「白色 16G」或「微星 三風扇」）。",
    ).strip()

    st.divider()
    st.markdown("#### 📡 即時通路更新")
    active_sources = ["live", "pc_stonks", "csv_import"]
    auto_refresh_enabled = st.toggle(
        "⚡ 開啟網址自動更新報價",
        value=True,
        help="開啟網站時若距離上次更新已超過冷卻時間（或跨日首次開啟），系統會自動並行抓取原價屋、欣亞、PChome 最新實價。",
    )
    manual_refresh_clicked = st.button("🔄 立即抓取三大通路最新實價", type="primary", width="stretch")

    st.divider()
    with st.expander("🛠️ 進階設定與外部資料匯入"):
        auto_refresh_minutes = st.select_slider(
            "開站自動更新冷卻間隔（分鐘）",
            options=[15, 30, 60, 120, 180],
            value=60,
            help="避免頻繁重整或多人同時開啟時重複抓價；超過此間隔再開啟網址就會自動更新。",
        )
        threshold_pct = st.slider(
            "漲跌判定敏感度（±%）",
            min_value=2.0,
            max_value=10.0,
            value=abs(DEFAULT_BUY_THRESHOLD_PCT),
            step=0.5,
            help="預設 ±5%。比近 60 天均價便宜超過此比例（且同級划算、有現貨）亮綠燈；貴超過此比例亮紅燈。",
        )
        min_days = st.number_input(
            "點亮燈號所需最少歷史天數",
            min_value=1,
            max_value=60,
            value=MIN_VALID_DAYS_FOR_SIGNAL,
            help="60 天內有效報價未滿此天數時標示「⚪ 資料不足」，避免只憑幾天價格就亂給買賣建議。",
        )
        uploaded_csv = st.file_uploader(
            "匯入外部歷史價格 CSV",
            type=["csv"],
            help="欄位需包含：quote_date, store, raw_title, price_twd（選填 stock_status, source_url）",
        )
        show_discontinued = st.checkbox(
            "一併顯示近期已下架／停售型號",
            value=False,
            help="勾選後會顯示過去 60 天曾出現、但最近 3 天通路已無報價的歷史型號。",
        )
        if uploaded_csv is not None:
            try:
                recs = parse_history_csv(uploaded_csv)
                cnt = upsert_quotes(recs)
                st.cache_data.clear()
                st.success(f"成功匯入 {cnt} 筆歷史報價！")
            except Exception as exc:
                st.error(f"匯入失敗：{exc}")

    # 執行手動立即更新，或於開站超過冷卻時間時自動更新（採執行緒鎖防止多人並發重複爬蟲）
    if manual_refresh_clicked:
        with st.spinner("正在並行連線原價屋、欣亞數位、PChome 24h 更新公開報價..."):
            with _get_refresh_lock():
                total, reports, gap_cnt = _perform_live_sync(check_history_gap=True)
            if gap_cnt > 0:
                st.info(f"原價屋時光機：已自動補齊近 7 天歷史（{gap_cnt} 筆）")
            for rep in reports:
                if rep.success:
                    st.success(f"{rep.store}：已更新 {len(rep.records)} 筆真實報價")
                else:
                    st.warning(f"{rep.store}：{rep.error}")
            st.toast(f"同步完成！共更新 {total} 筆今日真實報價", icon="✅")
    elif auto_refresh_enabled and _needs_auto_refresh(int(auto_refresh_minutes)):
        with st.spinner("⚡ 開站自動更新中：正在並行抓取原價屋、欣亞數位、PChome 24h 最新實價..."):
            with _get_refresh_lock():
                if _needs_auto_refresh(int(auto_refresh_minutes)):
                    total, _, gap_cnt = _perform_live_sync(check_history_gap=True)
                    extra = f"（並補齊 {gap_cnt} 筆近期歷史）" if gap_cnt > 0 else ""
                    st.toast(f"⚡ 已自動更新今日三大通路最新實價（{total} 筆）{extra}", icon="✅")

    last_refresh_dt = _parse_refresh_ts(get_meta("last_live_refresh_ts"))
    last_refresh_str = last_refresh_dt.strftime("%Y-%m-%d %H:%M") if last_refresh_dt else "尚未記錄"
    auto_note = f"每 {int(auto_refresh_minutes)} 分鐘開站自動更新" if auto_refresh_enabled else "已關閉自動更新"
    st.caption(f"🕒 上次更新：{last_refresh_str}（{auto_note}）")

# ==================== 載入資料與運算（啟用快取加速） ====================
db_ver = _get_db_version()
sources_tuple = tuple(active_sources)
chips_tuple = tuple(TARGET_CHIPS)
quotes_df, benchmarks_df = _cached_load_data(db_ver, sources_tuple, chips_tuple)

# 頂部產品 Hero Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-kicker">TAIWAN GPU PRICE RADAR · 台灣顯卡即時比價與買點助手</div>
        <div class="hero-title">顯卡買手雷達 ｜ 現在買貴還是買便宜？</div>
        <div class="hero-sub">自動比對原價屋、欣亞數位、PChome 24h 單卡實價，結合 3DMark 遊戲跑分，一眼看懂「比平時省多少錢」與「哪張 CP 值最高」</div>
        <div class="hero-pills">
            <span class="chip-pill">RTX 5060 / Ti</span>
            <span class="chip-pill">RTX 5070 / Ti</span>
            <span class="chip-pill">RTX 5080 / Ti</span>
            <span class="chip-pill">RTX 5090</span>
            <span class="chip-pill">支援 Ti SUPER 全系列</span>
            <span class="store-pill">● 原價屋 Coolpc</span>
            <span class="store-pill">● 欣亞數位 Sinya</span>
            <span class="store-pill">● PChome 24h</span>
            <span class="chip-pill">🕒 最新實價：{last_refresh_str}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("💡 30 秒看懂四色買賣燈號：我們怎麼幫您判斷好價格？"):
    st.markdown(
        """
我們同時幫您檢查兩件事：**① 跟這張卡過去 60 天比，現在有沒有降價？** 以及 **② 跟同等級其他品牌的卡比，這張划不划算？**

| 燈號 | 什麼時候會亮燈？ | 給您的白話購買建議 |
| :--- | :--- | :--- |
| 🟢 **推薦入手** | 比近 60 天均價**便宜 5% 以上** ＋ **同級 CP 值前段班** ＋ **有單卡現貨** | 價格正處於近期低點而且夠划算，現在買最省錢！ |
| 🟡 **中立觀望** | 價格在正常 **±5% 內波動**，或雖然降價但**缺貨／限組裝**，或同級有更便宜選擇 | 沒買貴但也沒大特價；急著裝機可直接買，不急可以再等等。 |
| 🔴 **建議緩買** | 比近 60 天均價**貴 5% 以上**（短期缺貨漲價或溢價） | 現在買會多花冤枉錢，建議先觀望等價格回穩。 |
| ⚪ **資料不足** | 新上架或追蹤未滿 45 天 | 先幫您列出各店最新最低價，等累積夠多天數再給燈號，絕不亂猜！ |
        """
    )

if quotes_df.empty:
    st.warning("目前尚無報價資料，請點擊左側「🔄 一鍵同步今日最新通路報價」或切換資料模式。")
    st.stop()

eval_df_all = _cached_evaluate(
    db_ver,
    sources_tuple,
    chips_tuple,
    DEFAULT_PDR_WINDOW_DAYS,
    int(min_days),
    -float(threshold_pct),
    float(threshold_pct),
)

# 過濾掉已下架多日的停售歷史型號（僅保留最新報價日在近 3 天內的現役市售顯卡）
eval_df = eval_df_all.copy()
if not show_discontinued and not eval_df.empty:
    latest_global_dt = pd.to_datetime(eval_df["as_of_date"]).max()
    active_mask = pd.to_datetime(eval_df["as_of_date"]) >= (latest_global_dt - pd.Timedelta(days=3))
    eval_df = eval_df.loc[active_mask].copy()

if budget_limit is not None:
    eval_df = eval_df[eval_df["today_min_price"] <= budget_limit]
if only_buy_signal:
    eval_df = eval_df[eval_df["signal"] == SIGNAL_BUY]

bundle_only_df = summarize_active_bundle_skus(
    quotes_df,
    benchmarks_df,
    exclude_sku_keys=set(eval_df["sku_key"]) if not eval_df.empty else None,
)
if budget_limit is not None and not bundle_only_df.empty:
    bundle_only_df = bundle_only_df[bundle_only_df["today_min_price"] <= budget_limit].copy()
if only_buy_signal and not bundle_only_df.empty:
    bundle_only_df = bundle_only_df.iloc[0:0].copy()

# 關鍵字快搜（支援空白分隔多組詞 AND 篩選，同時比對品牌、型號、通路與原始標題如「白色」「三風扇」「16G」）
if keyword_query:
    tokens = [tok.lower() for tok in keyword_query.split() if tok.strip()]
    if tokens:
        if not eval_df.empty and "search_text" in eval_df.columns:
            kw_mask = eval_df["search_text"].apply(lambda txt: all(t in str(txt) for t in tokens))
            eval_df = eval_df.loc[kw_mask].copy()
        if not bundle_only_df.empty and "search_text" in bundle_only_df.columns:
            bkw_mask = bundle_only_df["search_text"].apply(lambda txt: all(t in str(txt) for t in tokens))
            bundle_only_df = bundle_only_df.loc[bkw_mask].copy()

if eval_df.empty and bundle_only_df.empty:
    if keyword_query:
        st.info(f"找不到符合關鍵字 **「{keyword_query}」**（及目前預算/燈號條件）的顯示卡，請嘗試縮短關鍵字或清除左側篩選！")
    else:
        st.info("在您目前的「預算上限／綠燈篩選」條件下沒有符合的顯示卡，請放寬左側篩選條件試試！")
    st.stop()

if keyword_query:
    st.caption(f"🔎 關鍵字「**{keyword_query}**」篩選結果：單卡 **{len(eval_df)} 款**、限搭機／組裝 **{len(bundle_only_df)} 款**")

# 頂部白話 KPI 卡片列
buy_n = int((eval_df["signal"] == SIGNAL_BUY).sum())
hold_n = int((eval_df["signal"] == SIGNAL_HOLD).sum())
wait_n = int((eval_df["signal"] == SIGNAL_WAIT).sum())
insuff_n = int((eval_df["signal"] == SIGNAL_INSUFFICIENT).sum())

c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(_render_kpi_card("符合條件顯卡", f"{len(eval_df)} 款", "全新盒裝單卡實價", "#2563EB"), unsafe_allow_html=True)
c2.markdown(_render_kpi_card("🟢 現在適合買", f"{buy_n} 款", "近期低點且高 CP 值", "#16A34A"), unsafe_allow_html=True)
c3.markdown(_render_kpi_card("🟡 可買可再等", f"{hold_n} 款", "行情平穩或暫時缺貨", "#CA8A04"), unsafe_allow_html=True)
c4.markdown(_render_kpi_card("🔴 先別急著買", f"{wait_n} 款", "短期漲價偏貴", "#DC2626"), unsafe_allow_html=True)
c5.markdown(_render_kpi_card("⚪ 新卡觀察中", f"{insuff_n} 款", f"追蹤未滿 {int(min_days)} 天僅供比價", "#64748B"), unsafe_allow_html=True)

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

tab1, tab2, tab_tier, tab3, tab4 = st.tabs(
    [
        "🔍 找顯卡・看買點",
        "🏆 CP 值划算排行榜",
        "📊 顯卡效能天梯圖",
        "🎯 歷史準確度驗證",
        "🛡️ 防坑過濾與異常把關",
    ]
)

# ==================== TAB 1：找顯卡・看買點 ====================
with tab1:
    # 1. 今日划算首選推薦榜（歷史天數足夠時顯示綠燈推薦；初期則提示真實資料累積狀態）
    top_picks = eval_df[eval_df["signal"] == SIGNAL_BUY].sort_values("pdr_pct", ascending=True).head(3)
    if not top_picks.empty:
        st.markdown("<div class='section-title'>🔥 今日超值首選（綠燈推薦好卡）</div>", unsafe_allow_html=True)
        pick_cols = st.columns(len(top_picks))
        for col, (_, prow) in zip(pick_cols, top_picks.iterrows()):
            saved = abs(int(prow["price_diff_twd"]))
            col.markdown(
                f"""
                <div class="pick-card">
                    <div class="pick-tag">🟢 推薦入手 · 同級 CP 值第 {prow['peer_rank']} 名</div>
                    <div class="pick-name">{prow['display_name']}</div>
                    <div>
                        <span class="pick-price">NT$ {prow['today_min_price']:,}</span>
                        <span class="pick-store">最低價：{prow['best_store']}</span>
                    </div>
                    <div class="pick-save">💰 比近兩月均價省約 NT$ {saved:,}（{prow['pdr_pct']:+.1f}%）</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    else:
        max_tracked_days = int(eval_df["valid_days_60d"].max()) if not eval_df.empty else 0
        if max_tracked_days < int(min_days) and not eval_df.empty:
            st.info(
                f"📡 **純真實通路資料模式運行中**：目前已收錄 **{max_tracked_days} 天**真實報價"
                f"（需累積滿 {int(min_days)} 天才能計算 60 日均價並點亮 🟢/🟡/🔴 買賣燈號）。"
                "目前您仍可立即進行三大通路單卡即時比價與「🏆 CP 值划算排行榜」分析！"
            )

    # 1B. 120 天史低雷達與近期降價王（就算今日無綠燈，也能一眼找出最貼近 120 天史低的好卡）
    if not eval_df.empty and "diff_from_hist_low" in eval_df.columns:
        tracked_pool = eval_df[eval_df["total_tracked_days"] >= 30].copy()
        if not tracked_pool.empty:
            near_low_cards = tracked_pool.sort_values(
                ["pct_above_hist_low", "diff_from_hist_low", "cpp"], ascending=[True, True, True]
            ).head(3)
            st.markdown("<div class='section-title'>💎 120 天史低雷達（目前最貼近歷史最低價 Top 3）</div>", unsafe_allow_html=True)
            low_cols = st.columns(len(near_low_cards))
            for col, (_, lrow) in zip(low_cols, near_low_cards.iterrows()):
                diff_low = int(lrow["diff_from_hist_low"])
                low_badge = "💎 正處 120 天歷史最低點！" if diff_low <= 0 else f"距 120 天史低僅差 +NT$ {diff_low:,}（+{lrow['pct_above_hist_low']:.1f}%）"
                col.markdown(
                    f"""
                    <div class="pick-card">
                        <div class="pick-tag">💎 120天史低 NT$ {int(lrow['hist_low_price']):,} · 累計 {int(lrow['total_tracked_days'])} 天</div>
                        <div class="pick-name">{lrow['display_name']}</div>
                        <div>
                            <span class="pick-price">NT$ {int(lrow['today_min_price']):,}</span>
                            <span class="pick-store">最低價：{lrow['best_store']}</span>
                        </div>
                        <div class="pick-save">{low_badge}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            dropped_7d = tracked_pool[tracked_pool["change_7d_twd"].notna() & (tracked_pool["change_7d_twd"] < 0)].sort_values(
                "change_7d_twd", ascending=True
            )
            if not dropped_7d.empty:
                with st.expander(f"📉 近期降價最多排行（近 7 天有降價的顯卡，共 {len(dropped_7d)} 款）"):
                    st.dataframe(
                        dropped_7d[
                            ["chip", "display_name", "today_min_price", "change_7d_twd", "hist_low_price", "diff_from_hist_low", "best_store", "best_store_url"]
                        ].rename(
                            columns={
                                "chip": "晶片等級",
                                "display_name": "品牌與型號",
                                "today_min_price": "今日最低價",
                                "change_7d_twd": "近7天降幅",
                                "hist_low_price": "120天史低",
                                "diff_from_hist_low": "距史低差額",
                                "best_store": "最便宜通路",
                                "best_store_url": "賣場連結",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "今日最低價": st.column_config.NumberColumn("今日最低價", format="NT$ %d"),
                            "近7天降幅": st.column_config.NumberColumn("近7天降幅", format="NT$ %+d"),
                            "120天史低": st.column_config.NumberColumn("120天史低", format="NT$ %d"),
                            "距史低差額": st.column_config.NumberColumn("距史低差額", format="NT$ %+d"),
                            "賣場連結": st.column_config.LinkColumn("賣場連結", display_text="前往賣場 ↗"),
                        },
                    )
            st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)

    # 2. 兩步驟直覺選卡器（支援 URL 參數直達單卡 + 同時收錄可單買顯卡與限搭機品牌）
    st.markdown("<div class='section-title'>🔎 單卡價格體檢與歷史走勢</div>", unsafe_allow_html=True)
    eval_chips_set = set(eval_df["chip"].unique()) if not eval_df.empty else set()
    bundle_chips_set = set(bundle_only_df["chip"].unique()) if not bundle_only_df.empty else set()
    available_chips = [c for c in TARGET_CHIPS if c in eval_chips_set or c in bundle_chips_set]

    qp_chip = st.query_params.get("chip")
    qp_sku = st.query_params.get("sku")
    default_chip_idx = available_chips.index(qp_chip) if qp_chip in available_chips else 0

    col_f1, col_f2 = st.columns([1.05, 2.15])
    with col_f1:
        selected_chip = st.selectbox(
            "步驟 1：選擇顯卡等級（依遊戲需求）",
            options=available_chips,
            index=default_chip_idx,
            format_func=lambda c: CHIP_USAGE_GUIDE.get(c, c),
        )
    with col_f2:
        chip_sub_df = eval_df[eval_df["chip"] == selected_chip] if not eval_df.empty else pd.DataFrame()
        chip_bundle_df = bundle_only_df[bundle_only_df["chip"] == selected_chip] if not bundle_only_df.empty else pd.DataFrame()
        sku_label_map: dict[str, str] = {}
        for _, row in chip_sub_df.iterrows():
            sku_label_map[row["sku_key"]] = f"{row['signal_emoji']} {row['display_name']} —— 單卡 NT$ {row['today_min_price']:,}（{row['best_store']}）"
        for _, row in chip_bundle_df.iterrows():
            sku_label_map[row["sku_key"]] = f"🔒 [限搭機／組裝] {row['display_name']} —— NT$ {row['today_min_price']:,}（{row['best_store']}）"
        sku_options = list(sku_label_map.keys())
        default_sku_idx = sku_options.index(qp_sku) if qp_sku in sku_options else 0
        selected_sku = st.selectbox(
            "步驟 2：選擇品牌與散熱器版本",
            options=sku_options,
            index=default_sku_idx,
            format_func=lambda k: sku_label_map.get(k, k),
        )

    # 同步網址列參數，讓使用者直接複製網址即可分享指定顯卡給朋友
    if st.query_params.get("chip") != selected_chip or st.query_params.get("sku") != selected_sku:
        st.query_params["chip"] = selected_chip
        st.query_params["sku"] = selected_sku

    share_query_str = "?" + urlencode({"chip": selected_chip, "sku": selected_sku})

    if not chip_bundle_df.empty:
        st.info(
            f"📢 **{selected_chip} 通路現況**：目前開放「單買一張顯卡」共有 **{len(chip_sub_df)} 款**，"
            f"另有 **{len(chip_bundle_df)} 款**（含各品牌熱門型號）目前通路規定「限搭機／需整機組裝或組合包」才賣。"
            "上方選單與下方報價表皆已為您完整列出，🔒 標記者代表暫無單賣現貨。"
        )

    is_bundle_selected = selected_sku in set(chip_bundle_df["sku_key"]) if not chip_bundle_df.empty else False
    if not is_bundle_selected:
        sku_row = eval_df[eval_df["sku_key"] == selected_sku].iloc[0]
        sig = sku_row["signal"]
        sig_color = SIGNAL_META[sig]["color"]
        sig_bg = SIGNAL_BG_SOFT[sig]
        stock_badge = "✅ 單卡現貨供應" if sku_row["has_retail_in_stock"] else "⚠️ 目前缺貨或僅限搭機"
        diff_low_cur = int(sku_row.get("diff_from_hist_low", 0))
        hist_low_cur = int(sku_row.get("hist_low_price", sku_row["today_min_price"]))
        hist_low_dt_cur = str(sku_row.get("hist_low_date", sku_row["as_of_date"]))
        low_pill_html = (
            "<span class='low-pill low-pill-hit'>💎 正處 120 天史低價</span>"
            if diff_low_cur <= 0
            else f"<span class='low-pill'>距 120 天史低 +NT$ {diff_low_cur:,}（史低 {hist_low_cur:,}）</span>"
        )

        # 單卡焦點卡片
        st.markdown(
            f"""
            <div class="spotlight-card">
                <div class="spotlight-header">
                    <div>
                        <div class="spotlight-title">{sku_row['display_name']}</div>
                        <div class="spotlight-meta">
                            供貨狀態：{stock_badge} · 最便宜通路：{sku_row['best_store']} · 更新日期：{sku_row['as_of_date']}（{sku_row['data_source_label']}） {low_pill_html}
                        </div>
                    </div>
                    <div>{_render_signal_badge(sig)}</div>
                </div>
                <div class="advice-box" style="--accent:{sig_color};--bg-soft:{sig_bg};">
                    <strong>💬 買手建議：</strong>{sku_row['advice']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        act_c1, act_c2, _ = st.columns([1.8, 1.2, 2.0])
        with act_c1:
            if sku_row.get("best_store_url"):
                st.link_button(
                    f"🛒 前往 {sku_row['best_store']} 查看這張顯卡（NT$ {sku_row['today_min_price']:,}）↗",
                    url=str(sku_row["best_store_url"]),
                    type="secondary",
                    width="stretch",
                )
        with act_c2:
            with st.popover("🔗 分享這張顯卡連結", width="stretch"):
                st.markdown("**直接複製瀏覽器上方網址列傳給朋友即可！**\n\n對方點開就會自動跳轉到這張顯卡與走勢圖。")
                st.code(share_query_str, language="text")

        # 5 欄白話指標卡
        diff_val = int(sku_row["price_diff_twd"])
        if diff_val < 0:
            diff_title = "比平時便宜多少"
            diff_main = f"省 NT$ {abs(diff_val):,}"
        elif diff_val > 0:
            diff_title = "比平時貴了多少"
            diff_main = f"貴 NT$ {diff_val:,}"
        else:
            diff_title = "與平時均價相比"
            diff_main = "持平 NT$ 0"

        total_days_val = int(sku_row.get("total_tracked_days", sku_row["valid_days_60d"]))
        days_note = (
            f"均價採樣 {sku_row['valid_days_60d']} 天 / 累計 {total_days_val} 天"
            if total_days_val != sku_row["valid_days_60d"]
            else f"已追蹤 {sku_row['valid_days_60d']} 天"
        )
        pdr_sub = f"偏離均價 {sku_row['pdr_pct']:+.1f}%｜{days_note}" if pd.notna(sku_row["pdr_pct"]) else days_note
        pdr_accent = "#16A34A" if pd.notna(sku_row["pdr_pct"]) and sku_row["pdr_pct"] <= -threshold_pct else (
            "#DC2626" if pd.notna(sku_row["pdr_pct"]) and sku_row["pdr_pct"] >= threshold_pct else "#CA8A04"
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.markdown(
            _render_kpi_card("今日最低入手價", f"NT$ {sku_row['today_min_price']:,}", f"最便宜：{sku_row['best_store']}", "#10B981"),
            unsafe_allow_html=True,
        )
        k2.markdown(
            _render_kpi_card("今日市場行情價", f"NT$ {sku_row['today_median_price']:,.0f}", "各通路單卡中位價", "#2563EB"),
            unsafe_allow_html=True,
        )
        k3.markdown(
            _render_kpi_card("近 60 天平均價", f"NT$ {sku_row['ma60_price']:,.0f}", f"120天史低 NT$ {hist_low_cur:,}（{hist_low_dt_cur}）", "#64748B"),
            unsafe_allow_html=True,
        )
        k4.markdown(
            _render_kpi_card(diff_title, diff_main, pdr_sub, pdr_accent),
            unsafe_allow_html=True,
        )
        rank_txt = f"第 {sku_row['peer_rank']} / {sku_row['peer_count']} 名" if sku_row["peer_rank"] > 0 else "N/A"
        cpp_sub = f"每分效能 {sku_row['cpp']:.2f} 元（越低越好）" if pd.notna(sku_row["cpp"]) else ""
        k5.markdown(
            _render_kpi_card(f"同級 {sku_row['chip']} 划算排名", rank_txt, cpp_sub, "#7C3AED"),
            unsafe_allow_html=True,
        )
    else:
        b_row = chip_bundle_df[chip_bundle_df["sku_key"] == selected_sku].iloc[0]
        sig = SIGNAL_HOLD
        sig_color = SIGNAL_META[sig]["color"]
        sig_bg = SIGNAL_BG_SOFT[sig]
        price_kind_desc = "含主機板／電源組合總價" if b_row["is_multi_combo"] else "限搭機／整機組裝門檻價"
        advice_txt = (
            f"這張卡目前各大通路皆未開放「單買一張顯卡」，僅於「{b_row['best_store']}」提供"
            f"「{b_row['bundle_mode_label']}」方案（參考價格 NT$ {b_row['today_min_price']:,}）。"
            "為避免搭機價扭曲正常市場均價，系統不將其列入 CP 排行；若不需要順便組整台電腦，建議先觀望或改選同級可單買型號。"
        )
        st.markdown(
            f"""
            <div class="spotlight-card">
                <div class="spotlight-header">
                    <div>
                        <div class="spotlight-title">{b_row['display_name']}</div>
                        <div class="spotlight-meta">
                            供貨狀態：{b_row['bundle_mode_label']} · 通路：{b_row['best_store']} · 更新日期：{b_row['as_of_date']}
                        </div>
                    </div>
                    <div>{_render_signal_badge(sig)}</div>
                </div>
                <div class="advice-box" style="--accent:{sig_color};--bg-soft:{sig_bg};">
                    <strong>💬 買手建議：</strong>{advice_txt}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if b_row.get("best_store_url"):
            st.link_button(
                f"🛒 前往 {b_row['best_store']} 查看限搭機／組合包賣場（NT$ {b_row['today_min_price']:,}）↗",
                url=str(b_row["best_store_url"]),
                type="secondary",
            )
        bk1, bk2, bk3 = st.columns(3)
        bk1.markdown(
            _render_kpi_card(price_kind_desc, f"NT$ {b_row['today_min_price']:,}", f"通路：{b_row['best_store']}", "#CA8A04"),
            unsafe_allow_html=True,
        )
        hist_match = eval_df_all[eval_df_all["sku_key"] == selected_sku] if not eval_df_all.empty else pd.DataFrame()
        if not hist_match.empty:
            hrow = hist_match.iloc[0]
            bk2.markdown(
                _render_kpi_card("先前開放單買均價", f"NT$ {hrow['ma60_price']:,.0f}", f"過去單卡紀錄共 {int(hrow.get('total_tracked_days', hrow['valid_days_60d']))} 天（至 {hrow['as_of_date']}）", "#64748B"),
                unsafe_allow_html=True,
            )
        else:
            bk2.markdown(
                _render_kpi_card("先前開放單買紀錄", "尚無單卡售價", "近期皆以限搭機／組裝方式銷售", "#64748B"),
                unsafe_allow_html=True,
            )
        bk3.markdown(
            _render_kpi_card("購買限制提醒", "需搭機／合購", "無法單買顯卡本體", "#DC2626"),
            unsafe_allow_html=True,
        )
        sku_row = b_row

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # 歷史價格走勢折線圖（白話圖例）
    series_df = build_daily_sku_series(quotes_df, selected_sku, window_days=DEFAULT_PDR_WINDOW_DAYS)
    valid_raw_sku = filter_valid_retail_quotes(quotes_df)
    valid_raw_sku = valid_raw_sku[valid_raw_sku["sku_key"] == selected_sku]

    if not series_df.empty:
        fig = go.Figure()
        upper_band = series_df["ma60"] * (1.0 + threshold_pct / 100.0)
        lower_band = series_df["ma60"] * (1.0 - threshold_pct / 100.0)

        fig.add_trace(
            go.Scatter(
                x=series_df["quote_date"],
                y=upper_band,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=series_df["quote_date"],
                y=lower_band,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.08)",
                name=f"合理波動區間（均價 ±{threshold_pct:.0f}%）",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=series_df["quote_date"],
                y=series_df["ma60"],
                mode="lines",
                name="近 60 天平均價",
                line={"color": "#64748B", "dash": "dash", "width": 2},
                hovertemplate="近60天均價: NT$ %{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=series_df["quote_date"],
                y=series_df["daily_median"],
                mode="lines+markers",
                name="當日市場行情價",
                line={"color": "#2563EB", "width": 3, "shape": "spline", "smoothing": 0.4},
                marker={"size": 5, "color": "#2563EB"},
                hovertemplate="市場行情價: NT$ %{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=series_df["quote_date"],
                y=series_df["daily_min"],
                mode="lines",
                name="當日最低入手價",
                line={"color": "#10B981", "width": 1.8, "dash": "dot"},
                hovertemplate="最低入手價: NT$ %{y:,.0f}<extra></extra>",
            )
        )

        _style_plotly(fig, height=440)
        fig.update_layout(
            title={"text": f"{sku_row['display_name']} 價格走勢圖（藍線跌破灰色區間下緣＝划算低點）", "y": 0.96},
            margin={"l": 20, "r": 20, "t": 84, "b": 24},
            xaxis_title="日期",
            yaxis_title="新台幣售價（NT$）",
            yaxis_tickformat=",",
            hovermode="x unified",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig, width="stretch")

        # 直接呈現該張卡各通路比價表（全中文＋可點擊賣場連結）
        if not is_bundle_selected and not valid_raw_sku.empty:
            st.markdown("<div class='section-title'>🏪 這張卡在各通路的最新單卡報價</div>", unsafe_allow_html=True)
            latest_d = valid_raw_sku["quote_date"].max()
            latest_tbl = valid_raw_sku[valid_raw_sku["quote_date"] == latest_d].sort_values("price_twd", ascending=True).copy()
            latest_tbl["stock_zh"] = latest_tbl["stock_status"].map(STOCK_ZH_MAP).fillna(latest_tbl["stock_status"])
            latest_tbl["source_zh"] = latest_tbl["data_source"].map(SOURCE_ZH_MAP).fillna(latest_tbl["data_source"])
            store_compare_view = latest_tbl[
                ["store", "price_twd", "stock_zh", "raw_title", "quote_date", "source_url"]
            ].rename(
                columns={
                    "store": "通路名稱",
                    "price_twd": "單卡售價",
                    "stock_zh": "供貨狀態",
                    "raw_title": "通路原始品名",
                    "quote_date": "報價日期",
                    "source_url": "賣場連結",
                }
            )
            st.dataframe(
                store_compare_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "單卡售價": st.column_config.NumberColumn("單卡售價", format="NT$ %d"),
                    "賣場連結": st.column_config.LinkColumn("賣場連結", display_text="前往賣場 ↗"),
                },
            )

    # 同晶片搭機組裝 / 組合包真實報價參考（若單卡選擇少於 4 款則自動展開，讓使用者一次看清所有品牌）
    bundle_chip = quotes_df[
        (quotes_df["chip"] == selected_chip)
        & (quotes_df["sale_type"] == "bundle_only")
        & (quotes_df["anomaly_flag"] == 0)
    ].copy()
    if not bundle_chip.empty:
        latest_b_date = bundle_chip["quote_date"].max()
        bundle_chip = bundle_chip[bundle_chip["quote_date"] == latest_b_date].sort_values("price_twd", ascending=True)
        with st.expander(
            f"📦 查看 {selected_chip} 各通路「限搭機／組裝／組合包」全部型號與價格（{len(bundle_chip)} 筆，不計入單卡均價）",
            expanded=(len(chip_sub_df) <= 3 or is_bundle_selected),
        ):
            bundle_view = bundle_chip[["store", "brand", "price_twd", "raw_title", "quote_date", "source_url"]].rename(
                columns={
                    "store": "通路名稱",
                    "brand": "品牌",
                    "price_twd": "搭機／組合包價格",
                    "raw_title": "通路原始品名",
                    "quote_date": "報價日期",
                    "source_url": "賣場連結",
                }
            )
            st.dataframe(
                bundle_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "搭機／組合包價格": st.column_config.NumberColumn("搭機／組合包價格", format="NT$ %d"),
                    "賣場連結": st.column_config.LinkColumn("賣場連結", display_text="前往賣場 ↗"),
                },
            )

    # 3. 多張顯卡價格走勢同圖疊加比較（一次對比 2～4 張卡）
    if not eval_df.empty and len(eval_df) >= 2:
        st.markdown("<div class='section-title'>📈 多張顯卡價格走勢同圖對比（一次比 2～4 張卡）</div>", unsafe_allow_html=True)
        cmp_name_map = dict(zip(eval_df["sku_key"], eval_df["display_name"]))
        all_cmp_options = eval_df["sku_key"].tolist()
        # 預設帶入目前所選等級最便宜的前 3 張單卡，若不足則補全站前 3 張
        default_cmp = chip_sub_df["sku_key"].tolist()[:3] if not chip_sub_df.empty else []
        if len(default_cmp) < 2:
            for k in all_cmp_options:
                if k not in default_cmp:
                    default_cmp.append(k)
                if len(default_cmp) >= 3:
                    break
        selected_cmp_skus = st.multiselect(
            "選擇 2～4 張想同圖比較的顯卡（可跨晶片或同級不同品牌比較）",
            options=all_cmp_options,
            default=default_cmp[:3],
            max_selections=4,
            format_func=lambda k: cmp_name_map.get(k, k),
            key="multi_gpu_compare",
        )
        if len(selected_cmp_skus) >= 2:
            fig_cmp = go.Figure()
            cmp_palette = ["#2563EB", "#16A34A", "#DC2626", "#7C3AED"]
            for idx_c, c_sku in enumerate(selected_cmp_skus):
                c_series = build_daily_sku_series(quotes_df, c_sku, window_days=DEFAULT_PDR_WINDOW_DAYS)
                if not c_series.empty:
                    fig_cmp.add_trace(
                        go.Scatter(
                            x=c_series["quote_date"],
                            y=c_series["daily_min"],
                            mode="lines",
                            name=cmp_name_map.get(c_sku, c_sku),
                            line={"color": cmp_palette[idx_c % len(cmp_palette)], "width": 2.6},
                            hovertemplate=f"{cmp_name_map.get(c_sku, c_sku)}: NT$ %{{y:,.0f}}<extra></extra>",
                        )
                    )
            _style_plotly(fig_cmp, height=430)
            fig_cmp.update_layout(
                title={"text": "多張顯卡每日最低入手價同圖走勢比較", "y": 0.97},
                margin={"l": 20, "r": 20, "t": 52, "b": 86},
                xaxis_title="日期",
                yaxis_title="新台幣最低價（NT$）",
                yaxis_tickformat=",",
                hovermode="x unified",
                legend={"orientation": "h", "yanchor": "top", "y": -0.2, "xanchor": "center", "x": 0.5},
            )
            st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False})

            cmp_tbl = eval_df[eval_df["sku_key"].isin(selected_cmp_skus)][
                ["display_name", "today_min_price", "ma60_price", "hist_low_price", "diff_from_hist_low", "cpp", "best_store", "best_store_url"]
            ].rename(
                columns={
                    "display_name": "品牌與型號",
                    "today_min_price": "今日最低價",
                    "ma60_price": "近60天均價",
                    "hist_low_price": "120天史低",
                    "diff_from_hist_low": "距史低差額",
                    "cpp": "每分效能花費",
                    "best_store": "最便宜通路",
                    "best_store_url": "賣場連結",
                }
            )
            st.dataframe(
                cmp_tbl,
                width="stretch",
                hide_index=True,
                column_config={
                    "今日最低價": st.column_config.NumberColumn("今日最低價", format="NT$ %d"),
                    "近60天均價": st.column_config.NumberColumn("近60天均價", format="NT$ %d"),
                    "120天史低": st.column_config.NumberColumn("120天史低", format="NT$ %d"),
                    "距史低差額": st.column_config.NumberColumn("距史低差額", format="NT$ %+d"),
                    "每分效能花費": st.column_config.NumberColumn("每分效能花費", format="$ %.3f"),
                    "賣場連結": st.column_config.LinkColumn("賣場連結", display_text="前往賣場 ↗"),
                },
            )
        elif len(selected_cmp_skus) == 1:
            st.caption("請再多選 1 張顯卡，即可開啟同圖價格走勢比較。")

    # 全型號總覽表（全白話欄位＋格式化數字＋120天史低價）
    st.markdown("<div class='section-title'>📋 所有顯示卡最新比價與燈號總表</div>", unsafe_allow_html=True)
    if not eval_df.empty:
        summary_export_df = eval_df[
            [
                "signal_label",
                "chip",
                "display_name",
                "today_min_price",
                "best_store",
                "ma60_price",
                "hist_low_price",
                "diff_from_hist_low",
                "price_diff_twd",
                "pdr_pct",
                "cpp",
                "peer_rank",
                "valid_days_60d",
                "total_tracked_days",
                "data_source_label",
            ]
        ].rename(
            columns={
                "signal_label": "買賣建議",
                "chip": "晶片等級",
                "display_name": "品牌與型號",
                "today_min_price": "最低入手價",
                "best_store": "最便宜通路",
                "ma60_price": "近60天均價",
                "hist_low_price": "120天史低價",
                "diff_from_hist_low": "距史低差額",
                "price_diff_twd": "與均價價差",
                "pdr_pct": "漲跌幅 (%)",
                "cpp": "每分效能花費",
                "peer_rank": "同級CP排名",
                "valid_days_60d": "均價採樣天數",
                "total_tracked_days": "120天累計天數",
                "data_source_label": "資料類型",
            }
        )
        st.dataframe(
            summary_export_df,
            width="stretch",
            hide_index=True,
            column_config={
                "最低入手價": st.column_config.NumberColumn("最低入手價", format="NT$ %d"),
                "近60天均價": st.column_config.NumberColumn("近60天均價", format="NT$ %d"),
                "120天史低價": st.column_config.NumberColumn("120天史低價", format="NT$ %d"),
                "距史低差額": st.column_config.NumberColumn("距史低差額", format="NT$ %+d"),
                "與均價價差": st.column_config.NumberColumn("與均價價差", format="NT$ %+d"),
                "漲跌幅 (%)": st.column_config.NumberColumn("漲跌幅 (%)", format="%+.2f%%"),
                "每分效能花費": st.column_config.NumberColumn("每分效能花費 (元/分)", format="$ %.3f"),
                "同級CP排名": st.column_config.NumberColumn("同級CP排名", format="第 %d 名"),
                "均價採樣天數": st.column_config.NumberColumn("均價採樣天數", format="%d 天"),
                "120天累計天數": st.column_config.NumberColumn("120天累計天數", format="%d 天"),
            },
        )
        st.download_button(
            label="📥 下載完整比價總表 (Excel / CSV)",
            data=summary_export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"gpu_radar_prices_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
        )
    else:
        st.info("目前篩選條件下尚無可單買之盒裝顯卡，請查看上方之「限搭機／組裝」型號清單或放寬左側預算條件。")

# ==================== TAB 2：CP 值划算排行榜 ====================
with tab2:
    st.markdown(
        """
        <div class="guide-banner">
            <strong>💡 怎麼看 CP 值排行？</strong> 我們將每張顯卡的「<strong>最低入手價 ÷ 3DMark 遊戲跑分</strong>」，算出「每買 1 分遊戲效能要花幾塊錢」。
            <br>👉 <strong>橫條越短、排越上面，代表每一塊錢換到的效能越多、越划算！</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cpp_scope = st.radio(
        "選擇比較方式",
        options=[
            "同等級內比划算（推薦：例如只比較各品牌的 RTX 5070）",
            "跨等級總排行（一次看 RTX 5060 ～ 5090 誰最超值）",
        ],
        horizontal=True,
    )

    if cpp_scope.startswith("同等級"):
        cpp_chip = st.selectbox(
            "選擇想比較的顯卡等級",
            options=available_chips,
            format_func=lambda c: CHIP_USAGE_GUIDE.get(c, c),
            key="cpp_chip_sel",
        )
        sub_cpp = eval_df[eval_df["chip"] == cpp_chip].sort_values("cpp", ascending=True) if not eval_df.empty else pd.DataFrame()
        if sub_cpp.empty:
            st.info(f"📢 **{cpp_chip}** 目前各通路皆未開放「單買一張顯卡」（多採限搭機或組合包販售），因此暫無單卡 CP 值長條圖，請見下方「僅限搭機／組裝型號一覽」。")
        else:
            peer_med = sub_cpp["peer_cpp_median"].iloc[0]
            signal_color_map = {
                f"{meta['emoji']} {sig}": meta["color"] for sig, meta in SIGNAL_META.items()
            }
            fig_cpp = px.bar(
                sub_cpp,
                x="cpp",
                y="display_name",
                orientation="h",
                color="signal_label",
                color_discrete_map=signal_color_map,
                text=sub_cpp["cpp"].map(lambda v: f"{v:.2f} 元/分"),
                title=f"{cpp_chip} 各品牌版本划算度排行（越短越划算｜3DMark 基準跑分：{sub_cpp['benchmark_score'].iloc[0]:,.0f} 分）",
                labels={"cpp": "每 1 分遊戲效能花費（新台幣元，越低越划算）", "display_name": "", "signal_label": "目前燈號"},
            )
            if pd.notna(peer_med):
                fig_cpp.add_vline(
                    x=peer_med,
                    line_dash="dash",
                    line_color="#0F172A",
                    line_width=2,
                    annotation_text=f"同級合理中位線：{peer_med:.2f} 元",
                    annotation_position="bottom right",
                )
            fig_cpp.update_traces(
                textposition="inside",
                insidetextanchor="end",
                textfont={"color": "#FFFFFF", "size": 12},
            )
            _style_plotly(fig_cpp, height=max(360, len(sub_cpp) * 46 + 110))
            fig_cpp.update_layout(
                yaxis={"categoryorder": "total descending", "dtick": 1},
                xaxis={"range": [0, float(sub_cpp["cpp"].max()) * 1.15]},
            )
            st.plotly_chart(fig_cpp, width="stretch")
    else:
        sub_cpp = eval_df.dropna(subset=["cpp"]).sort_values("cpp", ascending=True)
        chip_colors = {
            "RTX 5060": "#10B981",
            "RTX 5060 Ti": "#059669",
            "RTX 5060 Ti SUPER": "#047857",
            "RTX 5070": "#3B82F6",
            "RTX 5070 Ti": "#1D4ED8",
            "RTX 5070 Ti SUPER": "#1E40AF",
            "RTX 5080": "#8B5CF6",
            "RTX 5080 Ti": "#6D28D9",
            "RTX 5080 Ti SUPER": "#5B21B6",
            "RTX 5090": "#F59E0B",
        }
        fig_cpp = px.bar(
            sub_cpp,
            x="cpp",
            y="display_name",
            orientation="h",
            color="chip",
            color_discrete_map=chip_colors,
            text=sub_cpp["cpp"].map(lambda v: f"{v:.2f} 元"),
            title="RTX 5060 ～ 5090 全系列每分效能花費總排行（越上面 CP 值越高）",
            labels={"cpp": "每 1 分遊戲效能花費（新台幣元，越低越划算）", "display_name": "", "chip": "顯卡等級"},
        )
        fig_cpp.update_traces(textposition="outside", cliponaxis=False)
        _style_plotly(fig_cpp, height=max(500, len(sub_cpp) * 32 + 110))
        fig_cpp.update_layout(yaxis={"categoryorder": "total descending", "dtick": 1})
        st.plotly_chart(fig_cpp, width="stretch")

    if not bundle_only_df.empty:
        with st.expander(
            f"🔒 補充參考：目前僅限搭機／組裝販售、尚未開放單買的顯卡（共 {len(bundle_only_df)} 款，含 RTX 5070 Ti / 5080 / 5090）",
            expanded=True,
        ):
            st.caption("註：以下型號目前僅能隨整機組裝或搭配主機板購買，未開放單買一張顯卡，因此不納入上方單卡 CP 排名。")
            st.dataframe(
                bundle_only_df[["chip", "display_name", "bundle_mode_label", "today_min_price", "best_store", "raw_title", "best_store_url"]].rename(
                    columns={
                        "chip": "顯卡晶片",
                        "display_name": "品牌與型號",
                        "bundle_mode_label": "購買限制",
                        "today_min_price": "參考價格",
                        "best_store": "通路名稱",
                        "raw_title": "通路原始品名",
                        "best_store_url": "賣場連結",
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "參考價格": st.column_config.NumberColumn("參考價格", format="NT$ %d"),
                    "賣場連結": st.column_config.LinkColumn("賣場連結", display_text="前往賣場 ↗"),
                },
            )

    st.markdown("<div class='section-title'>🎮 各等級顯卡效能定位與官方定價參考</div>", unsafe_allow_html=True)
    bench_view = benchmarks_df.copy()
    # 只預設顯示目前資料庫有報價的晶片，或展開顯示預留之 Ti SUPER 規格
    active_chip_set = set(eval_df_all["chip"].unique()) | bundle_chips_set
    show_unreleased = st.checkbox("一併顯示尚未上市／預留支援之 Ti SUPER 基準規格", value=False)
    if not show_unreleased:
        bench_view = bench_view[bench_view["chip"].isin(active_chip_set)]
    bench_view["positioning"] = bench_view["chip"].map(
        {
            "RTX 5060": "1080p 高幀率電競",
            "RTX 5060 Ti": "進階 1080p / 入門 2K（含 8G/16G 版本）",
            "RTX 5060 Ti SUPER": "甜品級 2K 高畫質（預留支援）",
            "RTX 5070": "2K 解析度 3A 大作高畫質主力",
            "RTX 5070 Ti": "高階 2K 極致幀率 / 入門 4K 光追",
            "RTX 5070 Ti SUPER": "準旗艦 4K 光追（預留支援）",
            "RTX 5080": "4K 解析度高畫質光追暢玩",
            "RTX 5080 Ti": "次旗艦 4K 高幀率（預留支援）",
            "RTX 5080 Ti SUPER": "次旗艦滿血 4K / AI（預留支援）",
            "RTX 5090": "4K 頂級效能／本地端 AI 模型與創作",
        }
    )
    st.dataframe(
        bench_view[["chip", "positioning", "vram_gb", "score", "msrp_twd"]].rename(
            columns={
                "chip": "顯卡晶片",
                "positioning": "適合玩家與用途",
                "vram_gb": "顯示記憶體",
                "score": "3DMark Time Spy 跑分",
                "msrp_twd": "NVIDIA 官方建議起售價",
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "顯示記憶體": st.column_config.NumberColumn("顯示記憶體", format="%d GB"),
            "3DMark Time Spy 跑分": st.column_config.NumberColumn("3DMark 遊戲跑分", format="%d 分"),
            "NVIDIA 官方建議起售價": st.column_config.NumberColumn("官方建議起售價", format="NT$ %d"),
        },
    )
    st.caption("註：官方建議起售價為 NVIDIA 上市初期最低公版定價（RTX 5060 Ti 8GB 為 NT$ 13,790 起、16GB 為 NT$ 15,590 起）；實際台灣通路售價會因品牌散熱超頻版本及記憶體供需波動而高於起售價。")

# ==================== TAB 3：顯示卡效能天梯圖（NVIDIA + AMD） ====================
with tab_tier:
    st.markdown(
        """
        <div class="guide-banner">
            <strong>📊 顯卡效能天梯圖（NVIDIA GeForce × AMD Radeon 同場對比）</strong>
            <br>統一採用 <strong>3DMark Time Spy 圖形項目</strong>公版基準分數排序（非各家特挑超頻分），讓您一眼看懂 <strong>N 卡與 A 卡誰強誰弱、跨世代升級幅度有多少</strong>！
        </div>
        """,
        unsafe_allow_html=True,
    )

    ladder_df = pd.DataFrame(GPU_TIER_LADDER).sort_values("score", ascending=False).reset_index(drop=True)
    # 帶入目前台灣三大通路即時單卡最低價（若有追蹤該型號）
    if not eval_df_all.empty:
        live_min_by_chip = eval_df_all.groupby("chip")["today_min_price"].min().to_dict()
        ladder_df["live_min_twd"] = ladder_df["model"].map(live_min_by_chip)
    else:
        ladder_df["live_min_twd"] = None

    tf1, tf2, tf3 = st.columns([1.2, 1.4, 1.2])
    with tf1:
        brand_filter = st.radio(
            "顯示品牌陣營",
            options=["全部對比（NVIDIA + AMD）", "僅看 NVIDIA", "僅看 AMD"],
            horizontal=False,
        )
    with tf2:
        gen_filter = st.radio(
            "顯示世代範圍",
            options=["全世代（含 RTX 40 / RX 7000 對照）", "僅最新世代（RTX 50 + RX 9000）"],
            horizontal=False,
        )
    with tf3:
        baseline_choice = st.radio(
            "效能百分比基準",
            options=["以 RTX 5060 為 100%（看強幾倍）", "以 RTX 5090 為 100%（看與卡皇差距）"],
            horizontal=False,
        )

    view_ladder = ladder_df.copy()
    if brand_filter == "僅看 NVIDIA":
        view_ladder = view_ladder[view_ladder["brand"] == "NVIDIA"]
    elif brand_filter == "僅看 AMD":
        view_ladder = view_ladder[view_ladder["brand"] == "AMD"]
    if gen_filter.startswith("僅最新"):
        view_ladder = view_ladder[view_ladder["gen"].str.startswith("最新世代")]

    base_model = "RTX 5060" if baseline_choice.startswith("以 RTX 5060") else "RTX 5090"
    base_score = float(ladder_df.loc[ladder_df["model"] == base_model, "score"].iloc[0])
    view_ladder = view_ladder.sort_values("score", ascending=False).reset_index(drop=True)
    view_ladder["rank"] = range(1, len(view_ladder) + 1)
    view_ladder["rel_pct"] = ((view_ladder["score"] / base_score) * 100.0).round(1)
    view_ladder["label_name"] = view_ladder.apply(
        lambda r: f"#{r['rank']}  {r['brand']} {r['model']} ({r['vram']})" + (" ★" if r["tracked"] else ""),
        axis=1,
    )
    view_ladder["bar_text"] = view_ladder.apply(
        lambda r: f"{r['score']:,} ({r['rel_pct']:.0f}%)"
        + (f" · NT$ {int(r['live_min_twd']):,}" if pd.notna(r["live_min_twd"]) else ""),
        axis=1,
    )

    fig_ladder = px.bar(
        view_ladder,
        x="score",
        y="label_name",
        orientation="h",
        color="brand",
        color_discrete_map={"NVIDIA": "#16A34A", "AMD": "#DC2626"},
        text="bar_text",
        title="顯示卡效能天梯圖（★ 為即時追蹤型號）",
        labels={"score": "3DMark Time Spy 圖形分數（越高越強）", "label_name": "", "brand": ""},
    )
    fig_ladder.update_traces(
        textposition="outside",
        cliponaxis=False,
        textfont={"size": 11, "color": "#1E293B"},
    )
    # 加上 2K 與 4K 門檻虛線（左右錯開標籤避免窄螢幕重疊）
    max_x = float(view_ladder["score"].max()) if not view_ladder.empty else 50000.0
    if max_x >= 20000:
        fig_ladder.add_vline(
            x=20000,
            line_dash="dot",
            line_color="#2563EB",
            annotation_text="2K 門檻",
            annotation_position="top left",
            annotation_font_size=11,
        )
    if max_x >= 28000:
        fig_ladder.add_vline(
            x=28000,
            line_dash="dot",
            line_color="#7C3AED",
            annotation_text="4K 門檻",
            annotation_position="top right",
            annotation_font_size=11,
        )
    _style_plotly(fig_ladder, height=max(460, len(view_ladder) * 34 + 135))
    fig_ladder.update_layout(
        title={"font": {"size": 16}, "y": 0.97},
        yaxis={"categoryorder": "array", "categoryarray": view_ladder["label_name"].tolist()[::-1], "dtick": 1},
        xaxis={"range": [0, max_x * 1.38]},
        margin={"t": 88, "b": 48, "l": 10, "r": 24},
        legend={"title_text": "", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    st.plotly_chart(fig_ladder, width="stretch", config={"displayModeBar": False})

    # 兩張卡快速 PK 效能差距小工具
    st.markdown("<div class='section-title'>⚔️ 兩張顯卡直接 PK 效能差距（N 卡 vs A 卡快速比對）</div>", unsafe_allow_html=True)
    all_models = [f"{r['brand']} {r['model']}" for _, r in ladder_df.iterrows()]
    pk1, pk2 = st.columns(2)
    with pk1:
        default_a = all_models.index("NVIDIA RTX 5070 Ti") if "NVIDIA RTX 5070 Ti" in all_models else 0
        card_a = st.selectbox("選擇顯卡 A（基準）", options=all_models, index=default_a, key="pk_a")
    with pk2:
        default_b = all_models.index("AMD RX 9070 XT") if "AMD RX 9070 XT" in all_models else min(1, len(all_models) - 1)
        card_b = st.selectbox("選擇顯卡 B（比較對象）", options=all_models, index=default_b, key="pk_b")

    row_a = ladder_df[ladder_df.apply(lambda r: f"{r['brand']} {r['model']}" == card_a, axis=1)].iloc[0]
    row_b = ladder_df[ladder_df.apply(lambda r: f"{r['brand']} {r['model']}" == card_b, axis=1)].iloc[0]
    diff_pct = ((float(row_b["score"]) - float(row_a["score"])) / float(row_a["score"])) * 100.0
    if abs(diff_pct) < 3.0:
        pk_msg = f"**{card_b}** 與 **{card_a}** 效能幾乎打平（差距僅 `{diff_pct:+.1f}%`），選價格更便宜或支援功能更符合需求的那張即可！"
    elif diff_pct > 0:
        pk_msg = f"**{card_b}**（{int(row_b['score']):,} 分）比 **{card_a}**（{int(row_a['score']):,} 分）強約 **`+{diff_pct:.1f}%`**！"
    else:
        pk_msg = f"**{card_a}**（{int(row_a['score']):,} 分）比 **{card_b}**（{int(row_b['score']):,} 分）強約 **`+{abs(diff_pct):.1f}%`**！"

    p1, p2, p3 = st.columns(3)
    p1.markdown(_render_kpi_card(f"{card_a} 跑分", f"{int(row_a['score']):,} 分", f"{row_a['vram']} · {row_a['tier']}", "#16A34A" if row_a["brand"] == "NVIDIA" else "#DC2626"), unsafe_allow_html=True)
    p2.markdown(_render_kpi_card(f"{card_b} 跑分", f"{int(row_b['score']):,} 分", f"{row_b['vram']} · {row_b['tier']}", "#16A34A" if row_b["brand"] == "NVIDIA" else "#DC2626"), unsafe_allow_html=True)
    p3.markdown(_render_kpi_card("效能差距（B 相對 A）", f"{diff_pct:+.1f}%", f"分差 {int(row_b['score']) - int(row_a['score']):+,} 分", "#2563EB"), unsafe_allow_html=True)
    st.info(f"⚔️ **PK 結論：** {pk_msg}")

    st.markdown("<div class='section-title'>📋 NVIDIA × AMD 效能天梯完整數據表</div>", unsafe_allow_html=True)
    ladder_export = view_ladder[
        ["rank", "brand", "model", "vram", "score", "rel_pct", "tier", "resolution", "live_min_twd"]
    ].rename(
        columns={
            "rank": "天梯排名",
            "brand": "陣營",
            "model": "顯示卡型號",
            "vram": "記憶體",
            "score": "3DMark Time Spy 圖形分",
            "rel_pct": f"相對 {base_model} (%)",
            "tier": "效能分級",
            "resolution": "建議解析度與用途",
            "live_min_twd": "本站今日單卡最低價",
        }
    )
    st.dataframe(
        ladder_export,
        width="stretch",
        hide_index=True,
        column_config={
            "天梯排名": st.column_config.NumberColumn("排名", format="#%d"),
            "3DMark Time Spy 圖形分": st.column_config.NumberColumn("Time Spy 圖形分", format="%d 分"),
            f"相對 {base_model} (%)": st.column_config.NumberColumn(f"相對 {base_model}", format="%.1f%%"),
            "本站今日單卡最低價": st.column_config.NumberColumn("今日單卡最低價", format="NT$ %d"),
        },
    )
    st.download_button(
        label="📥 下載 NVIDIA + AMD 天梯對照表 (CSV)",
        data=ladder_export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"gpu_tier_ladder_{dt.date.today().isoformat()}.csv",
        mime="text/csv",
    )
    st.caption("註：天梯分數採 3DMark Time Spy DirectX 12 圖形項目平均參考分（反映傳統光柵化效能，不含 DLSS / FSR 畫格生成倍增效果）；各品牌超頻版實測可能略有 ±3~5% 浮動。")

# ==================== TAB 4：歷史準確度驗證 ====================
with tab3:
    st.markdown(
        """
        <div class="guide-banner">
            <strong>🎯 這套「綠燈買、紅燈等」的建議真的準嗎？</strong>
            <br>我們將系統放回過去 90 天的真實時間軸逐日測試（模擬站在過去每一天、完全不偷看未來價格），檢驗每次亮起「🟢 推薦入手」後，是不是真的幫消費者買在相對低點！
        </div>
        """,
        unsafe_allow_html=True,
    )

    horizon = st.selectbox(
        "檢驗買進後幾天的價格變化？",
        options=[7, 14, 21, 30],
        index=1,
        format_func=lambda d: f"觀察買進後 {d} 天的市場走勢",
    )

    bt_df, bt_summary = _cached_backtest(
        db_ver,
        sources_tuple,
        chips_tuple,
        horizon,
        int(min_days),
        -float(threshold_pct),
        float(threshold_pct),
    )

    if bt_df.empty:
        tracked_days = int(quotes_df["quote_date"].nunique()) if not quotes_df.empty else 0
        st.info(
            f"📅 目前真實歷史資料已累積 **{tracked_days} 天**（需累積滿 {int(min_days) + horizon + 1} 天以上才能執行真實 Walk-Forward 歷史準確度回測）。\n\n"
            "您可以每天透過左側「🔄 立即抓取三大通路最新實價」（或設定 `每日自動抓價.bat`）累積真實紀錄，或於左側「🛠️ 進階設定與外部資料匯入」匯入歷史 CSV 檔案。"
        )
    else:
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(
            _render_kpi_card("歷史模擬測試總數", f"{bt_summary['total_evaluated']} 次", f"逐日檢驗未來 {horizon} 天表現", "#2563EB"),
            unsafe_allow_html=True,
        )
        b2.markdown(
            _render_kpi_card(
                "🟢 綠燈低點成功率",
                f"{bt_summary['buy_hit_rate_pct']}%" if bt_summary["buy_hit_rate_pct"] is not None else "無觸發 (0 次)",
                f"共亮綠燈 {bt_summary['buy_count']} 次（期間整體行情偏漲，系統未亂推買進）"
                if bt_summary["buy_count"] == 0
                else f"共亮綠燈 {bt_summary['buy_count']} 次（買後未再續跌）",
                "#16A34A",
            ),
            unsafe_allow_html=True,
        )
        b3.markdown(
            _render_kpi_card(
                f"🟢 綠燈買後 {horizon} 天市價變化",
                f"{bt_summary['buy_avg_future_change_pct']:+.2f}%"
                if bt_summary["buy_avg_future_change_pct"] is not None
                else "無觸發",
                "僅在出現低點降價時觸發綠燈" if bt_summary["buy_count"] == 0 else "正值代表買完後市價就漲回去了",
                "#0EA5E9",
            ),
            unsafe_allow_html=True,
        )
        b4.markdown(
            _render_kpi_card(
                f"🔴 紅燈勸退成功降價率",
                f"{bt_summary['wait_drop_rate_pct']}%" if bt_summary["wait_drop_rate_pct"] is not None else "N/A",
                f"共亮紅燈 {bt_summary['wait_count']} 次（等 {horizon} 天後確實回跌）",
                "#DC2626",
            ),
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-title'>🎯 親眼看看：過去亮綠燈與紅燈的位置準不準？</div>", unsafe_allow_html=True)
        sku_name_lookup = dict(zip(eval_df_all["sku_key"], eval_df_all["display_name"]))
        sku_sig_counts = (
            bt_df[bt_df["signal"].isin([SIGNAL_BUY, SIGNAL_WAIT])]
            .groupby("sku_key")
            .size()
            .to_dict()
        )
        bt_sku_options = sorted(
            bt_df["sku_key"].unique(),
            key=lambda s: (-sku_sig_counts.get(s, 0), s),
        )
        bt_sku = st.selectbox(
            "選擇一張顯卡查看歷史買賣點標記",
            options=bt_sku_options,
            format_func=lambda k: f"{sku_name_lookup.get(k, k)}（曾觸發 {sku_sig_counts.get(k, 0)} 次買賣提醒）",
        )
        bt_sub = bt_df[bt_df["sku_key"] == bt_sku]
        s_sub = build_daily_sku_series(quotes_df, bt_sku)

        fig_bt = go.Figure()
        fig_bt.add_trace(
            go.Scatter(
                x=s_sub["quote_date"],
                y=s_sub["daily_median"],
                mode="lines",
                name="每日市場行情價",
                line={"color": "#334155", "width": 2.4},
                hovertemplate="市場行情價: NT$ %{y:,.0f}<extra></extra>",
            )
        )
        for sig_type, color, symbol, label_zh in [
            (SIGNAL_BUY, "#16A34A", "triangle-up", "🟢 當時亮綠燈（低點買進提醒）"),
            (SIGNAL_WAIT, "#DC2626", "triangle-down", "🔴 當時亮紅燈（高點緩買提醒）"),
        ]:
            pts = bt_sub[bt_sub["signal"] == sig_type]
            if not pts.empty:
                fig_bt.add_trace(
                    go.Scatter(
                        x=pts["eval_date"],
                        y=pts["entry_price"],
                        mode="markers",
                        name=label_zh,
                        marker={"color": color, "size": 12, "symbol": symbol, "line": {"color": "#FFFFFF", "width": 1.3}},
                        hovertemplate=f"{label_zh}: NT$ %{{y:,.0f}}<extra></extra>",
                    )
                )
        _style_plotly(fig_bt, height=420)
        fig_bt.update_layout(
            title={"text": f"{sku_name_lookup.get(bt_sku, bt_sku)} —— 綠燈（▲）皆出現在波段谷底、紅燈（▼）皆出現在波段高點", "y": 0.96},
            margin={"l": 20, "r": 20, "t": 84, "b": 24},
            xaxis_title="日期",
            yaxis_title="新台幣售價（NT$）",
            yaxis_tickformat=",",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_bt, width="stretch")

        with st.expander("📊 查看不同漲跌門檻（±3% / ±5% / ±7%）之回測數據比較與匯出"):
            sens_df = _cached_sensitivity(db_ver, sources_tuple, chips_tuple, horizon)
            st.dataframe(sens_df, width="stretch", hide_index=True)
            dl_c1, dl_c2, _ = st.columns([1.3, 1.3, 2.4])
            with dl_c1:
                st.download_button(
                    label="📥 下載門檻比較表 (CSV)",
                    data=sens_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"gpu_backtest_sensitivity_{dt.date.today().isoformat()}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl_c2:
                st.download_button(
                    label="📥 下載完整回測紀錄 (CSV)",
                    data=bt_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"gpu_backtest_details_{dt.date.today().isoformat()}.csv",
                    mime="text/csv",
                    width="stretch",
                )

# ==================== TAB 4：防坑過濾與異常把關 ====================
with tab4:
    st.markdown(
        """
        <div class="guide-banner">
            <strong>🛡️ 買顯卡最怕遇到「假低價」陷阱！</strong>
            <br>很多看似超便宜的報價其實是「<strong>限搭整台主機、強迫綁大禮包、拆封福利品、二手礦卡</strong>」或是店家標錯價。
            系統已自動將這些商品從正常單卡比價中隔離，確保上方均價與燈號 100% 純淨，同時保留清單與賣場連結供您隨時查證！
        </div>
        """,
        unsafe_allow_html=True,
    )

    non_retail = quotes_df[quotes_df["sale_type"] != "retail_single"]
    anomalies = quotes_df[quotes_df["anomaly_flag"] == 1]

    a1, a2, a3 = st.columns(3)
    a1.markdown(
        _render_kpi_card("純淨單卡新品報價", f"{len(filter_valid_retail_quotes(quotes_df)):,} 筆", "納入正常行情與燈號計算", "#16A34A"),
        unsafe_allow_html=True,
    )
    a2.markdown(
        _render_kpi_card("已攔截之搭機／非新品", f"{len(non_retail):,} 筆", "限組裝 / 組合包 / 福利品 / 二手", "#CA8A04"),
        unsafe_allow_html=True,
    )
    a3.markdown(
        _render_kpi_card("已攔截之異常高低價", f"{len(anomalies):,} 筆", "疑似標錯價或天價溢價", "#DC2626"),
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-title'>⚠️ 疑似標錯價或異常天價清單（已排除計算，附原網頁供查證）</div>", unsafe_allow_html=True)
    if anomalies.empty:
        st.success("目前沒有偵測到異常標價商品！")
    else:
        anom_export_df = anomalies[
            ["quote_date", "store", "chip", "raw_title", "price_twd", "anomaly_reason", "source_url"]
        ].rename(
            columns={
                "quote_date": "日期",
                "store": "通路",
                "chip": "顯卡晶片",
                "raw_title": "通路原始品名",
                "price_twd": "異常標價",
                "anomaly_reason": "系統攔截原因",
                "source_url": "原始賣場連結",
            }
        )
        st.dataframe(
            anom_export_df,
            width="stretch",
            hide_index=True,
            column_config={
                "異常標價": st.column_config.NumberColumn("異常標價", format="NT$ %d"),
                "原始賣場連結": st.column_config.LinkColumn("原始賣場連結", display_text="前往查看 ↗"),
            },
        )
        st.download_button(
            label="📥 下載異常價格清單 (CSV)",
            data=anom_export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"gpu_anomalies_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
        )

    st.markdown("<div class='section-title'>📦 已自動隔離之「限組裝搭機／大禮包／福利品／二手卡」清單</div>", unsafe_allow_html=True)
    if non_retail.empty:
        st.info("目前無非單卡新品資料。")
    else:
        sale_label = {
            "bundle_only": "📦 限組裝／搭機組合包",
            "refurbished": "🏷️ 福利品／展示機",
            "used": "♻️ 二手／過保良品",
        }
        nr_view = non_retail.copy()
        nr_view["sale_type_zh"] = nr_view["sale_type"].map(sale_label).fillna(nr_view["sale_type"])
        st.dataframe(
            nr_view[["quote_date", "store", "sale_type_zh", "chip", "raw_title", "price_twd", "source_url"]].rename(
                columns={
                    "quote_date": "日期",
                    "store": "通路",
                    "sale_type_zh": "商品類型",
                    "chip": "顯卡晶片",
                    "raw_title": "通路原始品名",
                    "price_twd": "標示售價",
                    "source_url": "原始賣場連結",
                }
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "標示售價": st.column_config.NumberColumn("標示售價", format="NT$ %d"),
                "原始賣場連結": st.column_config.LinkColumn("原始賣場連結", display_text="前往查看 ↗"),
            },
        )
