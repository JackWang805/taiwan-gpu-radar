"""顯卡雷達 —— 精密冷灰炭黑 × 硬體儀表美學（方案 C）。

設計語言（靈感源自 Leica / Nothing OS / Teenage Engineering）：
- 霧面石墨冷灰基底 (#14161A) ＋ 陽極氧化銀細框儀表面板 (#1C1F26 / #2D313B)
- 2×2 精品 Bento 儀表結構：上排「左圖右價＋刻度尺規＋3 格指標磚」、下排「左走勢圖＋右三通路即時報價與象牙白主按鈕」
- 全站標題精簡為「顯卡雷達」，完整保留 ML 降價預測、AI 買手評斷、GTA 6 預估、Walk-Forward 回測與防坑稽核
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
from gpu_tracker.ml_predictor import load_or_compute_ml_forecast, precompute_and_save_ml_forecast
from gpu_tracker.scrapers import parse_history_csv, scrape_all_stores, scrape_pc_stonks_history

st.set_page_config(
    page_title="顯卡雷達｜台灣顯卡超值排行與史低買點",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==================== 方案 C：精密冷灰炭黑 × 硬體儀表設計系統 CSS ====================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&family=Noto+Sans+TC:wght@400;500;600;700;800&display=swap');

:root {
    --bg-canvas: #14161A;
    --bg-panel: #1C1F26;
    --bg-tile: #16181E;
    --border-machined: #2D313B;
    --border-subtle: #252932;
    --text-ivory: #F4F4F5;
    --text-silver: #9CA3AF;
    --text-muted: #6B7280;
    --teal: #2DD4BF;
    --emerald: #34D399;
    --amber: #F59E0B;
    --rose: #F43F5E;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-ivory);
}

.stApp {
    background-color: var(--bg-canvas);
}

.block-container {
    padding-top: 3.5rem;
    padding-bottom: 2.8rem;
    padding-left: 2.2rem;
    padding-right: 2.2rem;
    max-width: 1320px;
}

header[data-testid="stHeader"] {
    background: rgba(20, 22, 26, 0.82) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid #252932;
}

section[data-testid="stSidebar"] {
    background: #171A20 !important;
    border-right: 1px solid #2D313B;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.35rem;
}

/* 精密按鈕系統：Primary 為方案 C 標誌性象牙白，Secondary 為霧面冷灰 */
div.stButton > button,
div.stLinkButton > a,
div[data-testid="stPopover"] > div > button {
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 0.46rem 0.78rem !important;
    border: 1px solid #2D313B !important;
    background: #1C1F26 !important;
    color: #E5E7EB !important;
    transition: all 0.15s ease !important;
}
div.stButton > button:hover,
div.stLinkButton > a:hover,
div[data-testid="stPopover"] > div > button:hover {
    border-color: #4B5563 !important;
    background: #232730 !important;
    color: #FFFFFF !important;
}
div.stButton > button[kind="primary"],
div.stLinkButton > a[kind="primary"] {
    background: #F4F4F5 !important;
    color: #14161A !important;
    border: 1px solid #F4F4F5 !important;
    font-weight: 700 !important;
    padding-top: 0.56rem !important;
    padding-bottom: 0.56rem !important;
}
div.stButton > button[kind="primary"]:hover,
div.stLinkButton > a[kind="primary"]:hover {
    background: #FFFFFF !important;
    color: #09090B !important;
    border-color: #FFFFFF !important;
}

/* 下拉與輸入框：機械鋁框冷灰風格 */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #1C1F26 !important;
    border-color: #2D313B !important;
    border-radius: 10px !important;
    color: #F4F4F5 !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: #4B5563 !important;
}
div[data-testid="stWidgetLabel"] label,
div[data-testid="stWidgetLabel"] p {
    font-size: 0.74rem !important;
    font-weight: 500 !important;
    color: #9CA3AF !important;
}

/* 客製化水平 Segmented Pill（精密儀表切換鍵） */
.stMain div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: inline-flex;
    flex-wrap: nowrap;
    background: #16181E;
    border: 1px solid #2D313B;
    border-radius: 10px;
    padding: 3px;
    gap: 2px;
}
.stMain div[data-testid="stRadio"] label {
    margin: 0 !important;
    padding: 0.26rem 0.62rem !important;
    border-radius: 7px !important;
    cursor: pointer;
    transition: all 0.14s ease;
    border: 1px solid transparent;
    white-space: nowrap !important;
}
.stMain div[data-testid="stRadio"] label > div:first-child {
    display: none !important;
}
.stMain div[data-testid="stRadio"] label p {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: #9CA3AF !important;
}
.stMain div[data-testid="stRadio"] label:has(input:checked) {
    background: #272B35 !important;
    border-color: #3A3F4D !important;
}
.stMain div[data-testid="stRadio"] label:has(input:checked) p {
    color: #F4F4F5 !important;
    font-weight: 600 !important;
}

/* 方案 C 頂部品牌列 */
.gr-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem 1.2rem;
    padding-bottom: 0.85rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid #252932;
}
.gr-brand-left {
    display: flex;
    align-items: center;
    gap: 0.68rem;
    flex-wrap: wrap;
}
.gr-emblem {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: #1C1F26;
    border: 1px solid #3A3F4D;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    position: relative;
}
.gr-emblem-ring {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 1.5px solid #2DD4BF;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.gr-emblem-dot {
    width: 4px;
    height: 4px;
    border-radius: 50%;
    background: #F4F4F5;
}
.gr-title {
    font-size: 1.3rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #F4F4F5;
}
.gr-sub {
    font-size: 0.78rem;
    color: #6B7280;
    margin-left: 0.15rem;
}
.gr-status-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}
.gr-meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 0.22rem 0.66rem;
    border-radius: 8px;
    background: #1C1F26;
    border: 1px solid #2D313B;
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 0.73rem;
    color: #9CA3AF;
}
.gr-live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #2DD4BF;
    box-shadow: 0 0 8px rgba(45, 212, 191, 0.7);
}

/* 篩選啟用條 */
.filter-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.38rem;
    margin-bottom: 0.75rem;
    font-size: 0.75rem;
    color: #9CA3AF;
}
.filter-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.15rem 0.56rem;
    border-radius: 6px;
    background: rgba(45, 212, 191, 0.1);
    border: 1px solid rgba(45, 212, 191, 0.28);
    color: #99F6E4;
    font-weight: 600;
}

/* 主分頁列（方案 C 松石綠底線） */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.8rem;
    background: transparent;
    border-bottom: 1px solid #252932;
    padding: 0;
    margin-bottom: 1.05rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.5rem 0.15rem;
    font-weight: 600;
    font-size: 0.9rem;
    color: #6B7280;
    background: transparent;
    border-bottom: 2px solid transparent;
    border-radius: 0;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #D1D5DB;
}
.stTabs [aria-selected="true"] {
    color: #F4F4F5 !important;
    border-bottom: 2px solid #2DD4BF !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* 方案 C 2x2 Bento 面板：左上商品展示卡 */
.c-photo-panel {
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-radius: 14px;
    padding: 1.15rem;
    height: 100%;
    min-height: 398px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.85rem;
}
.c-photo-stage {
    background: #FFFFFF;
    border-radius: 10px;
    padding: 0.95rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1;
    min-height: 252px;
    border: 1px solid #2D313B;
}
.c-photo-stage img {
    max-width: 100%;
    max-height: 224px;
    object-fit: contain;
    display: block;
}
.c-photo-empty {
    background: #16181E;
    border: 1px dashed #2D313B;
    border-radius: 10px;
    flex: 1;
    min-height: 252px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #6B7280;
    font-size: 0.82rem;
    gap: 0.3rem;
}
.c-spec-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.34rem;
}
.c-spec-tag {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.54rem;
    border-radius: 6px;
    background: #16181E;
    border: 1px solid #2A2E38;
    color: #D1D5DB;
    font-size: 0.72rem;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
}
.c-spec-tag-hi {
    color: #99F6E4;
    border-color: rgba(45, 212, 191, 0.28);
    background: rgba(45, 212, 191, 0.08);
    font-weight: 600;
}

/* 方案 C 2x2 Bento 面板：右上焦點價格儀表卡 */
.c-hero-panel {
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    min-height: 398px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.85rem;
}
.c-hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.6rem;
}
.c-hero-name {
    font-size: 1.26rem;
    font-weight: 700;
    color: #F4F4F5;
    letter-spacing: -0.02em;
    line-height: 1.3;
}
.c-hero-meta {
    font-size: 0.76rem;
    color: #9CA3AF;
    margin-top: 0.2rem;
}
.c-price-row {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.55rem 0.85rem;
}
.c-price-big {
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 2.05rem;
    font-weight: 700;
    color: #F4F4F5;
    letter-spacing: -0.03em;
    line-height: 1.05;
}
.c-price-delta {
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 0.84rem;
    font-weight: 600;
}

/* 方案 C 標誌性：精密刻度尺規 120D 價格軌道 */
.c-ruler-wrap {
    padding: 0.15rem 0 0.2rem 0;
}
.c-ruler-track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background-color: #252932;
    background-image: repeating-linear-gradient(
        90deg,
        transparent,
        transparent 22px,
        rgba(255, 255, 255, 0.11) 22px,
        rgba(255, 255, 255, 0.11) 23px
    );
    border: 1px solid #323744;
}
.c-ruler-fill {
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(45, 212, 191, 0.35), rgba(45, 212, 191, 0.08));
}
.c-ruler-dot {
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: #2DD4BF;
    border: 3px solid #1C1F26;
    box-shadow: 0 0 0 1.5px rgba(45, 212, 191, 0.6), 0 0 12px rgba(45, 212, 191, 0.55);
}
.c-ruler-labels {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 0.38rem;
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 0.72rem;
    color: #9CA3AF;
    gap: 0.4rem;
    flex-wrap: wrap;
}
.c-ruler-mid {
    color: #E5E7EB;
    font-family: 'Inter', 'Noto Sans TC', sans-serif;
    font-weight: 600;
}

/* 方案 C 3 格精密子指標磚（120D 低點 / 超值分數 / ML 降價率） */
.c-tiles-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem;
}
.c-tile {
    background: #16181E;
    border: 1px solid #2A2E38;
    border-radius: 10px;
    padding: 0.72rem 0.85rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.22rem;
}
.c-tile-lbl {
    font-size: 0.72rem;
    color: #9CA3AF;
    font-weight: 500;
}
.c-tile-val {
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 1.08rem;
    font-weight: 700;
    color: #F4F4F5;
    line-height: 1.2;
}
.c-tile-sub {
    font-size: 0.7rem;
    color: #6B7280;
}
.c-bar-track {
    width: 100%;
    height: 4px;
    border-radius: 999px;
    background: #252932;
    overflow: hidden;
    margin-top: 0.16rem;
}
.c-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: #2DD4BF;
}
.c-advice-line {
    background: #16181E;
    border: 1px solid #2A2E38;
    border-left: 2.5px solid var(--sig-fg, #2DD4BF);
    border-radius: 9px;
    padding: 0.62rem 0.88rem;
    font-size: 0.81rem;
    line-height: 1.55;
    color: #D1D5DB;
}
.c-advice-line strong {
    color: #F4F4F5;
}

/* 方案 C 右下角：通路即時報價面板 */
.c-quotes-card {
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.6rem;
}
.c-panel-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
}
.c-panel-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #F4F4F5;
}
.c-panel-sub {
    font-size: 0.72rem;
    color: #6B7280;
}
.c-quote-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.68rem 0;
    border-bottom: 1px solid #252932;
    gap: 0.6rem;
}
.c-quote-row:last-child {
    border-bottom: none;
    padding-bottom: 0.25rem;
}
.c-quote-store {
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
}
.c-store-name {
    font-size: 0.88rem;
    font-weight: 600;
    color: #F4F4F5;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.c-store-sub {
    font-size: 0.71rem;
    color: #6B7280;
}
.c-quote-right {
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.1rem;
}
.c-quote-price {
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 0.98rem;
    font-weight: 700;
    color: #F4F4F5;
}
.c-quote-link {
    font-size: 0.71rem;
    color: #2DD4BF;
    text-decoration: none;
}
.c-quote-link:hover {
    text-decoration: underline;
}

/* 精選橫排卡 */
.c-pick-card {
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-radius: 12px;
    padding: 0.76rem 0.92rem;
    margin-bottom: 0.34rem;
    display: flex;
    flex-direction: column;
    gap: 0.34rem;
}
.c-pick-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.c-pick-tag {
    font-size: 0.7rem;
    font-weight: 600;
    color: #9CA3AF;
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.c-pick-sc {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    color: #2DD4BF;
    background: rgba(45, 212, 191, 0.1);
    border: 1px solid rgba(45, 212, 191, 0.24);
    padding: 1px 6px;
    border-radius: 6px;
}
.c-pick-name {
    font-size: 0.85rem;
    font-weight: 700;
    color: #F4F4F5;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.c-pick-bot {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.4rem;
}
.c-pick-price {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.04rem;
    font-weight: 700;
    color: #F4F4F5;
}
.c-pick-meta {
    font-size: 0.71rem;
    color: #6B7280;
}

/* 異動快報單行 */
.alert-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.38rem 0.55rem;
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-left: 2.5px solid #2DD4BF;
    border-radius: 10px;
    padding: 0.44rem 0.82rem;
    margin-bottom: 0.8rem;
    font-size: 0.76rem;
    color: #D1D5DB;
}
.alert-label {
    font-weight: 700;
    color: #2DD4BF;
}
.alert-chip {
    display: inline-flex;
    align-items: center;
    background: #16181E;
    border: 1px solid #2A2E38;
    border-radius: 6px;
    padding: 0.12rem 0.54rem;
    font-size: 0.73rem;
    color: #E5E7EB;
    font-variant-numeric: tabular-nums;
}

/* AI 評斷結果深色卡片 */
.ai-c-card {
    margin: 0.65rem 0 0.8rem 0;
    padding: 1rem 1.2rem;
    border-radius: 13px;
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-left: 3px solid #2DD4BF;
}
.ai-c-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.ai-c-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #2DD4BF;
}
.ai-c-score {
    font-family: 'JetBrains Mono', monospace;
    display: inline-flex;
    align-items: center;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    color: #14161A;
}
.ai-c-oneliner {
    font-size: 0.91rem;
    font-weight: 700;
    color: #F4F4F5;
    margin-bottom: 0.45rem;
}
.ai-c-list {
    margin: 0.15rem 0 0.5rem 0;
    padding-left: 1.1rem;
    font-size: 0.81rem;
    color: #D1D5DB;
    line-height: 1.6;
}
.ai-c-alt {
    padding: 0.45rem 0.75rem;
    border-radius: 8px;
    background: #16181E;
    border: 1px solid #2A2E38;
    font-size: 0.8rem;
    color: #E5E7EB;
}
.ai-c-foot {
    margin-top: 0.38rem;
    font-size: 0.7rem;
    color: #6B7280;
}

/* 區塊標題與統計卡 */
.section-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6B7280;
    margin: 1.05rem 0 0.48rem 0;
}
.section-head {
    font-size: 0.95rem;
    font-weight: 700;
    color: #F4F4F5;
    margin: 1.05rem 0 0.55rem 0;
}
.page-caption {
    font-size: 0.82rem;
    color: #9CA3AF;
    margin-bottom: 0.85rem;
    line-height: 1.5;
}
.c-stat-card {
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-radius: 13px;
    padding: 0.9rem 1.05rem;
    min-height: 104px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.cs-label {
    font-size: 0.74rem;
    color: #9CA3AF;
}
.cs-val {
    font-family: 'JetBrains Mono', 'Inter', monospace;
    font-size: 1.3rem;
    font-weight: 700;
    color: #F4F4F5;
    line-height: 1.25;
}
.cs-sub {
    font-size: 0.72rem;
    color: #6B7280;
    margin-top: 0.2rem;
}

/* 圖表、表格與 Expander 統一機械冷灰外框 */
div[data-testid="stDataFrame"],
details[data-testid="stExpander"],
div[data-testid="stPlotlyChart"] {
    background: #1C1F26;
    border: 1px solid #2D313B;
    border-radius: 14px;
    overflow: hidden;
}
div[data-testid="stPlotlyChart"] {
    padding: 0.45rem 0.35rem 0.25rem 0.35rem;
}

/* 頁尾 */
.gr-footer {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid #252932;
    color: #6B7280;
    font-size: 0.75rem;
    line-height: 1.65;
}
.health-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem 0.9rem;
    margin-bottom: 0.45rem;
}
.health-item {
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
    font-size: 0.74rem;
    color: #9CA3AF;
    font-variant-numeric: tabular-nums;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 3.4rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }
    .c-tiles-3 {
        grid-template-columns: 1fr !important;
    }
    .c-photo-panel, .c-hero-panel {
        min-height: auto !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.1rem;
        overflow-x: auto;
        flex-wrap: nowrap;
        scrollbar-width: none;
    }
    .stTabs [data-baseweb="tab"] {
        white-space: nowrap;
        font-size: 0.85rem;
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


SIGNAL_THEME = {
    SIGNAL_BUY: {"fg": "#2DD4BF", "bg": "rgba(45, 212, 191, 0.14)", "border": "rgba(45, 212, 191, 0.35)"},
    SIGNAL_HOLD: {"fg": "#F59E0B", "bg": "rgba(245, 158, 11, 0.14)", "border": "rgba(245, 158, 11, 0.35)"},
    SIGNAL_WAIT: {"fg": "#F43F5E", "bg": "rgba(244, 63, 94, 0.14)", "border": "rgba(244, 63, 94, 0.35)"},
    SIGNAL_INSUFFICIENT: {"fg": "#9CA3AF", "bg": "rgba(156, 163, 175, 0.12)", "border": "rgba(156, 163, 175, 0.28)"},
}

CHIP_USAGE_GUIDE = {
    "RTX 5060": "RTX 5060 · 1080p",
    "RTX 5060 Ti": "RTX 5060 Ti · 1080p / 2K",
    "RTX 5060 Ti SUPER": "RTX 5060 Ti SUPER · 2K",
    "RTX 5070": "RTX 5070 · 2K 主力",
    "RTX 5070 Ti": "RTX 5070 Ti · 2K / 4K",
    "RTX 5070 Ti SUPER": "RTX 5070 Ti SUPER · 4K",
    "RTX 5080": "RTX 5080 · 4K 光追",
    "RTX 5080 Ti": "RTX 5080 Ti · 次旗艦",
    "RTX 5080 Ti SUPER": "RTX 5080 Ti SUPER · 4K / AI",
    "RTX 5090": "RTX 5090 · 旗艦 / AI",
    "RX 9060 XT": "RX 9060 XT · 1080p / 2K",
    "RX 9070": "RX 9070 · 16G 2K",
    "RX 9070 GRE": "RX 9070 GRE · 2K",
    "RX 9070 XT": "RX 9070 XT · 2K / 4K",
}

STOCK_ZH_MAP = {
    "in_stock": "現貨供應",
    "out_of_stock": "暫時缺貨",
    "bundle_only": "僅限組裝",
}


def _render_stat_card(label: str, value: str, sub: str = "") -> str:
    return (
        "<div class='c-stat-card'>"
        f"<div class='cs-label'>{html.escape(label)}</div>"
        f"<div class='cs-val'>{html.escape(value)}</div>"
        f"<div class='cs-sub'>{html.escape(sub)}</div>"
        "</div>"
    )


def _render_signal_badge(signal: str) -> str:
    st_th = SIGNAL_THEME.get(signal, SIGNAL_THEME[SIGNAL_INSUFFICIENT])
    return (
        f"<span style='display:inline-flex;align-items:center;gap:6px;padding:4px 12px;"
        f"border-radius:999px;background:{st_th['bg']};color:{st_th['fg']};font-weight:700;"
        f"border:1px solid {st_th['border']};font-size:0.78rem;white-space:nowrap;'>"
        f"<span style='width:6px;height:6px;border-radius:50%;background:{st_th['fg']};display:inline-block;'></span>"
        f"{html.escape(signal)}</span>"
    )


def _render_calibrated_ruler(row: pd.Series) -> str:
    """方案 C 標誌性精密刻度尺規 120D 價格軌道。"""
    low_p = int(row.get("hist_low_price", row["today_min_price"]))
    high_p = int(row.get("hist_high_price", row["today_min_price"]))
    all_low_p = int(row.get("all_time_low_price") or low_p)
    pct = float(row.get("price_percentile_120d", 0.0))
    pct_clamped = max(2.0, min(98.0, pct))
    if high_p <= low_p:
        pos_label = "近 120D 持平（正處低點）"
    elif pct <= 20:
        pos_label = f"低檔區 · {pct:.0f}% 位階"
    elif pct <= 60:
        pos_label = f"中段區 · {pct:.0f}% 位階"
    else:
        pos_label = f"高檔區 · {pct:.0f}% 位階"
    all_low_hint = f" (全年低 {all_low_p:,})" if all_low_p < low_p else ""
    return (
        "<div class='c-ruler-wrap'>"
        "<div class='c-ruler-track'>"
        f"<div class='c-ruler-fill' style='width:{pct_clamped:.1f}%;'></div>"
        f"<div class='c-ruler-dot' style='left:{pct_clamped:.1f}%;'></div>"
        "</div>"
        "<div class='c-ruler-labels'>"
        f"<span>120D Low NT$ {low_p:,}{html.escape(all_low_hint)}</span>"
        f"<span class='c-ruler-mid'>{html.escape(pos_label)}</span>"
        f"<span>120D High NT$ {high_p:,}</span>"
        "</div>"
        "</div>"
    )


def _build_spec_tags_html(row: pd.Series) -> str:
    tags: list[str] = []
    if pd.notna(row.get("fps_1440p")):
        tags.append(f"<span class='c-spec-tag c-spec-tag-hi'>2K ~{int(row['fps_1440p'])} / 4K ~{int(row['fps_4k'])} FPS</span>")
    if pd.notna(row.get("gta6_fg_1440p")):
        tags.append(f"<span class='c-spec-tag'>GTA 6 2K ~{int(row['gta6_fg_1440p'])} FPS</span>")
    if pd.notna(row.get("length_cm")) and float(row["length_cm"]) > 0:
        tags.append(f"<span class='c-spec-tag'>{float(row['length_cm']):.1f} cm</span>")
    if row.get("cooling_type"):
        tags.append(f"<span class='c-spec-tag'>{html.escape(str(row['cooling_type']))}</span>")
    if pd.notna(row.get("warranty_years")) and int(row["warranty_years"]) > 0:
        tags.append(f"<span class='c-spec-tag'>{int(row['warranty_years'])} 年保</span>")
    if pd.notna(row.get("recommended_psu_w")):
        tags.append(f"<span class='c-spec-tag'>{int(row['recommended_psu_w'])}W+</span>")
    if row.get("power_connector"):
        tags.append(f"<span class='c-spec-tag'>{html.escape(str(row['power_connector']))}</span>")
    if row.get("vendor") == "NVIDIA":
        tags.append("<span class='c-spec-tag'>DLSS 4/5</span>")
    elif row.get("vendor") == "AMD":
        tags.append("<span class='c-spec-tag'>FSR 4</span>")
    if bool(row.get("is_white", False)):
        tags.append("<span class='c-spec-tag'>白色版</span>")
    return f"<div class='c-spec-grid'>{''.join(tags)}</div>" if tags else ""


def _render_ai_verdict_card(result: dict) -> str:
    sc = float(result.get("score", 7.0))
    badge_bg = "#2DD4BF" if sc >= 8.0 else ("#F59E0B" if sc >= 6.4 else "#F43F5E")
    verdict = html.escape(str(result.get("verdict") or ""))
    one_liner = html.escape(str(result.get("one_liner") or ""))
    pros_html = "".join(f"<li>優點：{html.escape(str(p))}</li>" for p in (result.get("pros") or []))
    cons_html = "".join(f"<li>留意：{html.escape(str(c))}</li>" for c in (result.get("cons") or []))
    alt_tip = html.escape(str(result.get("alternative_tip") or ""))
    src = str(result.get("source") or "")
    has_ml = bool(result.get("has_ml"))
    if src.startswith("gemini:"):
        ml_tag = "＋ML 降價預測" if has_ml else ""
        src_lbl = f"由 {src.replace('gemini:', 'Google ')}{ml_tag} 評斷（6 小時快取）"
    else:
        src_lbl = "由內建 ML 降價預測＋量化規則引擎評斷" if has_ml else "由內建量化規則引擎評斷"
    note = str(result.get("note") or "").strip()
    foot_txt = f"{src_lbl}" + (f" · {note}" if note else "")
    return (
        "<div class='ai-c-card'>"
        "<div class='ai-c-head'>"
        "<span class='ai-c-title'>AI 深度評斷結論</span>"
        f"<span class='ai-c-score' style='background:{badge_bg};'>{sc:.1f} / 10 · {verdict}</span>"
        "</div>"
        f"<div class='ai-c-oneliner'>{one_liner}</div>"
        f"<ul class='ai-c-list'>{pros_html}{cons_html}</ul>"
        f"<div class='ai-c-alt'>替代建議：{alt_tip}</div>"
        f"<div class='ai-c-foot'>{html.escape(foot_txt)}</div>"
        "</div>"
    )


def _style_plotly(fig: go.Figure, height: int = 365) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin={"l": 16, "r": 16, "t": 54, "b": 34},
        font={"family": "Inter, Noto Sans TC, sans-serif", "color": "#9CA3AF", "size": 12},
        title={"font": {"size": 14, "color": "#F4F4F5"}},
        xaxis={
            "showgrid": False,
            "linecolor": "#2D313B",
            "tickfont": {"color": "#6B7280"},
            "automargin": True,
        },
        yaxis={
            "gridcolor": "#252932",
            "zerolinecolor": "#2D313B",
            "tickfont": {"color": "#9CA3AF"},
        },
        hoverlabel={
            "bgcolor": "#16181E",
            "bordercolor": "#3A3F4D",
            "font": {"color": "#F4F4F5", "size": 12.5, "family": "Inter, Noto Sans TC, sans-serif"},
        },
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


# ==================== 側邊欄（預設收合，收斂進階篩選與管理員工具） ====================
with st.sidebar:
    st.markdown("#### 篩選與偏好")

    vendor_choice = st.radio(
        "晶片陣營",
        options=["全部（NVIDIA + AMD）", "NVIDIA GeForce", "AMD Radeon"],
        index=0,
    )

    purpose_mode = st.radio(
        "評估視角",
        options=["遊戲超值（0~100 分）", "本地 AI（每 GB 顯存）"],
        index=0,
        help="遊戲模式依「效能 ÷ 價格」換算 0～100 超值分數；本地 AI 模式依每 GB 顯存成本換算。",
    )
    is_ai_mode = purpose_mode.startswith("本地 AI")

    budget_choice = st.selectbox(
        "預算上限",
        options=[
            "不限預算",
            "NT$ 20,000 以內（1080p）",
            "NT$ 36,000 以內（2K）",
            "NT$ 65,000 以內（4K）",
        ],
        index=0,
    )
    budget_limit = {
        "不限預算": None,
        "NT$ 20,000 以內（1080p）": 20000,
        "NT$ 36,000 以內（2K）": 36000,
        "NT$ 65,000 以內（4K）": 65000,
    }[budget_choice]

    keyword_query = st.text_input(
        "關鍵字快搜",
        value="",
        placeholder="例：白色、三風扇、16G、SFF",
    ).strip()

    with st.expander("裝機相容與電商回饋"):
        max_len_choice = st.selectbox(
            "機殼最大卡長",
            options=["不限卡長", "≤ 26 cm（ITX 短卡）", "≤ 30 cm（緊湊機殼）", "≤ 33 cm（標準中塔）"],
            index=0,
        )
        max_len_cm = {
            "不限卡長": None,
            "≤ 26 cm（ITX 短卡）": 26.0,
            "≤ 30 cm（緊湊機殼）": 30.0,
            "≤ 33 cm（標準中塔）": 33.0,
        }[max_len_choice]

        cooling_filter = st.selectbox("散熱型態", options=["不限", "三風扇", "雙風扇", "單風扇", "水冷"], index=0)
        only_white = st.checkbox("只看白色系顯卡", value=False)
        ecommerce_cashback_pct = st.slider(
            "PChome 刷卡回饋折算 (%)",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=1.0,
            help="將 PChome 24h 折算成實付到手價，與原價屋／欣亞現金價直接比價。",
        )

    is_admin_unlocked = IS_LOCAL_ADMIN
    with st.expander("管理員資料同步"):
        if not is_admin_unlocked and ADMIN_PASSWORD:
            entered_pw = st.text_input("管理員密碼", type="password", key="admin_pw_input")
            if entered_pw and entered_pw == ADMIN_PASSWORD:
                is_admin_unlocked = True
                st.success("已解鎖管理員模式")
            elif entered_pw:
                st.error("密碼錯誤")
        elif not is_admin_unlocked:
            st.caption("公開網站為唯讀模式（由 GitHub Actions 每日定時抓價）。")

        if is_admin_unlocked:
            if st.button("立即抓取三大通路最新實價", type="primary", width="stretch"):
                with st.spinner("正在更新原價屋、欣亞、PChome 24h..."):
                    with _get_refresh_lock():
                        total, reports, _ = _perform_live_sync(check_history_gap=True)
                    for rep in reports:
                        (st.success if rep.success else st.warning)(
                            f"{rep.store}：{len(rep.records)} 筆" if rep.success else f"{rep.store}：{rep.error}"
                        )
                    st.toast(f"已更新 {total} 筆今日實價")
            uploaded_csv = st.file_uploader("匯入外部歷史 CSV", type=["csv"])
            if uploaded_csv is not None:
                try:
                    cnt = upsert_quotes(parse_history_csv(uploaded_csv))
                    st.cache_data.clear()
                    st.success(f"成功匯入 {cnt} 筆")
                except Exception as exc:
                    st.error(f"匯入失敗：{exc}")

    wl_count = len(st.session_state.get("watchlist_skus", []))
    if wl_count > 0:
        st.divider()
        st.caption(f"比較清單：已收藏 **{wl_count} 張**顯卡")
        if st.button("清空比較清單", width="stretch"):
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

# 套用側邊欄篩選
active_filter_tags: list[str] = []
if vendor_choice == "NVIDIA GeForce":
    eval_df = eval_df[eval_df["vendor"] == "NVIDIA"].copy() if not eval_df.empty else eval_df
    bundle_only_df = bundle_only_df[bundle_only_df["vendor"] == "NVIDIA"].copy() if not bundle_only_df.empty else bundle_only_df
    active_filter_tags.append("NVIDIA")
elif vendor_choice == "AMD Radeon":
    eval_df = eval_df[eval_df["vendor"] == "AMD"].copy() if not eval_df.empty else eval_df
    bundle_only_df = bundle_only_df[bundle_only_df["vendor"] == "AMD"].copy() if not bundle_only_df.empty else bundle_only_df
    active_filter_tags.append("AMD")

if is_ai_mode:
    active_filter_tags.append("本地 AI 視角")

if budget_limit is not None:
    if not eval_df.empty:
        eval_df = eval_df[eval_df["today_min_price"] <= budget_limit].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["today_min_price"] <= budget_limit].copy()
    active_filter_tags.append(f"預算 ≤ NT$ {budget_limit:,}")

if max_len_cm is not None:
    if not eval_df.empty:
        eval_df = eval_df[eval_df["length_cm"].isna() | (eval_df["length_cm"] <= max_len_cm)].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["length_cm"].isna() | (bundle_only_df["length_cm"] <= max_len_cm)].copy()
    active_filter_tags.append(f"卡長 ≤ {int(max_len_cm)} cm")

if cooling_filter != "不限":
    if not eval_df.empty:
        eval_df = eval_df[eval_df["cooling_type"] == cooling_filter].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["cooling_type"] == cooling_filter].copy()
    active_filter_tags.append(cooling_filter)

if only_white:
    if not eval_df.empty:
        eval_df = eval_df[eval_df["is_white"]].copy()
    if not bundle_only_df.empty:
        bundle_only_df = bundle_only_df[bundle_only_df["is_white"]].copy()
    active_filter_tags.append("白色版")

if ecommerce_cashback_pct > 0:
    active_filter_tags.append(f"PChome 回饋 {ecommerce_cashback_pct:.0f}%")

if keyword_query:
    tokens = [tok.lower() for tok in keyword_query.split() if tok.strip()]
    if tokens:
        if not eval_df.empty:
            eval_df = eval_df.loc[eval_df["search_text"].apply(lambda txt: all(t in str(txt) for t in tokens))].copy()
        if not bundle_only_df.empty:
            bundle_only_df = bundle_only_df.loc[bundle_only_df["search_text"].apply(lambda txt: all(t in str(txt) for t in tokens))].copy()
        active_filter_tags.append(f"關鍵字：{keyword_query}")

# ==================== 方案 C 頂部品牌列（顯卡雷達） ====================
st.markdown(
    f"""
    <div class="gr-header">
        <div class="gr-brand-left">
            <span class="gr-emblem"><span class="gr-emblem-ring"><span class="gr-emblem-dot"></span></span></span>
            <div>
                <span class="gr-title">顯卡雷達</span>
                <span class="gr-sub">原價屋 · 欣亞 · PChome 單卡即時比價與買點分析</span>
            </div>
        </div>
        <div class="gr-status-group">
            <span class="gr-meta-pill"><span class="gr-live-dot"></span>現役 {len(eval_df)} 款</span>
            <span class="gr-meta-pill">{tracked_total_days}D · {latest_db_date}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if active_filter_tags:
    chips_f = "".join(f"<span class='filter-chip'>{html.escape(t)}</span>" for t in active_filter_tags)
    st.markdown(
        f"<div class='filter-bar'><span>已啟用篩選（左上角側邊欄可調整）</span>{chips_f}</div>",
        unsafe_allow_html=True,
    )

if eval_df.empty and bundle_only_df.empty:
    st.info("目前篩選條件下找不到符合的顯示卡，請展開左上角側邊欄放寬預算、卡長或關鍵字篩選。")
    st.stop()

# ==================== 極簡 3 主分頁 ====================
tab_buy, tab_rank, tab_trust = st.tabs(["買點查詢", "效能排行", "透明度"])

score_col = "ai_value_score" if is_ai_mode else "value_score"
score_title = "AI 超值分" if is_ai_mode else "超值分數"

# ==================== TAB 1：買點查詢（方案 C 2×2 精密儀表版面） ====================
with tab_buy:
    # 單行選卡列（晶片 | 品牌 | 顯存 | 型號）
    eval_chips_set = set(eval_df["chip"].unique()) if not eval_df.empty else set()
    bundle_chips_set = set(bundle_only_df["chip"].unique()) if not bundle_only_df.empty else set()
    available_chips = [c for c in TARGET_CHIPS if c in eval_chips_set or c in bundle_chips_set]

    qp_chip = st.session_state.pop("jump_chip", None) or st.query_params.get("chip")
    qp_sku = st.session_state.pop("jump_sku", None) or st.query_params.get("sku")
    default_chip_idx = available_chips.index(qp_chip) if qp_chip in available_chips else 0

    sel_c1, sel_c2, sel_c3, sel_c4 = st.columns([1.15, 0.65, 0.56, 2.2])
    with sel_c1:
        selected_chip = st.selectbox(
            "晶片",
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

    with sel_c2:
        brand_sub_filter = st.selectbox("品牌", options=["全部"] + combined_brands, index=0, key=f"b_{selected_chip}")
    with sel_c3:
        if len(combined_vrams) > 1:
            vram_sub_filter = st.selectbox("顯存", options=["全部"] + [f"{v}G" for v in combined_vrams], index=0, key=f"v_{selected_chip}")
        else:
            vram_sub_filter = "全部"
            v_lbl = f"{combined_vrams[0]}G" if combined_vrams else "標準"
            st.selectbox("顯存", options=[v_lbl], index=0, disabled=True, key=f"vd_{selected_chip}")

    chip_sub_df = chip_sub_raw.copy()
    chip_bundle_df = chip_bundle_raw.copy()
    if brand_sub_filter != "全部":
        if not chip_sub_df.empty:
            chip_sub_df = chip_sub_df[chip_sub_df["brand_zh"] == brand_sub_filter]
        if not chip_bundle_df.empty:
            chip_bundle_df = chip_bundle_df[chip_bundle_df["brand_zh"] == brand_sub_filter]
    if vram_sub_filter != "全部":
        tv = int(vram_sub_filter.replace("G", ""))
        if not chip_sub_df.empty:
            chip_sub_df = chip_sub_df[chip_sub_df["vram_gb"] == tv]
        if not chip_bundle_df.empty:
            chip_bundle_df = chip_bundle_df[chip_bundle_df["vram_gb"] == tv]
    if chip_sub_df.empty and chip_bundle_df.empty:
        chip_sub_df, chip_bundle_df = chip_sub_raw.copy(), chip_bundle_raw.copy()

    sku_label_map: dict[str, str] = {}
    for _, row in chip_sub_df.iterrows():
        sku_label_map[row["sku_key"]] = (
            f"{row['signal_emoji']} {row['display_name']} · NT$ {int(row['today_min_price']):,}（{row['best_store']}）"
        )
    for _, row in chip_bundle_df.iterrows():
        sku_label_map[row["sku_key"]] = f"[限搭機] {row['display_name']} · NT$ {int(row['today_min_price']):,}（{row['best_store']}）"
    sku_options = list(sku_label_map.keys())
    default_sku_idx = sku_options.index(qp_sku) if qp_sku in sku_options else 0

    with sel_c4:
        selected_sku = st.selectbox(
            f"型號（共 {len(sku_options)} 款）",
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
    sku_ml_pred: dict | None = None

    # ========== Bento Row 1：左上商品展示卡 ｜ 右上價格儀表主卡 ==========
    bento_top_l, bento_top_r = st.columns([1.02, 1.48], gap="medium")

    if not is_bundle_selected:
        sku_row = eval_df[eval_df["sku_key"] == selected_sku].iloc[0]
        selected_vram_for_floor = int(sku_row["vram_gb"]) if pd.notna(sku_row["vram_gb"]) and len(combined_vrams) > 1 else None
        sig = sku_row["signal"]
        sig_theme = SIGNAL_THEME.get(sig, SIGNAL_THEME[SIGNAL_INSUFFICIENT])
        stock_txt = "現貨供應" if sku_row["has_retail_in_stock"] else "暫時缺貨"
        img_url = str(sku_row.get("image_url") or "").strip()
        sku_ml_pred = ml_preds_map.get(str(sku_row["sku_key"]))

        diff_val = int(sku_row["price_diff_twd"])
        if diff_val < 0:
            delta_color = "#2DD4BF"
            delta_txt = f"{sku_row['pdr_pct']:+.1f}% vs 60D 均價（省 NT$ {abs(diff_val):,}）"
        elif diff_val > 0:
            delta_color = "#F43F5E" if float(sku_row["pdr_pct"]) >= 5.0 else "#9CA3AF"
            delta_txt = f"{sku_row['pdr_pct']:+.1f}% vs 60D 均價（高 NT$ {diff_val:,}）"
        else:
            delta_color = "#9CA3AF"
            delta_txt = "0.0% vs 60D 均價"

        v_score_num = float(sku_row[score_col]) if pd.notna(sku_row.get(score_col)) else 0.0
        v_score_str = f"{v_score_num:.0f}/100" if pd.notna(sku_row.get(score_col)) else "N/A"
        v_sub = f"同級第 {int(sku_row['peer_rank'])}/{int(sku_row['peer_count'])} 名"
        if is_ai_mode and pd.notna(sku_row.get("cost_per_vram_gb")):
            v_sub += f" · ${float(sku_row['cost_per_vram_gb']):,.0f}/GB"

        if sku_ml_pred:
            ml_prob = float(sku_ml_pred.get("drop_prob_pct") or 0.0)
            ml_level = str(sku_ml_pred.get("risk_level") or "低")
            ml_val = f"{ml_prob:.1f}% {ml_level}"
            ml_sub = "短期高降價風險" if ml_prob >= 45 else ("中度波動可觀察" if ml_prob >= 20 else "價格平穩難大降")
        else:
            ml_val = "樣本累積中"
            ml_sub = "需更多歷史報價"

        with bento_top_l:
            img_block = (
                f"<div class='c-photo-stage'><img src='{html.escape(img_url)}' alt='{html.escape(str(sku_row['display_name']))}' loading='lazy' referrerpolicy='no-referrer' /></div>"
                if img_url
                else f"<div class='c-photo-empty'><span style='font-size:1.1rem;font-weight:700;color:#9CA3AF;'>{html.escape(str(sku_row['chip']))}</span><span>{html.escape(str(sku_row['brand_zh']))} · 暫無官方縮圖</span></div>"
            )
            st.markdown(
                f"""
                <div class="c-photo-panel">
                    {img_block}
                    {_build_spec_tags_html(sku_row)}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with bento_top_r:
            st.markdown(
                f"""
                <div class="c-hero-panel">
                    <div>
                        <div class="c-hero-top">
                            <div>
                                <div class="c-hero-name">{html.escape(str(sku_row['display_name']))}</div>
                                <div class="c-hero-meta">{stock_txt} · 最低：{html.escape(str(sku_row['best_store']))} · 60D 均價 NT$ {sku_row['ma60_price']:,.0f} · 更新 {sku_row['as_of_date']}</div>
                            </div>
                            <div>{_render_signal_badge(sig)}</div>
                        </div>
                        <div class="c-price-row" style="margin-top:0.65rem;">
                            <span class="c-price-big">NT$ {int(sku_row['today_min_price']):,}</span>
                            <span class="c-price-delta" style="color:{delta_color};">{html.escape(delta_txt)}</span>
                        </div>
                    </div>
                    {_render_calibrated_ruler(sku_row)}
                    <div class="c-tiles-3">
                        <div class="c-tile">
                            <span class="c-tile-lbl">120D 低點</span>
                            <span class="c-tile-val">NT$ {int(sku_row['hist_low_price']):,}</span>
                            <span class="c-tile-sub">{html.escape(str(sku_row['hist_low_date']))}</span>
                        </div>
                        <div class="c-tile">
                            <span class="c-tile-lbl">{html.escape(score_title)}</span>
                            <span class="c-tile-val">{html.escape(v_score_str)}</span>
                            <div class="c-bar-track"><div class="c-bar-fill" style="width:{min(100.0, max(0.0, v_score_num)):.1f}%;"></div></div>
                            <span class="c-tile-sub">{html.escape(v_sub)}</span>
                        </div>
                        <div class="c-tile">
                            <span class="c-tile-lbl">ML 14D 降價率</span>
                            <span class="c-tile-val">{html.escape(ml_val)}</span>
                            <span class="c-tile-sub">{html.escape(ml_sub)}</span>
                        </div>
                    </div>
                    <div class="c-advice-line" style="--sig-fg:{sig_theme['fg']};">
                        <strong>買點建議：</strong>{html.escape(str(sku_row['advice']))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        b_row = chip_bundle_df[chip_bundle_df["sku_key"] == selected_sku].iloc[0]
        selected_vram_for_floor = int(b_row["vram_gb"]) if pd.notna(b_row["vram_gb"]) and len(combined_vrams) > 1 else None
        sku_row = b_row
        b_img_url = str(b_row.get("image_url") or "").strip()
        with bento_top_l:
            b_img_block = (
                f"<div class='c-photo-stage'><img src='{html.escape(b_img_url)}' alt='{html.escape(str(b_row['display_name']))}' loading='lazy' referrerpolicy='no-referrer' /></div>"
                if b_img_url
                else f"<div class='c-photo-empty'><span style='font-size:1.1rem;font-weight:700;color:#9CA3AF;'>{html.escape(str(b_row['chip']))}</span><span>{html.escape(str(b_row['bundle_mode_label']))}</span></div>"
            )
            st.markdown(
                f"""
                <div class="c-photo-panel">
                    {b_img_block}
                    {_build_spec_tags_html(b_row)}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with bento_top_r:
            st.markdown(
                f"""
                <div class="c-hero-panel">
                    <div>
                        <div class="c-hero-top">
                            <div>
                                <div class="c-hero-name">{html.escape(str(b_row['display_name']))}</div>
                                <div class="c-hero-meta">{html.escape(str(b_row['bundle_mode_label']))} · {html.escape(str(b_row['best_store']))} · 更新 {b_row['as_of_date']}</div>
                            </div>
                            <div>{_render_signal_badge(SIGNAL_HOLD)}</div>
                        </div>
                        <div class="c-price-row" style="margin-top:0.65rem;">
                            <span class="c-price-big">NT$ {int(b_row['today_min_price']):,}</span>
                            <span class="c-price-delta" style="color:#9CA3AF;">限搭機參考價</span>
                        </div>
                    </div>
                    <div class="c-advice-line" style="--sig-fg:#F59E0B;">
                        <strong>買點建議：</strong>此型號目前僅提供「{html.escape(str(b_row['bundle_mode_label']))}」，尚未開放單買。建議參考左下方同晶片「最低單卡入場線」或靜待解禁。
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ========== Bento Row 2：左下歷史價格走勢 ｜ 右下通路即時報價與行動按鈕 ==========
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    bento_bot_l, bento_bot_r = st.columns([1.52, 1.0], gap="medium")

    with bento_bot_l:
        ctrl_l, ctrl_r = st.columns([1.5, 1.0])
        with ctrl_l:
            chart_mode = st.radio(
                "圖表視角",
                options=["同級最低線", "60日走勢", "三通路比價"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with ctrl_r:
            tf_choice = st.radio(
                "時間範圍",
                options=["30D", "90D", "全部"],
                index=1,
                horizontal=True,
                label_visibility="collapsed",
            )

        if chart_mode == "同級最低線":
            floor_df = _slice_timeframe(build_chip_floor_series(quotes_df, selected_chip, vram_gb=selected_vram_for_floor), "quote_date", tf_choice)
            floor_label = f"{selected_chip} ({selected_vram_for_floor}GB)" if selected_vram_for_floor else selected_chip
            if not floor_df.empty:
                fig_fl = go.Figure()
                fig_fl.add_trace(
                    go.Scatter(
                        x=floor_df["quote_date"],
                        y=floor_df["median_price"],
                        mode="lines",
                        name="同級中位價",
                        line={"color": "#6B7280", "dash": "dot", "width": 1.5},
                        hovertemplate="同級中位價: NT$ %{y:,.0f}<extra></extra>",
                    )
                )
                fig_fl.add_trace(
                    go.Scatter(
                        x=floor_df["quote_date"],
                        y=floor_df["floor_price"],
                        mode="lines",
                        name=f"{floor_label} 最低單卡入場價",
                        line={"color": "#2DD4BF", "width": 2.6, "shape": "spline", "smoothing": 0.4},
                        fill="tozeroy",
                        fillcolor="rgba(45, 212, 191, 0.11)",
                        customdata=floor_df[["cheapest_sku", "cheapest_store"]],
                        hovertemplate="最低入場價: <b>NT$ %{y:,.0f}</b><br>型號: %{customdata[0]}<br>通路: %{customdata[1]}<extra></extra>",
                    )
                )
                y_min_fl = float(floor_df["floor_price"].min()) * 0.94
                y_max_fl = float(max(floor_df["median_price"].max(), floor_df["floor_price"].max())) * 1.05
                _style_plotly(fig_fl, height=345)
                fig_fl.update_layout(
                    title={"text": f"最低入場線 · {floor_label}", "y": 0.97, "yanchor": "top"},
                    margin={"l": 16, "r": 16, "t": 72, "b": 34},
                    yaxis={"title": "", "tickformat": ",", "tickprefix": "NT$ ", "range": [y_min_fl, y_max_fl], "gridcolor": "#252932"},
                    hovermode="x unified",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig_fl, width="stretch", config={"displayModeBar": False})
            else:
                st.info(f"目前尚無 {floor_label} 的歷史單卡價格序列。")
        elif chart_mode == "60日走勢":
            series_df = _slice_timeframe(build_daily_sku_series(quotes_df, selected_sku, window_days=DEFAULT_PDR_WINDOW_DAYS), "quote_date", tf_choice)
            if not series_df.empty:
                show_ref = st.checkbox("疊加史低線與官方 MSRP", value=False)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["ma60"] * 1.05, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
                fig.add_trace(
                    go.Scatter(
                        x=series_df["quote_date"],
                        y=series_df["ma60"] * 0.95,
                        mode="lines",
                        line={"width": 0},
                        fill="tonexty",
                        fillcolor="rgba(45, 212, 191, 0.08)",
                        name="波動帶 (±5%)",
                    )
                )
                fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["ma60"], mode="lines", name="60D 均價", line={"color": "#6B7280", "dash": "dash", "width": 1.7}))
                fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["daily_median"], mode="lines", name="行情中位價", line={"color": "#93C5FD", "width": 2.2}))
                fig.add_trace(go.Scatter(x=series_df["quote_date"], y=series_df["daily_min"], mode="lines", name="最低入手價", line={"color": "#2DD4BF", "width": 2.4}))
                if show_ref:
                    hl = float(series_df["daily_min"].min())
                    fig.add_hline(y=hl, line_dash="dot", line_color="#2DD4BF", annotation_text=f"史低 NT$ {int(hl):,}", annotation_position="bottom right", annotation_font_color="#2DD4BF")
                    msrp_v = sku_row.get("msrp_twd") if not is_bundle_selected else None
                    if pd.notna(msrp_v) and float(msrp_v) > 0:
                        fig.add_hline(y=float(msrp_v), line_dash="dashdot", line_color="#F59E0B", annotation_text=f"MSRP NT$ {int(msrp_v):,}", annotation_position="top right", annotation_font_color="#F59E0B")
                _style_plotly(fig, height=345)
                fig.update_layout(
                    title={"text": f"60日走勢 · {sku_row['chip']}", "y": 0.97, "yanchor": "top"},
                    margin={"l": 16, "r": 16, "t": 72, "b": 34},
                    yaxis={"title": "", "tickformat": ",", "tickprefix": "NT$ ", "gridcolor": "#252932"},
                    hovermode="x unified",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            else:
                st.info("此型號近期僅以限搭機販售，尚無單卡歷史走勢。")
        else:
            st_series = _slice_timeframe(build_store_daily_series(quotes_df, selected_sku), "quote_date", tf_choice)
            if not st_series.empty:
                store_colors = {"原價屋": "#60A5FA", "欣亞數位": "#2DD4BF", "PChome 24h": "#F43F5E"}
                fig_st = go.Figure()
                for st_name, sgrp in st_series.groupby("store"):
                    fig_st.add_trace(
                        go.Scatter(
                            x=sgrp["quote_date"],
                            y=sgrp["price_twd"],
                            mode="lines+markers",
                            name=str(st_name),
                            line={"color": store_colors.get(str(st_name), "#A78BFA"), "width": 2.3},
                            marker={"size": 4.5},
                            hovertemplate=f"{st_name}: NT$ %{{y:,.0f}}<extra></extra>",
                        )
                    )
                _style_plotly(fig_st, height=345)
                fig_st.update_layout(
                    title={"text": f"三通路比價 · {sku_row['chip']}", "y": 0.97, "yanchor": "top"},
                    margin={"l": 16, "r": 16, "t": 72, "b": 34},
                    yaxis={"title": "", "tickformat": ",", "tickprefix": "NT$ ", "gridcolor": "#252932"},
                    hovermode="x unified",
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig_st, width="stretch", config={"displayModeBar": False})
            else:
                st.info("尚無此型號的三通路分線單卡紀錄。")

    # 右下角：方案 C 標誌性「通路即時報價」清單＋象牙白主按鈕＋精簡工具列
    ask_ai_clicked = False
    ai_use_case = "本地 AI" if is_ai_mode else "2K 遊戲"
    ai_urgency = "不急可等"

    with bento_bot_r:
        valid_raw_sku = filter_valid_retail_quotes(quotes_df)
        valid_raw_sku = valid_raw_sku[valid_raw_sku["sku_key"] == selected_sku]

        quote_rows_html = ""
        if not is_bundle_selected and not valid_raw_sku.empty:
            latest_d = valid_raw_sku["quote_date"].max()
            latest_tbl = valid_raw_sku[valid_raw_sku["quote_date"] == latest_d].sort_values("price_twd", ascending=True).copy()
            # 每個通路取最低價呈現乾淨三列，避免重複佔滿版面
            per_store = latest_tbl.drop_duplicates(subset=["store"], keep="first")
            for idx_q, (_, qr) in enumerate(per_store.iterrows()):
                st_nm = str(qr["store"])
                raw_p = int(qr["price_twd"])
                eff_p = int(round(raw_p * (1.0 - ecommerce_cashback_pct / 100.0))) if ecommerce_cashback_pct > 0 and st_nm == "PChome 24h" else raw_p
                stock_lbl = STOCK_ZH_MAP.get(str(qr["stock_status"]), str(qr["stock_status"]))
                dot_c = "#2DD4BF" if str(qr["stock_status"]) == "in_stock" else "#F59E0B"
                price_disp = f"NT$ {eff_p:,}" + (f" (折後)" if eff_p != raw_p else "")
                best_mark = " · 最低" if idx_q == 0 else ""
                url_q = str(qr.get("source_url") or "")
                link_html = f"<a class='c-quote-link' href='{html.escape(url_q)}' target='_blank'>前往賣場 ↗</a>" if url_q else ""
                quote_rows_html += (
                    "<div class='c-quote-row'>"
                    "<div class='c-quote-store'>"
                    f"<span class='c-store-name'><span style='width:6px;height:6px;border-radius:50%;background:{dot_c};display:inline-block;'></span>{html.escape(st_nm)}</span>"
                    f"<span class='c-store-sub'>{html.escape(stock_lbl)}{best_mark}</span>"
                    "</div>"
                    "<div class='c-quote-right'>"
                    f"<span class='c-quote-price'>{html.escape(price_disp)}</span>"
                    f"{link_html}"
                    "</div>"
                    "</div>"
                )
            sub_date_lbl = f"更新 {latest_d}"
        else:
            quote_rows_html = (
                "<div class='c-quote-row'>"
                "<div class='c-quote-store'>"
                f"<span class='c-store-name'>{html.escape(str(sku_row['best_store']))}</span>"
                "<span class='c-store-sub'>目前僅限搭機販售</span>"
                "</div>"
                "<div class='c-quote-right'>"
                f"<span class='c-quote-price'>NT$ {int(sku_row['today_min_price']):,}</span>"
                "</div>"
                "</div>"
            )
            sub_date_lbl = f"更新 {sku_row['as_of_date']}"

        st.markdown(
            f"""
            <div class="c-quotes-card">
                <div class="c-panel-head">
                    <span class="c-panel-title">通路即時報價</span>
                    <span class="c-panel-sub">{html.escape(sub_date_lbl)}</span>
                </div>
                {quote_rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 方案 C 象牙白主 CTA 按鈕
        store_short = "PChome" if sku_row["best_store"] == "PChome 24h" else ("欣亞" if sku_row["best_store"] == "欣亞數位" else str(sku_row["best_store"]))
        if sku_row.get("best_store_url"):
            cb_note = " 折後" if not is_bundle_selected and ecommerce_cashback_pct > 0 and sku_row["best_store"] == "PChome 24h" else ""
            st.link_button(
                f"前往 {store_short} 比價購買（NT$ {int(sku_row['today_min_price']):,}{cb_note}）↗",
                url=str(sku_row["best_store_url"]),
                type="primary",
                width="stretch",
            )

        if not is_bundle_selected:
            in_wl = selected_sku in st.session_state["watchlist_skus"]
            momo_kw = f"{sku_row['brand']} {sku_row['chip']} {str(sku_row.get('series') or '').replace(' OC', '').strip()}".strip()
            momo_url = f"https://www.momoshop.com.tw/search/searchShop.jsp?{urlencode({'keyword': momo_kw})}"

            u1, u2 = st.columns(2)
            with u1:
                st.link_button("momo 查價 ↗", url=momo_url, width="stretch")
            with u2:
                if st.button("已收藏比較" if in_wl else "加入比較清單", key=f"wl_{selected_sku}", width="stretch"):
                    if in_wl:
                        st.session_state["watchlist_skus"].remove(selected_sku)
                    else:
                        if len(st.session_state["watchlist_skus"]) >= 4:
                            st.session_state["watchlist_skus"].pop(0)
                        st.session_state["watchlist_skus"].append(selected_sku)
                    st.rerun()

            u3, u4 = st.columns(2)
            with u3:
                with st.popover("AI 深度評斷", width="stretch"):
                    ai_use_case = st.selectbox(
                        "主要用途",
                        options=["1080p 遊戲", "2K 遊戲", "4K 遊戲", "本地 AI"],
                        index=3 if is_ai_mode else 1,
                        key=f"ai_uc_{selected_sku}",
                    )
                    ai_urgency = st.selectbox(
                        "購卡急迫度",
                        options=["不急可等", "急著裝機"],
                        index=0,
                        key=f"ai_ug_{selected_sku}",
                    )
                    ask_ai_clicked = st.button("產生評斷", key=f"ask_ai_{selected_sku}", type="primary", width="stretch")
            with u4:
                with st.popover("詳情與分享", width="stretch"):
                    if pd.notna(sku_row.get("gta6_native_1440p")):
                        up = str(sku_row.get("gta6_upscaler") or "DLSS 4")
                        st.markdown("**GTA 6 PC 預估幀率（高畫質＋光追）**")
                        st.caption(str(sku_row.get("gta6_badge") or ""))
                        st.markdown(
                            f"- 原生：1080p ~{int(sku_row['gta6_native_1080p'])} / 2K ~{int(sku_row['gta6_native_1440p'])} / 4K ~{int(sku_row['gta6_native_4k'])} FPS\n"
                            f"- {up}＋畫格生成：1080p ~{int(sku_row['gta6_fg_1080p'])} / 2K ~{int(sku_row['gta6_fg_1440p'])} / 4K ~{int(sku_row['gta6_fg_4k'])} FPS"
                            + (
                                f"\n- DLSS 5 神經渲染：1080p ~{int(sku_row['gta6_dlss5_1080p'])} / 2K ~{int(sku_row['gta6_dlss5_1440p'])} / 4K ~{int(sku_row['gta6_dlss5_4k'])} FPS"
                                if pd.notna(sku_row.get("gta6_dlss5_1440p"))
                                else ""
                            )
                        )
                        st.divider()
                    if sku_ml_pred and sku_ml_pred.get("one_liner"):
                        st.markdown(f"**ML 14D 降價分析（{float(sku_ml_pred['drop_prob_pct']):.1f}%）**")
                        st.caption(str(sku_ml_pred["one_liner"]))
                        st.divider()
                    diff_txt = (
                        f"比近60天均價省 NT$ {abs(int(sku_row['price_diff_twd'])):,}"
                        if int(sku_row["price_diff_twd"]) < 0
                        else f"比近60天均價貴 NT$ {int(sku_row['price_diff_twd']):,}"
                    )
                    gta6_line = (
                        f"\n・GTA 6 預估(2K)：原生 ~{int(sku_row['gta6_native_1440p'])} / {sku_row.get('gta6_upscaler', 'DLSS 4')} ~{int(sku_row['gta6_fg_1440p'])} FPS"
                        if pd.notna(sku_row.get("gta6_native_1440p"))
                        else ""
                    )
                    share_text = (
                        f"【{sku_row['display_name']}】\n"
                        f"・今日最低：NT$ {int(sku_row['today_min_price']):,}（{sku_row['best_store']}）\n"
                        f"・買點評估：{sku_row['signal_label']}（{diff_txt}，{sku_row['pdr_pct']:+.1f}%）\n"
                        f"・120天低點：NT$ {int(sku_row['hist_low_price']):,}｜{score_title} {sku_row[score_col]:.0f}/100（同級第 {int(sku_row['peer_rank'])}/{int(sku_row['peer_count'])} 名）"
                        f"{gta6_line}"
                    )
                    if full_share_url:
                        share_text += f"\n・走勢連結：{full_share_url}"
                    st.markdown("**複製問單小卡**")
                    st.code(share_text, language="text")

            if sku_row["best_store"] == "原價屋":
                search_hint = str(sku_row.get("series") or sku_row["chip"]).replace(" OC", "").strip()
                st.caption(f"原價屋估價單無獨立連結：展開「第 12 項 顯示卡」後 Ctrl+F 搜尋 `{search_hint}`。")

    # AI 深度評斷結果卡（點擊產生後呈現於 Bento 下方）
    if not is_bundle_selected:
        ai_state_key = f"ai_res_{selected_sku}_{ai_use_case}_{ai_urgency}"
        if ask_ai_clicked:
            if st.session_state["ai_verdict_req_count"] >= 20 and ai_state_key not in st.session_state:
                st.warning("本次瀏覽已達 AI 查詢上限，重新整理頁面即可重試。")
            else:
                alts = find_best_alternatives(sku_row, eval_df_all, max_n=2)
                sku_clean_dict = {
                    k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                    for k, v in sku_row.to_dict().items()
                }
                with st.spinner("正在比對 120 天歷史價、ML 降價機率與同價位競品..."):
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

    # ========== 2×2 下方：今日精選買點 ＋ 市場異動 ＋ 收合次要工具 ==========
    market_alerts = _cached_market_alerts(db_ver, sources_tuple, chips_tuple)
    if market_alerts:
        visible_sku_set = set(eval_df["sku_key"]) if not eval_df.empty else set()
        shown_alerts = [a for a in market_alerts if a["sku_key"] in visible_sku_set][:3] or market_alerts[:3]
        items_html = "".join(
            f"<span class='alert-chip'>{html.escape(str(a['display_name']))} · {html.escape(str(a['best_store']))} NT$ {int(a['today_min_price']):,}</span>"
            for a in shown_alerts
        )
        more_txt = f"<span style='color:#6B7280;'>等 {len(market_alerts)} 則</span>" if len(market_alerts) > 3 else ""
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='alert-strip'><span class='alert-label'>今日異動</span>{items_html}{more_txt}</div>",
            unsafe_allow_html=True,
        )

    if not eval_df.empty:
        if budget_limit is not None:
            in_stock_pool = eval_df[eval_df["has_retail_in_stock"] == True].copy()  # noqa: E712
            cand_pool = in_stock_pool if not in_stock_pool.empty else eval_df.copy()
            non_red = cand_pool[cand_pool["signal"] != SIGNAL_WAIT]
            if not non_red.empty:
                cand_pool = non_red
            sweet_floor = int(budget_limit * 0.55)
            sweet_pool = cand_pool[cand_pool["today_min_price"] >= sweet_floor]
            if len(sweet_pool) >= 2:
                cand_pool = sweet_pool
            sort_cols = ["vram_gb", score_col, "benchmark_score"] if is_ai_mode else ["benchmark_score", score_col]
            cand_pool = cand_pool.sort_values(sort_cols, ascending=[False] * len(sort_cols))
            dedup_picks = cand_pool.drop_duplicates(subset=["peer_group"], keep="first").head(3)
            if len(dedup_picks) < min(3, len(cand_pool)):
                rem = cand_pool[~cand_pool["sku_key"].isin(set(dedup_picks["sku_key"]))].head(3 - len(dedup_picks))
                picks_df = pd.concat([dedup_picks, rem], ignore_index=True)
            else:
                picks_df = dedup_picks
            picks_heading = f"NT$ {budget_limit:,} 預算內精選"
        else:
            green_picks = eval_df[eval_df["signal"] == SIGNAL_BUY].sort_values([score_col, "pdr_pct"], ascending=[False, True]).head(3)
            if not green_picks.empty:
                picks_df = green_picks
                picks_heading = "今日綠燈買點精選"
            else:
                tracked_pool = eval_df[eval_df["total_tracked_days"] >= 30].copy()
                picks_df = (tracked_pool if not tracked_pool.empty else eval_df).sort_values(
                    ["pct_above_hist_low", score_col], ascending=[True, False]
                ).head(3)
                picks_heading = "貼近 120 天低點精選"

        st.markdown(f"<div class='section-eyebrow'>{picks_heading}</div>", unsafe_allow_html=True)
        p_cols = st.columns(3)
        for idx_p, (col, (_, prow)) in enumerate(zip(p_cols, picks_df.iterrows())):
            v_sc = prow.get(score_col)
            sc_txt = f"{'AI' if is_ai_mode else 'SCORE'} {v_sc:.0f}" if pd.notna(v_sc) else ""
            th_p = SIGNAL_THEME.get(prow["signal"], SIGNAL_THEME[SIGNAL_INSUFFICIENT])
            diff_low = int(prow["diff_from_hist_low"])
            meta_txt = "正處 120D 低點" if diff_low <= 0 else f"距低點 +{diff_low:,}"
            status_txt = "推薦入手" if prow["signal"] == SIGNAL_BUY else str(prow["best_store"])
            with col:
                st.markdown(
                    f"""
                    <div class="c-pick-card">
                        <div class="c-pick-top">
                            <span class="c-pick-tag"><span style="width:6px;height:6px;border-radius:50%;background:{th_p['fg']};display:inline-block;"></span>{html.escape(status_txt)}</span>
                            <span class="c-pick-sc">{html.escape(sc_txt)}</span>
                        </div>
                        <div class="c-pick-name" title="{html.escape(str(prow['display_name']))}">{html.escape(str(prow['display_name']))}</div>
                        <div class="c-pick-bot">
                            <span class="c-pick-price">NT$ {int(prow['today_min_price']):,}</span>
                            <span class="c-pick-meta">{html.escape(str(prow['best_store']))} · {html.escape(meta_txt)}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("切換檢視 →", key=f"jump_top_{idx_p}_{prow['sku_key']}", width="stretch"):
                    _jump_to_sku(str(prow["chip"]), str(prow["sku_key"]))
                    st.rerun()

    # 收合次要工具（多卡對比、近 7 天降價、搭機參考、所有通路明細）
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    wl_valid = [k for k in st.session_state.get("watchlist_skus", []) if not eval_df.empty and k in set(eval_df["sku_key"])]
    if not eval_df.empty and len(eval_df) >= 2:
        with st.expander(f"多卡走勢對比（已收藏 {len(wl_valid)} 張）", expanded=(len(wl_valid) >= 2)):
            cmp_name_map = dict(zip(eval_df["sku_key"], eval_df["display_name"]))
            all_cmp_opts = eval_df["sku_key"].tolist()
            default_cmp = wl_valid[:4] if len(wl_valid) >= 2 else (chip_sub_df["sku_key"].tolist()[:3] if len(chip_sub_df) >= 2 else all_cmp_opts[:3])
            selected_cmp = st.multiselect(
                "選擇 2～4 張顯卡疊圖比較",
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
                                line={"color": ["#2DD4BF", "#60A5FA", "#F43F5E", "#F59E0B"][idx_c % 4], "width": 2.3},
                            )
                        )
                _style_plotly(fig_cmp, height=340)
                fig_cmp.update_layout(yaxis_tickformat=",", hovermode="x unified", legend={"orientation": "h", "y": -0.22})
                st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False})

    dropped_7d = eval_df[eval_df["change_7d_twd"].notna() & (eval_df["change_7d_twd"] < 0)].sort_values("change_7d_twd") if not eval_df.empty else pd.DataFrame()
    if not dropped_7d.empty:
        with st.expander(f"近 7 天降價清單（{len(dropped_7d)} 款）"):
            st.dataframe(
                dropped_7d[["display_name", "today_min_price", "change_7d_twd", "hist_low_price", "best_store", "best_store_url"]].rename(
                    columns={"display_name": "型號", "today_min_price": "今日最低價", "change_7d_twd": "近 7 天變動", "hist_low_price": "120 天低點", "best_store": "通路", "best_store_url": "連結"}
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "今日最低價": st.column_config.NumberColumn("今日最低價", format="NT$ %d"),
                    "近 7 天變動": st.column_config.NumberColumn("近 7 天變動", format="NT$ %+d"),
                    "120 天低點": st.column_config.NumberColumn("120 天低點", format="NT$ %d"),
                    "連結": st.column_config.LinkColumn("連結", display_text="賣場 ↗"),
                },
            )

    bundle_chip = quotes_df[(quotes_df["chip"] == selected_chip) & (quotes_df["sale_type"] == "bundle_only") & (quotes_df["anomaly_flag"] == 0)].copy()
    if not bundle_chip.empty:
        bundle_chip = bundle_chip[bundle_chip["quote_date"] == bundle_chip["quote_date"].max()].sort_values("price_twd")
        with st.expander(f"{selected_chip} 限搭機方案參考（{len(bundle_chip)} 筆）", expanded=(len(chip_sub_df) <= 3 or is_bundle_selected)):
            st.dataframe(
                bundle_chip[["store", "brand", "price_twd", "raw_title", "source_url"]].rename(
                    columns={"store": "通路", "brand": "品牌", "price_twd": "搭機參考價", "raw_title": "原始品名", "source_url": "連結"}
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "搭機參考價": st.column_config.NumberColumn("搭機參考價", format="NT$ %d"),
                    "連結": st.column_config.LinkColumn("連結", display_text="賣場 ↗"),
                },
            )

# ==================== TAB 2：效能排行（單圖切換） ====================
with tab_rank:
    st.markdown(
        f"<div class='page-caption'>{'本地 AI 視角：依每 GB 顯存成本換算 0～100 超值分' if is_ai_mode else '遊戲超值視角：依 3DMark 效能 ÷ 單卡最低價換算 0～100 超值分，並依晶片與 VRAM 自動區分同級距'}。</div>",
        unsafe_allow_html=True,
    )

    rank_view = st.radio(
        "檢視模式",
        options=["超值排行", "跨世代效能天梯", "GTA 6 預估幀率", "全站單卡總表"],
        horizontal=True,
        label_visibility="collapsed",
    )

    vendor_palette = {"NVIDIA": "#2DD4BF", "AMD": "#F43F5E"}

    if rank_view == "超值排行":
        if not eval_df.empty:
            rc1, rc2 = st.columns([2.0, 1.0])
            with rc1:
                r_scope = st.radio(
                    "排行範圍",
                    options=["全站跨陣營", "同級距內比較"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
            if r_scope == "全站跨陣營":
                rank_df = eval_df.dropna(subset=[score_col]).sort_values(score_col, ascending=False).copy()
                if is_ai_mode and st.checkbox("僅顯示 16GB 以上顯存", value=True):
                    rank_df = rank_df[rank_df["vram_gb"].fillna(0) >= 16]
                with rc2:
                    max_n = min(50, max(10, len(rank_df)))
                    top_n = st.slider("顯示筆數", min_value=10, max_value=max_n, value=min(20, max_n), step=5, label_visibility="collapsed")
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
                    color_discrete_map=vendor_palette,
                    text="bar_txt",
                    labels={score_col: f"{score_title}（0～100）", "display_name": "", "vendor": "陣營"},
                )
                fig_rank.update_traces(textposition="outside", cliponaxis=False, textfont={"color": "#E5E7EB", "size": 11.5})
                _style_plotly(fig_rank, height=max(415, len(view_r) * 31 + 115))
                fig_rank.update_layout(
                    title={"text": f"全站超值 Top {len(view_r)}（分數越高越划算）", "y": 0.98, "yanchor": "top"},
                    margin={"l": 16, "r": 16, "t": 84, "b": 32},
                    yaxis={"categoryorder": "total ascending", "dtick": 1},
                    xaxis={"range": [0, 148], "tickvals": [0, 20, 40, 60, 80, 100]},
                    legend={"title_text": "", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig_rank, width="stretch", config={"displayModeBar": False})
            else:
                pg_opts = eval_df["peer_group"].drop_duplicates().tolist()
                sel_pg = st.selectbox("選擇同級距", options=pg_opts)
                sub_r = eval_df[eval_df["peer_group"] == sel_pg].dropna(subset=[score_col]).sort_values(score_col, ascending=False).copy()
                sub_r["bar_txt"] = sub_r.apply(lambda r: f"{r[score_col]:.0f} 分 · NT$ {int(r['today_min_price']):,} ({r['best_store']})", axis=1)
                sig_cmap = {
                    f"{SIGNAL_META[s]['emoji']} {s}": SIGNAL_THEME[s]["fg"]
                    for s in SIGNAL_THEME
                    if s in SIGNAL_META
                }
                fig_pg = px.bar(
                    sub_r,
                    x=score_col,
                    y="display_name",
                    orientation="h",
                    color="signal_label",
                    color_discrete_map=sig_cmap,
                    text="bar_txt",
                    labels={score_col: f"{score_title}（0～100）", "display_name": "", "signal_label": "買點"},
                )
                fig_pg.update_traces(textposition="outside", cliponaxis=False, textfont={"color": "#E5E7EB", "size": 11.5})
                _style_plotly(fig_pg, height=max(355, len(sub_r) * 36 + 115))
                fig_pg.update_layout(
                    title={"text": f"{sel_pg} 同級超值排行", "y": 0.98, "yanchor": "top"},
                    margin={"l": 16, "r": 16, "t": 84, "b": 32},
                    yaxis={"categoryorder": "total ascending", "dtick": 1},
                    xaxis={"range": [0, max(115, float(sub_r[score_col].max()) * 1.32)], "tickvals": [0, 20, 40, 60, 80, 100]},
                    legend={"title_text": "", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
                )
                st.plotly_chart(fig_pg, width="stretch", config={"displayModeBar": False})

    elif rank_view == "跨世代效能天梯":
        ladder_df = pd.DataFrame(GPU_TIER_LADDER).sort_values("score", ascending=False).reset_index(drop=True)
        if not eval_df_all.empty:
            live_min_map = eval_df_all.groupby("chip")["today_min_price"].min().to_dict()
            ladder_df["live_min_twd"] = ladder_df["model"].map(live_min_map)
        else:
            ladder_df["live_min_twd"] = None
        ladder_df["fps_2k"] = ladder_df["model"].map(lambda m: CHIP_CONSUMER_SPECS.get(m, {}).get("fps_1440p"))

        lf1, lf2 = st.columns(2)
        with lf1:
            gen_opt = st.radio("世代", options=["僅最新世代（RTX 50 + RX 9000）", "全世代對照"], horizontal=True)
        with lf2:
            base_opt = st.radio("100% 基準", options=["RTX 5060", "RTX 5090"], horizontal=True)

        vl = ladder_df[ladder_df["gen"].str.startswith("最新世代")].copy() if gen_opt.startswith("僅最新") else ladder_df.copy()
        base_sc = float(ladder_df.loc[ladder_df["model"] == base_opt, "score"].iloc[0])
        vl = vl.sort_values("score", ascending=False).reset_index(drop=True)
        vl["rank"] = range(1, len(vl) + 1)
        vl["rel_pct"] = ((vl["score"] / base_sc) * 100.0).round(0)
        vl["lbl"] = vl.apply(lambda r: f"#{r['rank']} {r['brand']} {r['model']} ({r['vram']})", axis=1)
        vl["txt"] = vl.apply(
            lambda r: f"{r['rel_pct']:.0f}%"
            + (f" · 2K ~{int(r['fps_2k'])} FPS" if pd.notna(r["fps_2k"]) else "")
            + (f" · NT$ {int(r['live_min_twd']):,}" if pd.notna(r["live_min_twd"]) else ""),
            axis=1,
        )
        fig_lad = px.bar(
            vl,
            x="score",
            y="lbl",
            orientation="h",
            color="brand",
            color_discrete_map=vendor_palette,
            text="txt",
            labels={"score": "3DMark 圖形分", "lbl": "", "brand": ""},
        )
        fig_lad.update_traces(textposition="outside", cliponaxis=False, textfont={"color": "#E5E7EB", "size": 11})
        _style_plotly(fig_lad, height=max(405, len(vl) * 32 + 115))
        fig_lad.update_layout(
            title={"text": "NVIDIA × AMD 效能天梯（3DMark Time Spy 圖形分）", "y": 0.98, "yanchor": "top"},
            margin={"l": 16, "r": 16, "t": 84, "b": 32},
            yaxis={"categoryorder": "array", "categoryarray": vl["lbl"].tolist()[::-1], "dtick": 1},
            xaxis={"range": [0, float(vl["score"].max()) * 1.58]},
            legend={"title_text": "", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_lad, width="stretch", config={"displayModeBar": False})

        with st.expander("兩張顯卡直接 PK 效能差距"):
            all_models = [f"{r['brand']} {r['model']}" for _, r in ladder_df.iterrows()]
            pk1, pk2 = st.columns(2)
            with pk1:
                card_a = st.selectbox("顯卡 A", options=all_models, index=all_models.index("NVIDIA RTX 5070 Ti") if "NVIDIA RTX 5070 Ti" in all_models else 0, key="pk_a3")
            with pk2:
                card_b = st.selectbox("顯卡 B", options=all_models, index=all_models.index("AMD RX 9070 XT") if "AMD RX 9070 XT" in all_models else 1, key="pk_b3")
            ra = ladder_df[ladder_df.apply(lambda r: f"{r['brand']} {r['model']}" == card_a, axis=1)].iloc[0]
            rb = ladder_df[ladder_df.apply(lambda r: f"{r['brand']} {r['model']}" == card_b, axis=1)].iloc[0]
            dp = ((float(rb["score"]) - float(ra["score"])) / float(ra["score"])) * 100.0
            st.info(f"**{card_b}**（{int(rb['score']):,} 分）相對於 **{card_a}**（{int(ra['score']):,} 分）：效能差距 **`{dp:+.1f}%`**")

    elif rank_view == "GTA 6 預估幀率":
        g_c1, g_c2 = st.columns([1.0, 2.2])
        with g_c1:
            gta6_res = st.radio("解析度", options=["1080p", "2K", "4K"], index=1, horizontal=True)
        with g_c2:
            gta6_mode = st.radio(
                "加速模式",
                options=["DLSS 4 / FSR 4（最高幀率）", "DLSS 5 神經渲染（RTX 50）", "原生高畫質＋光追"],
                index=0,
                horizontal=True,
            )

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
        if gta6_mode.startswith("DLSS 5"):
            fps_field = f"gta6_dlss5_{res_key}"
            mode_lbl = "DLSS 5 神經渲染＋多畫格 · RTX 50 獨佔"
        elif gta6_mode.startswith("DLSS 4"):
            fps_field = f"gta6_fg_{res_key}"
            mode_lbl = "DLSS 4 / FSR 4＋畫格生成"
        else:
            fps_field = f"gta6_native_{res_key}"
            mode_lbl = "原生高畫質＋光追"

        gta6_rows = []
        for vnd, chp, vrm in gta6_targets:
            g_info = estimate_gta6_fps(chp, vrm)
            if not g_info or g_info.get(fps_field) is None:
                continue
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
            color_discrete_map=vendor_palette,
            text="bar_txt",
            labels={"fps": "預估平均 FPS", "label": "", "vendor": ""},
        )
        fig_g6.add_vline(x=60, line_dash="dash", line_color="#9CA3AF", line_width=1.4)
        fig_g6.add_annotation(
            x=60,
            y=1.01,
            yref="paper",
            text="60 FPS 順玩線",
            showarrow=False,
            font={"size": 11, "color": "#D1D5DB"},
            xanchor="left",
            xshift=4,
            yanchor="bottom",
        )
        fig_g6.update_traces(textposition="outside", cliponaxis=False, textfont={"color": "#E5E7EB", "size": 11})
        _style_plotly(fig_g6, height=max(430, len(gta6_df) * 33 + 120))
        fig_g6.update_layout(
            title={"text": f"GTA 6 預估平均幀率 · {gta6_res}（{mode_lbl}）", "y": 0.98, "yanchor": "top"},
            margin={"l": 16, "r": 16, "t": 88, "b": 32},
            yaxis={"categoryorder": "array", "categoryarray": gta6_df["label"].tolist(), "dtick": 1},
            xaxis={"range": [0, float(gta6_df["fps"].max()) * 1.58]},
            legend={"title_text": "", "orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_g6, width="stretch", config={"displayModeBar": False})
        st.caption("註：GTA 6 PC 版尚未發售，此圖為依架構算力與 VRAM 瓶頸推估之裝機參考值，實際幀率以官方上市實測為準。")

    else:
        if not eval_df.empty:
            export_df = eval_df[
                ["signal_label", "peer_group", "display_name", "today_min_price", "best_store", "hist_low_price", score_col, "fps_1440p", "length_cm", "best_store_url"]
            ].copy()
            export_df["length_disp"] = export_df["length_cm"].apply(lambda v: f"{float(v):.1f} cm" if pd.notna(v) and float(v) > 0 else "—")
            export_view = export_df[
                ["signal_label", "peer_group", "display_name", "today_min_price", "best_store", "hist_low_price", score_col, "fps_1440p", "length_disp", "best_store_url"]
            ].rename(
                columns={
                    "signal_label": "買點",
                    "peer_group": "同級距",
                    "display_name": "型號",
                    "today_min_price": "最低價",
                    "best_store": "通路",
                    "hist_low_price": "120D低點",
                    score_col: f"{score_title}(/100)",
                    "fps_1440p": "2K FPS",
                    "length_disp": "卡長",
                    "best_store_url": "連結",
                }
            )
            st.dataframe(
                export_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "最低價": st.column_config.NumberColumn("最低價", format="NT$ %d"),
                    "120D低點": st.column_config.NumberColumn("120D低點", format="NT$ %d"),
                    f"{score_title}(/100)": st.column_config.NumberColumn(score_title, format="%.0f 分"),
                    "2K FPS": st.column_config.NumberColumn("2K FPS", format="~%d"),
                    "連結": st.column_config.LinkColumn("連結", display_text="賣場 ↗"),
                },
            )
            st.download_button(
                "下載完整比價表 (CSV)",
                data=export_view.drop(columns=["連結"]).to_csv(index=False).encode("utf-8-sig"),
                file_name=f"gpu_radar_{dt.date.today().isoformat()}.csv",
                mime="text/csv",
            )

# ==================== TAB 3：透明度 ====================
with tab_trust:
    st.markdown(
        f"<div class='page-caption'>過去 {tracked_total_days} 天零前視偏差 Walk-Forward 回測、機器學習降價模型稽核與搭機／異常報價過濾紀錄。</div>",
        unsafe_allow_html=True,
    )

    with st.expander("買賣燈號與超值分數公式說明", expanded=False):
        st.markdown(
            """
- **歷史均線偏離度（PDR）**：`[(當日各通路中位價 − 過去 60 日均價) ÷ 過去 60 日均價] × 100%`（60 天內未滿 45 天標示資料不足）。
- **超值分數（0～100 分）**：將 `3DMark Time Spy 圖形分 ÷ 今日最低價` 正規化至 0～100 分；本地 AI 模式改依每 GB 顯存成本換算。
- **推薦入手（綠燈）**：PDR ≤ -5%、同級距（同晶片＋同 VRAM）CP 值優於中位數且有單卡現貨。
- **中立觀望（黃燈）**：價格於 ±5% 內波動，或降價但缺貨／限組裝。
- **建議緩買（紅燈）**：PDR ≥ +5%（明顯高於近兩月均價）。
            """
        )

    st.markdown("<div class='section-head'>Walk-Forward 歷史準確度回測</div>", unsafe_allow_html=True)
    horizon = st.selectbox("買進後觀察天數", options=[7, 14, 21, 30], index=1, format_func=lambda d: f"{d} 天後")
    bt_df, bt_summary = _cached_backtest(db_ver, sources_tuple, chips_tuple, horizon)

    if not bt_df.empty:
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(_render_stat_card("歷史模擬次數", f"{bt_summary['total_evaluated']:,} 次", f"隨機買進 {horizon} 日均變 {bt_summary['baseline_avg_future_change_pct']:+.2f}%"), unsafe_allow_html=True)
        b2.markdown(_render_stat_card("綠燈低點成功率", f"{bt_summary['buy_hit_rate_pct']}%" if bt_summary["buy_hit_rate_pct"] is not None else "0 次", f"{bt_summary['buy_count']} 次（{bt_summary['buy_episodes']} 起波段）"), unsafe_allow_html=True)
        b3.markdown(_render_stat_card("紅燈實質下跌率 (<0%)", f"{bt_summary['wait_strict_drop_rate_pct']}%" if bt_summary["wait_strict_drop_rate_pct"] is not None else "N/A", f"{bt_summary['wait_count']} 次（{bt_summary['wait_episodes']} 起波段）"), unsafe_allow_html=True)
        b4.markdown(_render_stat_card("紅燈未續漲率 (≤0%)", f"{bt_summary['wait_non_rise_rate_pct']}%" if bt_summary["wait_non_rise_rate_pct"] is not None else "N/A", "含持平（未買在起漲段）"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        with st.expander("不同門檻（±3% / ±5% / ±7%）敏感度對照表"):
            sens_df = _cached_sensitivity(db_ver, sources_tuple, chips_tuple, horizon)
            st.dataframe(sens_df, width="stretch", hide_index=True)
            st.download_button("下載門檻回測表 (CSV)", data=sens_df.to_csv(index=False).encode("utf-8-sig"), file_name=f"gpu_backtest_{dt.date.today().isoformat()}.csv", mime="text/csv")

    st.markdown("<div class='section-head'>機器學習 14 天降價機率模型稽核</div>", unsafe_allow_html=True)
    if ml_model_report.get("status") == "ok":
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            _render_stat_card(
                "訓練樣本數（同通路）",
                f"{ml_model_report['train_samples']:,} 筆",
                f"實質降價 {ml_model_report['positive_samples']:,} 筆（{ml_model_report['base_drop_rate_pct']:.1f}%）",
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            _render_stat_card(
                "Top 10% 命中倍數",
                f"{ml_model_report['top10_lift']:.2f}x" if ml_model_report.get("top10_lift") else "N/A",
                f"{ml_model_report['cv_folds']} 折滾動驗證（含 14 天隔離期）",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            _render_stat_card(
                "樣本外 ROC-AUC",
                f"{ml_model_report['roc_auc']:.3f}" if ml_model_report.get("roc_auc") else "N/A",
                f"Brier = {ml_model_report['brier_score']:.4f}" if ml_model_report.get("brier_score") is not None else "",
            ),
            unsafe_allow_html=True,
        )
        m4.markdown(
            _render_stat_card(
                "降價中位數省下",
                f"NT$ {ml_model_report['median_drop_twd']:,}",
                f"均幅 {ml_model_report['median_drop_pct']:.1f}% · 預測 {ml_model_report['predicted_skus']} 款",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        with st.expander("關鍵特徵權重（Top 6）"):
            feat_df = pd.DataFrame(ml_model_report["top_features"]).rename(
                columns={"label_zh": "價格特徵", "importance_pct": "模型權重 (%)"}
            )
            st.dataframe(feat_df[["價格特徵", "模型權重 (%)"]], width="stretch", hide_index=True)
            st.caption("採正則化隨機森林（RandomForestClassifier, max_depth=5），嚴格僅用同通路歷史特徵與 14 天時間序隔離驗證。")
    else:
        st.info(ml_model_report.get("message", "目前歷史樣本數不足，暫無法訓練機器學習模型。"))

    st.markdown("<div class='section-head'>防坑過濾與異常攔截統計</div>", unsafe_allow_html=True)
    non_retail = quotes_df[quotes_df["sale_type"] != "retail_single"]
    anomalies = quotes_df[quotes_df["anomaly_flag"] == 1]

    a1, a2, a3 = st.columns(3)
    a1.markdown(_render_stat_card("純淨單卡新品報價", f"{len(filter_valid_retail_quotes(quotes_df)):,} 筆", "納入行情與超值排行"), unsafe_allow_html=True)
    a2.markdown(_render_stat_card("已攔截搭機／非新品", f"{len(non_retail):,} 筆", "限組裝 / 組合包 / 福利品 / 二手"), unsafe_allow_html=True)
    a3.markdown(_render_stat_card("已攔截異常高低價", f"{len(anomalies):,} 筆", "疑標錯價或極端溢價"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    with st.expander(f"已隔離之搭機／非新品清單（最新 200 筆，共 {len(non_retail):,} 筆）"):
        if not non_retail.empty:
            sale_label = {"bundle_only": "限組裝／組合包", "refurbished": "福利品", "used": "二手"}
            nr_view = non_retail.sort_values("quote_date", ascending=False).head(200).copy()
            nr_view["sale_type_zh"] = nr_view["sale_type"].map(sale_label).fillna(nr_view["sale_type"])
            st.dataframe(
                nr_view[["quote_date", "store", "sale_type_zh", "chip", "raw_title", "price_twd", "source_url"]].rename(
                    columns={"quote_date": "日期", "store": "通路", "sale_type_zh": "類型", "chip": "晶片", "raw_title": "原始品名", "price_twd": "標價", "source_url": "連結"}
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "標價": st.column_config.NumberColumn("標價", format="NT$ %d"),
                    "連結": st.column_config.LinkColumn("連結", display_text="賣場 ↗"),
                },
            )
    if not anomalies.empty:
        with st.expander(f"疑似異常標價清單（{len(anomalies)} 筆）"):
            st.dataframe(
                anomalies[["quote_date", "store", "chip", "raw_title", "price_twd", "anomaly_reason", "source_url"]],
                width="stretch",
                hide_index=True,
            )

# ==================== 極簡冷灰頁尾 ====================
store_health = load_store_health()
health_items: list[str] = []
for st_name in STORES:
    h = store_health.get(st_name)
    if h:
        dot_c = "#2DD4BF" if h.get("success") else "#F43F5E"
        ts_short = str(h.get("updated_at", ""))[:16].replace("T", " ")
        health_items.append(
            f"<span class='health-item'><span style='width:6px;height:6px;border-radius:50%;background:{dot_c};display:inline-block;'></span>"
            f"{html.escape(st_name)}（{int(h.get('count', 0))} 筆 · {html.escape(ts_short)}）</span>"
        )
    else:
        st_rows = quotes_df[quotes_df["store"] == st_name]
        dot_c = "#2DD4BF" if not st_rows.empty else "#6B7280"
        lbl = f"{st_name}（最新 {st_rows['quote_date'].max()}）" if not st_rows.empty else st_name
        health_items.append(
            f"<span class='health-item'><span style='width:6px;height:6px;border-radius:50%;background:{dot_c};display:inline-block;'></span>"
            f"{html.escape(lbl)}</span>"
        )

st.markdown(
    f"""
    <div class="gr-footer">
        <div class="health-row">{''.join(health_items)}</div>
        <div>免責聲明：報價擷取自台灣零售通路公開頁面，預估 FPS 為 3DMark 換算參考；實際售價、刷卡回饋與搭機限制請以各通路結帳頁為準。</div>
    </div>
    """,
    unsafe_allow_html=True,
)
