"""SQLite 資料庫管理模組：儲存原始報價、清洗後報價、3DMark 跑分基準與通路健康度。"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from .config import BENCHMARK_SCORES, DB_PATH


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS benchmarks (
    chip TEXT PRIMARY KEY,
    benchmark_name TEXT NOT NULL,
    score REAL NOT NULL,
    vram_gb INTEGER,
    msrp_twd INTEGER
);

CREATE TABLE IF NOT EXISTS quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quote_date TEXT NOT NULL,           -- YYYY-MM-DD
    store TEXT NOT NULL,                -- 原價屋 / 欣亞數位 / PChome 24h / 歷史匯入
    raw_title TEXT NOT NULL,
    brand TEXT,
    chip TEXT,                          -- RTX 5060~5090 / RX 9060~9070
    series TEXT,                        -- 如 PRIME OC / VENTUS 3X / NITRO+
    vram_gb INTEGER,
    sku_key TEXT NOT NULL,              -- 嚴格歸一化鍵值：同品牌+同晶片+同系列+同VRAM
    price_twd INTEGER NOT NULL,
    sale_type TEXT NOT NULL,            -- retail_single / bundle_only / refurbished / used
    stock_status TEXT NOT NULL,         -- in_stock / out_of_stock / bundle_only
    anomaly_flag INTEGER NOT NULL DEFAULT 0,
    anomaly_reason TEXT DEFAULT '',
    source_url TEXT DEFAULT '',
    image_url TEXT DEFAULT '',
    length_cm REAL,
    cooling_type TEXT DEFAULT '',
    warranty_years INTEGER,
    data_source TEXT NOT NULL DEFAULT 'live', -- live / pc_stonks / csv_import / simulated
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(quote_date, store, sku_key, sale_type, data_source)
);

CREATE INDEX IF NOT EXISTS idx_quotes_sku_date ON quotes(sku_key, quote_date);
CREATE INDEX IF NOT EXISTS idx_quotes_chip_date ON quotes(chip, quote_date);
CREATE INDEX IF NOT EXISTS idx_quotes_source ON quotes(data_source);

CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("image_url", "TEXT DEFAULT ''"),
    ("length_cm", "REAL"),
    ("cooling_type", "TEXT DEFAULT ''"),
    ("warranty_years", "INTEGER"),
]


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_migrations(conn: sqlite3.Connection) -> None:
    """無痛遷移既有 SQLite 資料庫，補齊新增之商品實圖與硬體規格欄位。"""
    existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(quotes)").fetchall()}
    for col_name, col_def in _MIGRATION_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE quotes ADD COLUMN {col_name} {col_def}")


def init_db(db_path: Path | str = DB_PATH) -> None:
    """初始化資料表、執行欄位遷移並寫入 3DMark 預設基準跑分。"""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _ensure_migrations(conn)
        for chip, meta in BENCHMARK_SCORES.items():
            conn.execute(
                """
                INSERT INTO benchmarks (chip, benchmark_name, score, vram_gb, msrp_twd)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chip) DO UPDATE SET
                    benchmark_name=excluded.benchmark_name,
                    score=excluded.score,
                    vram_gb=excluded.vram_gb,
                    msrp_twd=excluded.msrp_twd
                """,
                (chip, meta["benchmark_name"], meta["score"], meta["vram_gb"], meta["msrp_twd"]),
            )
        conn.commit()


def upsert_quotes(records: Iterable[dict], db_path: Path | str = DB_PATH) -> int:
    """批次寫入或更新清洗後的報價資料，回傳寫入筆數。"""
    rows = []
    for rec in records:
        r = dict(rec)
        r.setdefault("image_url", "")
        r.setdefault("length_cm", None)
        r.setdefault("cooling_type", "")
        r.setdefault("warranty_years", None)
        rows.append(r)

    if not rows:
        return 0

    sql = """
    INSERT INTO quotes (
        quote_date, store, raw_title, brand, chip, series, vram_gb, sku_key,
        price_twd, sale_type, stock_status, anomaly_flag, anomaly_reason,
        source_url, image_url, length_cm, cooling_type, warranty_years, data_source
    ) VALUES (
        :quote_date, :store, :raw_title, :brand, :chip, :series, :vram_gb, :sku_key,
        :price_twd, :sale_type, :stock_status, :anomaly_flag, :anomaly_reason,
        :source_url, :image_url, :length_cm, :cooling_type, :warranty_years, :data_source
    )
    ON CONFLICT(quote_date, store, sku_key, sale_type, data_source) DO UPDATE SET
        raw_title=excluded.raw_title,
        price_twd=excluded.price_twd,
        stock_status=excluded.stock_status,
        anomaly_flag=excluded.anomaly_flag,
        anomaly_reason=excluded.anomaly_reason,
        source_url=excluded.source_url,
        image_url=COALESCE(NULLIF(excluded.image_url, ''), quotes.image_url),
        length_cm=COALESCE(excluded.length_cm, quotes.length_cm),
        cooling_type=COALESCE(NULLIF(excluded.cooling_type, ''), quotes.cooling_type),
        warranty_years=COALESCE(excluded.warranty_years, quotes.warranty_years)
    """
    with get_connection(db_path) as conn:
        _ensure_migrations(conn)
        conn.executemany(sql, rows)
        conn.commit()
    return len(rows)


def delete_by_data_source(data_source: str, db_path: Path | str = DB_PATH) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM quotes WHERE data_source = ?", (data_source,))
        conn.commit()
        return cur.rowcount


def load_benchmarks(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM benchmarks ORDER BY score ASC", conn)


def load_quotes(
    db_path: Path | str = DB_PATH,
    data_sources: Optional[list[str]] = None,
    chips: Optional[list[str]] = None,
) -> pd.DataFrame:
    """讀取報價資料表，可依資料來源與晶片篩選。"""
    query = "SELECT * FROM quotes WHERE 1=1"
    params: list = []
    if data_sources:
        placeholders = ",".join("?" for _ in data_sources)
        query += f" AND data_source IN ({placeholders})"
        params.extend(data_sources)
    if chips:
        placeholders = ",".join("?" for _ in chips)
        query += f" AND chip IN ({placeholders})"
        params.extend(chips)
    query += " ORDER BY quote_date ASC, store ASC"

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def get_meta(key: str, default: Optional[str] = None, db_path: Path | str = DB_PATH) -> Optional[str]:
    """讀取系統中繼設定（例如最後自動更新時間戳）。"""
    with get_connection(db_path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS app_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default


def set_meta(key: str, value: str, db_path: Path | str = DB_PATH) -> None:
    """寫入系統中繼設定。"""
    with get_connection(db_path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS app_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            "INSERT INTO app_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )
        conn.commit()


def save_store_health(reports: Iterable[object], db_path: Path | str = DB_PATH) -> None:
    """儲存各通路最後一次同步的健康狀態（供前台頁尾顯示連線狀態燈號）。"""
    now_str = dt.datetime.now().isoformat(timespec="seconds")
    current = load_store_health(db_path)
    for rep in reports:
        store_name = str(getattr(rep, "store", ""))
        if not store_name:
            continue
        current[store_name] = {
            "success": bool(getattr(rep, "success", False)),
            "count": int(getattr(rep, "cleaned_count", len(getattr(rep, "records", [])))),
            "error": str(getattr(rep, "error", ""))[:160],
            "updated_at": now_str,
        }
    set_meta("store_health_json", json.dumps(current, ensure_ascii=False), db_path=db_path)


def load_store_health(db_path: Path | str = DB_PATH) -> dict[str, dict]:
    """讀取各通路最後一次同步狀態。"""
    raw = get_meta("store_health_json", db_path=db_path)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}
