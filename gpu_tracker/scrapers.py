"""台灣零售通路資料擷取模組（支援 NVIDIA RTX 50 + AMD RX 9000 跨陣營與商品縮圖擷取）。

支援資料來源：
1. 原價屋 Coolpc（公開估價單 HTML 解析）
2. PChome 24h（公開搜尋 JSON API，含商品縮圖擷取）
3. 欣亞數位 Sinya（公開估價 JSON API，含商品縮圖擷取，遇改版優雅降級）
4. 原價屋時光機 pc.stonks.tw（歷史快照與區間價格補齊）
5. 比價網 / 自訂歷史 CSV 匯入
"""

from __future__ import annotations

import datetime as dt
import io
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from .cleaner import clean_quote_record
from .config import PCHOME_SEARCH_QUERIES

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
}

PRICE_RE = re.compile(r"\$\s*([\d,]{4,7})")


@dataclass
class ScrapeReport:
    store: str
    success: bool
    raw_count: int = 0
    cleaned_count: int = 0
    error: str = ""
    records: list[dict] = field(default_factory=list)


def _normalize_image_url(raw_img: str, base_host: str = "") -> str:
    img = str(raw_img or "").strip()
    if not img:
        return ""
    if img.startswith(("http://", "https://")):
        return img
    if img.startswith("//"):
        return f"https:{img}"
    if base_host:
        return f"{base_host.rstrip('/')}/{img.lstrip('/')}"
    return ""


def parse_coolpc_html(html_text: str, quote_date: str) -> tuple[int, list[dict]]:
    """解析原價屋 evaluate.php 的 HTML，抽出目標顯示卡報價（NVIDIA RTX 50 + AMD RX 9000）。"""
    soup = BeautifulSoup(html_text, "lxml")

    # 動態尋找顯示卡對應的 <select>（原價屋通常為 name='n12'，同時以內容關鍵字防呆）
    vga_select = soup.find("select", {"name": "n12"})
    if vga_select is None:
        for sel in soup.find_all("select"):
            sample_text = sel.get_text(" ", strip=True)[:2000]
            if "RTX 50" in sample_text or "RTX50" in sample_text or "RX 90" in sample_text or "顯示卡" in sample_text:
                vga_select = sel
                break

    if vga_select is None:
        return 0, []

    raw_count = 0
    cleaned: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()

    for opt in vga_select.find_all("option"):
        text = opt.get_text(" ", strip=True)
        if not text:
            continue
        m_price = PRICE_RE.search(text)
        if not m_price:
            continue

        raw_count += 1
        price_twd = int(m_price.group(1).replace(",", ""))
        is_disabled = opt.has_attr("disabled")
        explicit_stock = "out_of_stock" if is_disabled else None

        rec = clean_quote_record(
            quote_date=quote_date,
            store="原價屋",
            raw_title=text,
            price_twd=price_twd,
            stock_status=explicit_stock,
            source_url="https://www.coolpc.com.tw/evaluate.php",
            data_source="live",
        )
        if rec:
            dedup = (rec["sku_key"], rec["sale_type"])
            # 若同一通路同一 SKU 有多筆，保留較低價
            if dedup not in seen_keys:
                seen_keys.add(dedup)
                cleaned.append(rec)
            else:
                for idx, existing in enumerate(cleaned):
                    if (existing["sku_key"], existing["sale_type"]) == dedup:
                        if rec["price_twd"] < existing["price_twd"]:
                            cleaned[idx] = rec
                        break

    return raw_count, cleaned


def scrape_coolpc(quote_date: Optional[str] = None, timeout: int = 15) -> ScrapeReport:
    """抓取原價屋線上估價單公開牌價。"""
    qdate = quote_date or dt.date.today().isoformat()
    url = "https://www.coolpc.com.tw/evaluate.php"
    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        # 原價屋估價單採 Big5 / CP950 編碼，若解碼失敗則回退 UTF-8
        try:
            html_text = resp.content.decode("cp950", errors="replace")
        except Exception:
            html_text = resp.text

        raw_count, cleaned = parse_coolpc_html(html_text, qdate)
        return ScrapeReport(
            store="原價屋",
            success=True,
            raw_count=raw_count,
            cleaned_count=len(cleaned),
            records=cleaned,
        )
    except Exception as exc:
        return ScrapeReport(store="原價屋", success=False, error=str(exc))


def scrape_pchome(quote_date: Optional[str] = None, timeout: int = 15) -> ScrapeReport:
    """透過 PChome 24h 公開搜尋 API（v4.3）抓取目標顯示卡報價與商品縮圖。"""
    qdate = quote_date or dt.date.today().isoformat()
    api_url = "https://ecshweb.pchome.com.tw/search/v4.3/all/results"

    raw_count = 0
    cleaned_map: dict[tuple[str, str], dict] = {}
    errors: list[str] = []

    for query_chip in PCHOME_SEARCH_QUERIES:
        try:
            # 同時抓暢銷排序 (sale/dc) 與價格由低到高 (prc/ac)，避免高價顯卡+主機板套裝把單卡擠出前兩頁
            for sort_mode in ("sale/dc", "prc/ac"):
                for page in (1, 2):
                    params = {"q": f"{query_chip} 顯示卡", "page": page, "sort": sort_mode}
                    resp = requests.get(api_url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
                    resp.raise_for_status()
                    payload = resp.json()
                    # 相容 PChome v4.3 (Prods/Name/Price/PicB) 與舊版小寫鍵名
                    prods = payload.get("Prods") or payload.get("prods") or []
                    if not prods:
                        break
                    for item in prods:
                        title = str(item.get("Name") or item.get("name") or "")
                        price = int(item.get("Price") or item.get("price") or 0)
                        prod_id = str(item.get("Id") or item.get("id") or "")
                        if not title or price <= 0:
                            continue
                        # PChome 顯示卡與零組件分類代號為 DRAD / DSBC，過濾筆電（DHA*）等整機品項
                        if prod_id and not prod_id.startswith(("DRAD", "DSBC")):
                            continue
                        raw_pic = str(
                            item.get("PicB")
                            or item.get("PicS")
                            or item.get("picB")
                            or item.get("picS")
                            or ""
                        )
                        image_url = _normalize_image_url(raw_pic, base_host="https://cs-a.ecimg.tw")
                        raw_count += 1
                        rec = clean_quote_record(
                            quote_date=qdate,
                            store="PChome 24h",
                            raw_title=title,
                            price_twd=price,
                            stock_status=None,
                            source_url=f"https://24h.pchome.com.tw/prod/{prod_id}" if prod_id else "",
                            image_url=image_url,
                            data_source="live",
                        )
                        if rec:
                            key = (rec["sku_key"], rec["sale_type"])
                            if key not in cleaned_map or rec["price_twd"] < cleaned_map[key]["price_twd"]:
                                cleaned_map[key] = rec
        except Exception as exc:
            errors.append(f"{query_chip}: {exc}")

    records = list(cleaned_map.values())
    if errors and not records:
        return ScrapeReport(store="PChome 24h", success=False, error="; ".join(errors))
    return ScrapeReport(
        store="PChome 24h",
        success=True,
        raw_count=raw_count,
        cleaned_count=len(records),
        error="; ".join(errors),
        records=records,
    )


def parse_sinya_api_prods(items: list[dict], quote_date: str) -> tuple[int, list[dict]]:
    """解析欣亞數位 diy/api_prods JSON 清單，抽出獨立顯示卡（diy_id='5'）目標型號與商品縮圖。"""
    raw_count = 0
    cleaned_map: dict[tuple[str, str], dict] = {}

    for item in items:
        if str(item.get("diy_id")) != "5":
            continue
        prod_id = str(item.get("prod_id") or "")
        if not prod_id or prod_id.startswith("T"):
            continue

        raw_price = item.get("sortPrice") or item.get("price") or 0
        try:
            price_twd = int(str(raw_price).replace(",", "").strip())
        except ValueError:
            continue
        if price_twd <= 0:
            continue

        raw_html_name = str(item.get("prod_name") or "")
        clean_title = BeautifulSoup(raw_html_name, "lxml").get_text(" ", strip=True)
        stock_text = str(item.get("stockText") or "")
        explicit_stock = (
            "out_of_stock"
            if any(k in stock_text for k in ("缺貨", "售完", "補貨", "停產"))
            else None
        )
        # 欣亞 API 的 `image` 欄位為完整圖片網址，`prod_img` 僅為檔名，須優先取 `image`
        raw_img = str(item.get("image") or item.get("img") or "")
        if not raw_img and item.get("prod_img"):
            raw_img = f"https://www.sinya.com.tw/upload/prod/{str(item['prod_img']).lstrip('/')}"
        image_url = _normalize_image_url(raw_img, base_host="https://www.sinya.com.tw")

        raw_count += 1
        rec = clean_quote_record(
            quote_date=quote_date,
            store="欣亞數位",
            raw_title=clean_title,
            price_twd=price_twd,
            stock_status=explicit_stock,
            source_url=f"https://www.sinya.com.tw/prod/{prod_id}",
            image_url=image_url,
            data_source="live",
        )
        if rec:
            key = (rec["sku_key"], rec["sale_type"])
            if key not in cleaned_map or rec["price_twd"] < cleaned_map[key]["price_twd"]:
                cleaned_map[key] = rec

    return raw_count, list(cleaned_map.values())


def scrape_sinya(quote_date: Optional[str] = None, timeout: int = 20) -> ScrapeReport:
    """透過欣亞數位公開估價 API（diy/api_prods）抓取顯示卡報價。"""
    qdate = quote_date or dt.date.today().isoformat()
    api_url = "https://www.sinya.com.tw/diy/api_prods"
    headers = {
        **DEFAULT_HEADERS,
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.sinya.com.tw/diy",
    }
    try:
        resp = requests.get(api_url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list):
            return ScrapeReport(store="欣亞數位", success=False, error="API 回傳格式非清單")

        raw_count, records = parse_sinya_api_prods(items, qdate)
        return ScrapeReport(
            store="欣亞數位",
            success=True,
            raw_count=raw_count,
            cleaned_count=len(records),
            records=records,
        )
    except Exception as exc:
        return ScrapeReport(store="欣亞數位", success=False, error=str(exc))


def parse_stonks_product_history(
    pid: int,
    fallback_title: str,
    history_payload: dict,
    start_date: dt.date,
    end_date: dt.date,
) -> list[dict]:
    """將 pc.stonks.tw /api/products/{pid}/history 回傳之區間價格展開為逐日標準化報價。"""
    events = history_payload.get("events") or []
    records: list[dict] = []

    for kind_obj in history_payload.get("kinds") or []:
        kind = str(kind_obj.get("kind") or "").strip()
        for run in kind_obj.get("runs") or []:
            price_twd = int(run.get("p") or 0)
            if price_twd <= 0:
                continue

            run_s_ts = int(run.get("s") or 0)
            run_e_ts = int(run.get("e") or 0)
            if not run_s_ts or not run_e_ts:
                continue

            run_s_date = max(start_date, dt.datetime.fromtimestamp(run_s_ts).date())
            run_e_date = min(end_date, dt.datetime.fromtimestamp(run_e_ts).date())
            if run_s_date > run_e_date:
                continue

            # 尋找該區間內最新的商品名稱描述，若無則退回快照名稱
            title = fallback_title
            for ev in reversed(events):
                ev_t = int(ev.get("t") or 0)
                ev_text = str(ev.get("text") or "").strip()
                if ev_text and ev_t <= run_e_ts and str(ev.get("kind") or "").strip() == kind:
                    title = ev_text
                    break

            if kind in ("搭機", "限搭機", "限組裝") and not any(k in title for k in ("限搭機", "限組裝", "搭機")):
                title = f"限搭機 {title}"
            elif kind == "加購":
                continue

            # 傳入 stock_status=None，讓標題中的「售完／缺貨」關鍵字能被正確辨識
            template = clean_quote_record(
                quote_date=run_s_date.isoformat(),
                store="原價屋",
                raw_title=title,
                price_twd=price_twd,
                stock_status=None,
                source_url=f"https://pc.stonks.tw/history.html?product={pid}",
                data_source="pc_stonks",
            )
            if not template:
                continue

            cur = run_s_date
            while cur <= run_e_date:
                row = dict(template)
                row["quote_date"] = cur.isoformat()
                records.append(row)
                cur += dt.timedelta(days=1)

    return records


def scrape_pc_stonks_history(
    days_back: int = 120,
    end_date: Optional[dt.date] = None,
    timeout: int = 25,
) -> ScrapeReport:
    """從原價屋時光機（pc.stonks.tw）公開 API 擷取近 N 天目標顯卡真實歷史報價（含 RTX 50 與 RX 9000）。"""
    today = end_date or dt.date.today()
    max_hist_date = today - dt.timedelta(days=1)
    min_hist_date = today - dt.timedelta(days=days_back)

    session = requests.Session()
    session.headers.update({**DEFAULT_HEADERS, "Referer": "https://pc.stonks.tw/"})

    try:
        snaps = session.get("https://pc.stonks.tw/api/snapshots", timeout=timeout).json()
        if not snaps:
            return ScrapeReport(store="原價屋時光機", success=False, error="無法取得歷史快照清單")

        now_ts = int(snaps[-1]["t"])
        # 依 days_back 等距取樣多點時間快照（每 45 天一點），涵蓋整段期間曾上架的所有目標型號
        step = 30 if days_back <= 150 else 45
        offsets = sorted(set(range(0, max(1, days_back) + 1, step)) | {days_back})
        ref_snaps: dict[int, dict] = {}
        for d_ago in offsets:
            target_t = now_ts - d_ago * 86400
            best = min(snaps, key=lambda x: abs(int(x["t"]) - target_t))
            ref_snaps[int(best["id"])] = best

        pid_titles: dict[int, str] = {}
        for sid in ref_snaps:
            sdata = session.get(f"https://pc.stonks.tw/api/snapshots/{sid}", timeout=timeout).json()
            vga_cat = next((c for c in sdata.get("categories", []) if c.get("no") == 12), None)
            if not vga_cat:
                continue
            for it in vga_cat.get("items", []):
                pid = it.get("pid")
                txt = str(it.get("text") or "").strip()
                upper = txt.upper()
                is_target_nv = "RTX" in upper and any(k in txt for k in ("5060", "5070", "5080", "5090"))
                is_target_amd = "RX" in upper and any(k in txt for k in ("9060", "9070"))
                if pid and txt and (is_target_nv or is_target_amd):
                    pid_titles[int(pid)] = txt

        if not pid_titles:
            return ScrapeReport(store="原價屋時光機", success=False, error="未找到目標顯卡歷史產品")

        def _fetch_one(item: tuple[int, str]) -> list[dict]:
            pid, fallback = item
            resp = session.get(f"https://pc.stonks.tw/api/products/{pid}/history", timeout=timeout)
            resp.raise_for_status()
            return parse_stonks_product_history(
                pid=pid,
                fallback_title=fallback,
                history_payload=resp.json(),
                start_date=min_hist_date,
                end_date=max_hist_date,
            )

        dedup_map: dict[tuple[str, str, str], dict] = {}
        errors = 0
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(_fetch_one, pair) for pair in pid_titles.items()]
            for fut in as_completed(futures):
                try:
                    for rec in fut.result():
                        key = (rec["quote_date"], rec["sku_key"], rec["sale_type"])
                        if key not in dedup_map or rec["price_twd"] < dedup_map[key]["price_twd"]:
                            dedup_map[key] = rec
                except Exception:
                    errors += 1

        records = list(dedup_map.values())
        err_msg = f"（{errors} 個型號連線逾時略過）" if errors else ""
        return ScrapeReport(
            store="原價屋時光機 (pc.stonks.tw)",
            success=True,
            raw_count=len(pid_titles),
            cleaned_count=len(records),
            error=err_msg,
            records=records,
        )
    except Exception as exc:
        return ScrapeReport(store="原價屋時光機 (pc.stonks.tw)", success=False, error=str(exc))


def scrape_all_stores(quote_date: Optional[str] = None) -> list[ScrapeReport]:
    """並行執行所有目標通路爬蟲（大幅縮短更新等待時間），單一通路失敗不影響其餘通路。"""
    qdate = quote_date or dt.date.today().isoformat()
    tasks = [
        ("原價屋", scrape_coolpc),
        ("PChome 24h", scrape_pchome),
        ("欣亞數位", scrape_sinya),
    ]
    results: dict[str, ScrapeReport] = {}
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        fut_map = {pool.submit(fn, qdate): name for name, fn in tasks}
        for fut in as_completed(fut_map):
            store_name = fut_map[fut]
            try:
                results[store_name] = fut.result()
            except Exception as exc:
                results[store_name] = ScrapeReport(store=store_name, success=False, error=str(exc))
    return [results[name] for name, _ in tasks]


def parse_history_csv(file_obj_or_path: str | Path | io.IOBase) -> list[dict]:
    """匯入比價網或自行整理之歷史 CSV 報價並套用清洗規則。

    必要欄位：quote_date, store, raw_title, price_twd
    選填欄位：stock_status, source_url, image_url
    """
    df = pd.read_csv(file_obj_or_path)
    required_cols = {"quote_date", "store", "raw_title", "price_twd"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(sorted(missing))}")

    cleaned: list[dict] = []
    for _, row in df.iterrows():
        rec = clean_quote_record(
            quote_date=str(row["quote_date"]).strip()[:10],
            store=str(row["store"]).strip(),
            raw_title=str(row["raw_title"]).strip(),
            price_twd=int(float(row["price_twd"])),
            stock_status=str(row["stock_status"]).strip() if "stock_status" in df.columns and pd.notna(row["stock_status"]) else None,
            source_url=str(row["source_url"]).strip() if "source_url" in df.columns and pd.notna(row["source_url"]) else "",
            image_url=str(row["image_url"]).strip() if "image_url" in df.columns and pd.notna(row["image_url"]) else "",
            data_source="csv_import",
        )
        if rec:
            cleaned.append(rec)
    return cleaned
