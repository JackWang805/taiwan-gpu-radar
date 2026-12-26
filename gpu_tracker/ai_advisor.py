"""AI 顯卡買手深度評斷模組（方案 A 極簡版）。

特色：
1. 100% 基於當日真實資料庫數據（價格、60 日均價、120 天史低、VRAM、卡長、供電接頭、GTA 6 預估與同價位真實替代卡）做 Grounded 判斷，絕不瞎編市價。
2. 透過標準 requests 呼叫 Google Gemini API（gemini-2.5-flash），零額外套件依賴，輸出嚴格 JSON 結構化短評。
3. 若尚未設定 GEMINI_API_KEY、網路逾時或觸發免費額度上限，自動優雅降級為本地量化規則評斷，確保網站 100% 可用。
"""

from __future__ import annotations

import json
import re
from typing import Optional

import pandas as pd
import requests

DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
FALLBACK_GEMINI_MODELS = ("gemini-flash-latest", "gemini-flash-lite-latest")
_DISCOVERED_MODELS_CACHE: list[str] = []


def _discover_gemini_models(api_key: str, timeout: int = 8) -> list[str]:
    """透過官方 ListModels API 自動偵測此金鑰目前可用的最新 Gemini Flash 模型清單。"""
    if _DISCOVERED_MODELS_CACHE:
        return list(_DISCOVERED_MODELS_CACHE)
    try:
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            timeout=timeout,
        )
        if int(getattr(resp, "status_code", 500)) >= 400:
            return []
        models = resp.json().get("models") or []
        candidates: list[str] = []
        skip_tokens = (
            "embedding", "imagen", "veo", "tts", "audio", "robotics",
            "aqa", "learnlm", "gemma", "omni", "image", "computer-use", "deep-research",
        )
        for m in models:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            raw_name = str(m.get("name") or "").replace("models/", "").strip()
            low = raw_name.lower()
            if not low.startswith("gemini") or any(tok in low for tok in skip_tokens):
                continue
            candidates.append(raw_name)

        def _sort_key(name: str) -> tuple[int, float, str]:
            low = name.lower()
            ver_m = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
            ver = float(ver_m.group(1)) if ver_m else 0.0
            if low in ("gemini-flash-latest", "gemini-flash-lite-latest"):
                return (0, 99.0 if "lite" not in low else 98.0, low)
            if "flash" in low and "lite" not in low and "exp" not in low:
                return (1, -ver, low)
            if "flash-lite" in low:
                return (2, -ver, low)
            if "flash" in low:
                return (3, -ver, low)
            return (4, -ver, low)

        candidates.sort(key=_sort_key)
        _DISCOVERED_MODELS_CACHE.extend(candidates[:10])
        return list(_DISCOVERED_MODELS_CACHE)
    except Exception:
        return []


def find_best_alternatives(
    sku_row: pd.Series,
    eval_df: pd.DataFrame,
    max_n: int = 2,
) -> list[dict]:
    """從當日有單卡現貨的真實報價中，挑出最值得對照的同價位替代方案（優先含跨陣營 N↔A 競品）。"""
    if eval_df.empty:
        return []

    cur_sku = str(sku_row["sku_key"])
    cur_price = int(sku_row["today_min_price"])
    cur_vendor = str(sku_row.get("vendor") or "")
    cur_score = float(sku_row.get("value_score") or 0.0)

    low_p = int(cur_price * 0.80)
    high_p = int(cur_price * 1.18)

    pool = eval_df[
        (eval_df["sku_key"] != cur_sku)
        & (eval_df["has_retail_in_stock"] == True)  # noqa: E712
        & (eval_df["today_min_price"] >= low_p)
        & (eval_df["today_min_price"] <= high_p)
    ].copy()

    if pool.empty:
        return []

    # 依超值分數高到低排序，優先挑「跨陣營最超值 1 張」＋「全場最超值 1 張」
    pool = pool.sort_values(["value_score", "today_min_price"], ascending=[False, True])
    picked: list[dict] = []
    seen_chips: set[str] = set()

    def _pack(r: pd.Series) -> dict:
        return {
            "sku_key": str(r["sku_key"]),
            "display_name": str(r["display_name"]),
            "chip": str(r["chip"]),
            "vendor": str(r.get("vendor") or ""),
            "vram_gb": int(r["vram_gb"]) if pd.notna(r.get("vram_gb")) else None,
            "today_min_price": int(r["today_min_price"]),
            "price_diff_vs_cur": int(r["today_min_price"]) - cur_price,
            "best_store": str(r["best_store"]),
            "value_score": float(r["value_score"]) if pd.notna(r.get("value_score")) else None,
            "fps_1440p": int(r["fps_1440p"]) if pd.notna(r.get("fps_1440p")) else None,
        }

    # 1. 優先找一張跨陣營（NVIDIA <-> AMD）高超值競品
    cross = pool[pool["vendor"] != cur_vendor]
    if not cross.empty:
        top_cross = cross.iloc[0]
        picked.append(_pack(top_cross))
        seen_chips.add(str(top_cross["chip"]))

    # 2. 補齊全價位帶超值分數最高（或比本卡更超值）的同/異晶片替代卡
    for _, r in pool.iterrows():
        if len(picked) >= max_n:
            break
        if str(r["sku_key"]) in {p["sku_key"] for p in picked}:
            continue
        if str(r["chip"]) in seen_chips and len(pool) > 3:
            continue
        if float(r.get("value_score") or 0.0) >= cur_score or int(r["today_min_price"]) < cur_price:
            picked.append(_pack(r))
            seen_chips.add(str(r["chip"]))

    # 若還不滿 max_n，放寬條件補一張最超值對照
    if not picked and not pool.empty:
        picked.append(_pack(pool.iloc[0]))

    return picked[:max_n]


def build_rule_based_verdict(
    sku_row: pd.Series,
    alternatives: list[dict],
    use_case: str = "2K 遊戲",
    urgency: str = "不急可等",
    fallback_note: str = "",
    ml_pred: Optional[dict] = None,
) -> dict:
    """本地量化＋機器學習評斷引擎（無 API Key 或 API 暫時無法連線時自動啟用，格式與 Gemini 回傳完全一致）。"""
    pdr = float(sku_row["pdr_pct"]) if pd.notna(sku_row.get("pdr_pct")) else 0.0
    pct_120d = float(sku_row.get("price_percentile_120d") or 50.0)
    v_score = float(sku_row.get("value_score") or 65.0)
    vram = int(sku_row["vram_gb"]) if pd.notna(sku_row.get("vram_gb")) else 8
    peer_rank = int(sku_row.get("peer_rank") or 1)
    peer_count = max(1, int(sku_row.get("peer_count") or 1))
    price = int(sku_row["today_min_price"])
    diff_low = int(sku_row.get("diff_from_hist_low") or 0)

    # 計算綜合推薦分（基準 6.8，依價格位階、超值分、顯存與用途加減分）
    score = 6.8
    if pdr <= -5.0:
        score += 1.6
    elif pdr <= -2.0:
        score += 0.8
    elif pdr >= 5.0:
        score -= 1.6
    elif pdr >= 2.5:
        score -= 0.7

    if pct_120d <= 20:
        score += 0.8
    elif pct_120d >= 80:
        score -= 0.8

    if v_score >= 85:
        score += 0.8
    elif v_score < 60:
        score -= 0.6

    pros: list[str] = []
    cons: list[str] = []

    if diff_low <= 300:
        pros.append(f"目前 NT$ {price:,} 幾乎貼近 120 天史低價（差額僅 +NT$ {max(0, diff_low):,}），沒有買在高點。")
    elif pdr < 0:
        pros.append(f"報價低於近 60 天均價 {abs(pdr):.1f}%，相較近期行情省下約 NT$ {abs(int(sku_row.get('price_diff_twd') or 0)):,}。")
    else:
        pros.append(f"同級 {sku_row.get('peer_group', sku_row['chip'])} 中性價比排第 {peer_rank}/{peer_count} 名（超值分數 {v_score:.0f}/100）。")

    if vram >= 16:
        pros.append(f"配備 {vram}GB 大顯存，應對 2K/4K 3A 大作、未來 GTA 6 或本地 AI 模型都相當充裕。")
    elif str(sku_row.get("vendor")) == "NVIDIA":
        pros.append("支援 NVIDIA DLSS 4 多畫格生成與獨佔 DLSS 5 神經渲染，光追與生態支援完整。")
    else:
        pros.append("具備 AMD FSR 4 AI 超解析與高傳統光柵性價比，同預算效能競爭力強。")

    # 用途適配檢查
    if use_case == "4K 遊戲" and (pd.isna(sku_row.get("fps_4k")) or int(sku_row["fps_4k"]) < 65):
        score -= 1.2
        cons.append(f"你的目標是 4K 遊戲，但此晶片原生 4K 預估僅約 {int(sku_row.get('fps_4k') or 40)} FPS，較吃力。")
    elif use_case == "本地 AI" and vram < 16:
        score -= 1.5
        cons.append(f"本地 AI（LLM / ComfyUI）高度吃重顯存，{vram}GB 容量容易受限，建議優先看 16GB 以上版本。")
    elif use_case == "2K 遊戲" and vram <= 8:
        score -= 0.8
        cons.append("8GB 顯存在 2K 高畫質新世代 3A（含 GTA 6 推估）較容易爆顯存，建議視情況調降材質或直上 16GB。")

    if pdr >= 5.0:
        cons.append(f"近期價格偏高（比 60 日均價貴 {pdr:+.1f}%），現在下手容易多花溢價。")
    elif peer_rank > max(2, peer_count // 2):
        cons.append(f"屬偏高價散熱／超頻版本（同級第 {peer_rank}/{peer_count} 名），若不在意特定外觀，同晶片有更省錢的入門版。")

    # 整合機器學習 14 天降價機率預測
    if ml_pred:
        ml_level = str(ml_pred.get("risk_level") or "")
        ml_prob = float(ml_pred.get("drop_prob_pct") or 0.0)
        ml_ratio = float(ml_pred.get("relative_risk_ratio") or 1.0)
        ml_est = int(ml_pred.get("est_drop_twd") or 500)
        ml_days = int(ml_pred.get("horizon_days") or 14)
        if ml_level == "高":
            score -= 0.8 if urgency == "不急可等" else 0.3
            cons.insert(
                0,
                f"ML 預測未來 {ml_days} 天降價機率 {ml_prob:.1f}%（全場中位數 {ml_ratio:.1f} 倍，若回落估省 ~NT$ {ml_est:,}）。",
            )
        elif ml_level == "低":
            score += 0.3
            if diff_low > 300 and pdr >= 0:
                pros[0] = f"ML 預測未來 {ml_days} 天降價機率僅 {ml_prob:.1f}%（近期抗跌、再跌空間有限）。"

    if not cons:
        cons.append("目前市場處於平盤區間而非大促銷低谷，若不急著裝機可搭配電商活動再省一筆。")

    if urgency == "急著裝機" and pdr < 5.0:
        score += 0.4

    score = round(max(2.0, min(9.8, score)), 1)
    if score >= 8.0:
        verdict = "值得直接入手"
        one_liner = f"以「{use_case}／{urgency}」來看價位與規格都在甜蜜點，可直接至 {sku_row['best_store']} 下手。"
    elif score >= 6.4:
        verdict = "可買，但建議比對替代卡"
        one_liner = f"行情合理沒買貴；若符合「{use_case}」需求可直接買，不急也可參考下方同價位競品。"
    else:
        verdict = "建議緩買或換更適合型號"
        one_liner = f"以「{use_case}」需求評估目前不夠划算（溢價或規格偏吃緊），建議先觀望或改選替代卡。"

    if alternatives:
        alt = alternatives[0]
        diff_a = alt["price_diff_vs_cur"]
        diff_str = f"省 NT$ {abs(diff_a):,}" if diff_a < 0 else (f"多加 NT$ {diff_a:,}" if diff_a > 0 else "同價位")
        alt_tip = (
            f"對照推薦：{alt['display_name']}（{alt['best_store']} NT$ {alt['today_min_price']:,}，{diff_str}，"
            f"超值分 {alt['value_score']:.0f}/100）"
        )
    else:
        alt_tip = "目前同價位帶無明顯更划算的現貨替代型號。"

    return {
        "score": score,
        "verdict": verdict,
        "one_liner": one_liner,
        "pros": pros[:2],
        "cons": cons[:2],
        "alternative_tip": alt_tip,
        "source": "rule_fallback",
        "has_ml": bool(ml_pred),
        "note": fallback_note,
    }


def _extract_json_object(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            return json.loads(m.group(0))
        raise


def ask_gemini_verdict(
    sku_row: pd.Series,
    alternatives: list[dict],
    use_case: str = "2K 遊戲",
    urgency: str = "不急可等",
    api_key: str = "",
    model: str = DEFAULT_GEMINI_MODEL,
    timeout: int = 18,
    ml_pred: Optional[dict] = None,
) -> dict:
    """呼叫 Google Gemini API 產生結構化台灣顯卡買手點評；無 Key 或失敗時自動降級為本地 ML＋規則引擎。"""
    key = (api_key or "").strip().strip('"').strip("'")
    if not key:
        return build_rule_based_verdict(
            sku_row,
            alternatives,
            use_case=use_case,
            urgency=urgency,
            fallback_note="未設定 GEMINI_API_KEY，目前以內建 ML 降價模型＋量化買手引擎即時運算。" if ml_pred else "未設定 GEMINI_API_KEY，目前以內建量化買手規則引擎即時運算。",
            ml_pred=ml_pred,
        )

    facts = {
        "card_name": str(sku_row["display_name"]),
        "vendor": str(sku_row.get("vendor") or ""),
        "chip": str(sku_row["chip"]),
        "peer_group": str(sku_row.get("peer_group") or sku_row["chip"]),
        "vram_gb": int(sku_row["vram_gb"]) if pd.notna(sku_row.get("vram_gb")) else None,
        "today_min_price_twd": int(sku_row["today_min_price"]),
        "best_store": str(sku_row["best_store"]),
        "ma60_price_twd": float(sku_row["ma60_price"]),
        "pdr_pct_vs_60d_ma": float(sku_row["pdr_pct"]) if pd.notna(sku_row.get("pdr_pct")) else None,
        "hist_low_120d_twd": int(sku_row.get("hist_low_price") or sku_row["today_min_price"]),
        "hist_high_120d_twd": int(sku_row.get("hist_high_price") or sku_row["today_min_price"]),
        "price_percentile_120d": float(sku_row.get("price_percentile_120d") or 0.0),
        "value_score_0_to_100": float(sku_row["value_score"]) if pd.notna(sku_row.get("value_score")) else None,
        "peer_rank": f"{int(sku_row.get('peer_rank') or 0)}/{int(sku_row.get('peer_count') or 0)}",
        "length_cm": float(sku_row["length_cm"]) if pd.notna(sku_row.get("length_cm")) else None,
        "cooling_type": str(sku_row.get("cooling_type") or ""),
        "warranty_years": int(sku_row["warranty_years"]) if pd.notna(sku_row.get("warranty_years")) else None,
        "recommended_psu_w": int(sku_row.get("recommended_psu_w") or 650),
        "power_connector": str(sku_row.get("power_connector") or ""),
        "est_fps": {
            "1080p": int(sku_row["fps_1080p"]) if pd.notna(sku_row.get("fps_1080p")) else None,
            "2k": int(sku_row["fps_1440p"]) if pd.notna(sku_row.get("fps_1440p")) else None,
            "4k": int(sku_row["fps_4k"]) if pd.notna(sku_row.get("fps_4k")) else None,
        },
        "gta6_est_2k_native_and_fg": (
            f"原生~{int(sku_row['gta6_native_1440p'])} / 開{sku_row.get('gta6_upscaler', 'DLSS 4')}~{int(sku_row['gta6_fg_1440p'])}"
            + (f" / 開DLSS 5神經渲染~{int(sku_row['gta6_dlss5_1440p'])}" if pd.notna(sku_row.get("gta6_dlss5_1440p")) else "")
            + " FPS"
            if pd.notna(sku_row.get("gta6_native_1440p"))
            else None
        ),
        "user_context": {"use_case": use_case, "urgency": urgency},
        "ml_14d_drop_forecast": (
            {
                "drop_prob_pct": ml_pred.get("drop_prob_pct"),
                "risk_level": ml_pred.get("risk_level"),
                "relative_risk_ratio": ml_pred.get("relative_risk_ratio"),
                "est_drop_twd_if_drops": ml_pred.get("est_drop_twd"),
                "key_driver": ml_pred.get("driver"),
            }
            if ml_pred
            else None
        ),
        "real_same_budget_alternatives": alternatives,
    }

    prompt = (
        "你是台灣資深 PC DIY 硬體買手顧問（熟悉原價屋、欣亞數位、PChome 24h 行情）。\n"
        "請**嚴格根據以下今日真實 JSON 數據**，用繁體中文（台灣慣用語，簡短犀利不廢話）判斷這張顯卡對該使用者是否值得購買。\n"
        "絕對不可捏造未提供的價格或型號；替代卡只能從 real_same_budget_alternatives 中挑選。\n\n"
        f"真實數據：\n{json.dumps(facts, ensure_ascii=False)}\n\n"
        "請直接回傳一個 JSON 物件（不要多餘文字），鍵名必須完全為：\n"
        '- "score": 數字 1.0~10.0（小數點 1 位，代表對此使用者的推薦指數）\n'
        '- "verdict": 字串，三選一：「值得直接入手」、「可買，但有更香選擇」、「建議緩買或換卡」\n'
        '- "one_liner": 字串（35 字以內的一句話精準結論）\n'
        '- "pros": 陣列，剛好 2 條簡短值得買理由（每條 35 字內，需帶具體數字）\n'
        '- "cons": 陣列，1~2 條下手前要注意的風險或短板（每條 35 字內）\n'
        '- "alternative_tip": 字串（45 字內，從 real_same_budget_alternatives 挑最值得對比的一張卡並說明價差；若無則說明本卡已屬同價位首選）\n'
    )

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }
    # 使用官方建議的 x-goog-api-key Header 傳遞金鑰，避免出現在任何 URL 或錯誤訊息中
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}

    # 自動依序嘗試首選模型、備援模型；若遇 404/429 自動向 Google ListModels 探索可用最新模型
    candidate_models: list[str] = []
    for m in (model, *FALLBACK_GEMINI_MODELS):
        m_clean = str(m or "").strip()
        if m_clean and m_clean not in candidate_models:
            candidate_models.append(m_clean)

    err_trace: list[str] = []
    tried: set[str] = set()
    discovered_added = False
    idx = 0
    while idx < len(candidate_models):
        cand_model = candidate_models[idx]
        idx += 1
        if cand_model in tried:
            continue
        tried.add(cand_model)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_model}:generateContent"
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=timeout)
            status_code = int(getattr(resp, "status_code", 200))
            if status_code >= 400:
                err_hint = ""
                try:
                    err_obj = resp.json().get("error", {})
                    raw_msg = str(err_obj.get("message") or "").strip()
                    if "API key" in raw_msg or "API_KEY" in raw_msg:
                        err_hint = "金鑰無效"
                    elif status_code == 429:
                        err_hint = "額度滿"
                    elif status_code == 404:
                        err_hint = "無此模型"
                    elif status_code == 403:
                        err_hint = "權限不足"
                except Exception:
                    pass
                err_trace.append(f"{cand_model}:{status_code}" + (f"({err_hint})" if err_hint else ""))
                if status_code in (404, 429, 503):
                    if not discovered_added:
                        discovered_added = True
                        for dm in _discover_gemini_models(key, timeout=min(8, timeout)):
                            if dm not in tried and dm not in candidate_models and len(candidate_models) < 8:
                                candidate_models.append(dm)
                    continue
                break

            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            raw_text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
            if not raw_text.strip():
                raw_text = str(parts[-1].get("text") or "")
            parsed = _extract_json_object(raw_text)

            score_val = round(max(1.0, min(10.0, float(parsed.get("score", 7.0)))), 1)
            pros = [str(x).strip() for x in (parsed.get("pros") or []) if str(x).strip()][:2]
            cons = [str(x).strip() for x in (parsed.get("cons") or []) if str(x).strip()][:2]
            if not pros or not cons:
                raise ValueError("AI 回傳欄位不完整")

            return {
                "score": score_val,
                "verdict": str(parsed.get("verdict") or "可買，但有更香選擇").strip(),
                "one_liner": str(parsed.get("one_liner") or "").strip(),
                "pros": pros,
                "cons": cons,
                "alternative_tip": str(parsed.get("alternative_tip") or "").strip(),
                "source": f"gemini:{cand_model}",
                "has_ml": bool(ml_pred),
                "note": "",
            }
        except Exception as exc:
            err_trace.append(f"{cand_model}:{type(exc).__name__}")
            continue

    last_err_summary = " / ".join(err_trace[:4]) or "UnknownError"
    return build_rule_based_verdict(
        sku_row,
        alternatives,
        use_case=use_case,
        urgency=urgency,
        fallback_note=f"Gemini API 暫時無法回應（已自動切換內建 ML＋規則引擎：{last_err_summary}）",
        ml_pred=ml_pred,
    )
