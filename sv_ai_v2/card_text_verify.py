# -*- coding: utf-8 -*-
"""Step82：cards.json 卡文與官網中/日文原文比對驗證。

Nai 指示：爬下來的資料不能只看 cards.json 自我感覺良好，
必須與官網給定的中/日文描述文本逐項比對、確認無誤，
之後人工編寫牌效（Step81）才有可信的原文依據。

本模組做三層比對，全部只讀、不修改 cards.json：

1. 官網原文重抓：以 Playwright 分別建立 cht / ja 語言
   context，請求既有定版端點 /web/CardList/cardList，
   保留 common/evo 的**原始** skill_text（含 <color=...>
   標籤，未清理），與本機 cards.json 逐卡逐欄比對：
   卡名（中/日）、費用、攻防、進化攻防、類型、職業、
   卡包、衍生物/輪替旗標、skill_text、evo_skill_text。
2. 標籤清理正確性：本機存的文字應等於
   clean_skill_text(官網原文)；另獨立檢查清理不丟字——
   <color=Keyword> 內的關鍵字文字、【】標記、數字多重集
   在清理前後必須保留，本機文字不得殘留已知標籤或
   HTML entity，未知標籤明示警告不靜默吞掉。
3. 中日交叉核對：日文版卡文存在性（本體/進化有無文字）
   應與中文版一致，數字與【】標記數不一致列警告供人工
   複核（翻譯可能改寫數字寫法，故只警告不判錯）；語言
   健全性檢查（ja 應含假名、cht 不應假名佔多數），避免
   locale 失效抓到錯語言還宣稱驗證通過。

可選 --detail-sample N：再抽樣開啟官網卡片詳情頁
（使用者實際看到的頁面），以既有 parse_card_detail_html
解析後與 cards.json 比對，作為 API 之外的第二來源抽查。

誠實邊界：比對證明的是「本機資料 = 官網 API/詳情頁
當下回傳的文字、且標籤清理未遺失內容」；官網文字本身
的正確性與牌效語意理解不在本工具範圍，後者靠 Step81
逐張人工編寫。抓取不完整（分頁失敗/達頁數上限仍滿頁）
一律判失敗，不拿部分資料假裝全量驗證。

用法（於 sv_ai_v2 目錄）：
    python card_text_verify.py                 # 全量中+日比對
    python card_text_verify.py --sample 100    # 決定性抽樣 100 張
    python card_text_verify.py --detail-sample 10 --save-official
    python card_text_verify.py --offline-cht data/official_cht.json \
        --offline-ja data/official_ja.json     # 用先前快照離線重跑

亦可經 main.py --mode verify-cards 呼叫（打包版入口）。
報告寫入 data/card_text_verify_report.txt；有錯誤回傳
exit code 1（警告不擋，但會列出供人工複核）。
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime

from config import DATA_DIR
from module_1_database import (
    CARD_LIST_API_PAGE_SIZE, CRAWL_DETAIL_DELAY_SEC,
    CRAWL_MAX_RETRIES, CRAWL_PAGE_DELAY_SEC,
    DEFAULT_CRAWL_MAX_PAGES, WB_TYPE_MAP, api_page_offsets,
    assess_card_items_language, build_card_detail_url,
    build_card_list_api_url, build_card_list_url, clean_skill_text,
    establish_language_context, new_language_context,
    parse_card_detail_html, should_continue_api_pagination)

_HERE = os.path.dirname(os.path.abspath(__file__))
CARDS_PATH = os.path.join(DATA_DIR, "cards.json")
REPORT_PATH = os.path.join(DATA_DIR, "card_text_verify_report.txt")
OFFICIAL_SNAPSHOT_PATHS = {
    "cht": os.path.join(DATA_DIR, "official_cht.json"),
    "ja": os.path.join(DATA_DIR, "official_ja.json"),
}
# 日文站無語言前綴（build_meta Step12 實測：直接請求預設回日文）
JA_LIST_URL = ("https://shadowverse-wb.com/deck/cardslist/"
               "?page=1&class=0,1,2,3,4,5,6,7"
               "&cost=0,1,2,3,4,5,6,7,8,9,10")
_LANG_CONFIG = {
    "cht": {"locale": "zh-TW", "accept": "zh-TW,zh;q=0.9",
            "label": "中文(cht)"},
    "ja": {"locale": "ja-JP", "accept": "ja-JP,ja;q=0.9",
           "label": "日文(ja)"},
}

_KNOWN_TAG_RE = re.compile(
    r"</?(?:color|b|i|u|s|strong|em|span|font|a|small|sup|sub|"
    r"ruby|rt|rp|br|p|div|li|tr)(?:[\s=][^>]*)?/?>",
    re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_COLOR_CONTENT_RE = re.compile(
    r"<color(?:=[^>]*)?>(.*?)</color>", re.IGNORECASE | re.DOTALL)
_ENTITY_RE = re.compile(r"&(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);")
_KANA_RE = re.compile(r"[぀-ゟ゠-ヿ]")
_CJK_RE = re.compile(r"[一-鿿]")
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


# ------------------------------------------------------------------
# 官網原文抽取（純函式，保留未清理 skill_text）
# ------------------------------------------------------------------

def extract_official_raw(payload) -> dict:
    """CardList API 封包 → {card_id: {"common":..., "evo":...}}。

    與 module_1_database._extract_wb_card_items 不同：此處
    原樣保留 common/evo dict（含 <color> 標籤的原始
    skill_text），比對工具需要原文才能驗證標籤清理。
    outer key 與 common.card_id 不一致時以 key 為準並在
    common 副本標 _key_mismatch，不靜默覆寫其他卡。
    """
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    details = None
    if isinstance(data, dict) and isinstance(
            data.get("card_details"), dict):
        details = data["card_details"]
    elif isinstance(payload.get("card_details"), dict):
        details = payload["card_details"]
    if not details:
        return {}
    result = {}
    for key, detail in details.items():
        if not isinstance(detail, dict):
            continue
        common = detail.get("common")
        if not isinstance(common, dict):
            continue
        key_id = str(key or "").strip()
        common_id = str(common.get("card_id") or "").strip()
        cid = key_id or common_id
        if not cid:
            continue
        common = dict(common)
        if key_id and common_id and key_id != common_id:
            common["_key_mismatch"] = common_id
        evo = detail.get("evo")
        result[cid] = {
            "common": common,
            "evo": dict(evo) if isinstance(evo, dict) else {},
        }
    return result


def merge_official_pages(payloads) -> dict:
    """多頁封包合併（純函式）：同 id 後頁不覆寫先頁，
    重複 id 記錄於 _duplicate_ids 供報告明示。"""
    merged = {}
    duplicates = []
    for payload in payloads or []:
        for cid, entry in extract_official_raw(payload).items():
            if cid in merged:
                duplicates.append(cid)
                continue
            merged[cid] = entry
    if duplicates:
        merged["_duplicate_ids"] = sorted(set(duplicates))
    return merged


def _official_cards(official) -> dict:
    """去掉 meta 鍵（_duplicate_ids 等）的官網卡片 dict。"""
    return {cid: entry for cid, entry in (official or {}).items()
            if not cid.startswith("_") and isinstance(entry, dict)}


# ------------------------------------------------------------------
# 文字正規化與標籤清理檢查（純函式）
# ------------------------------------------------------------------

def normalize_for_compare(text) -> str:
    """比對正規化（純函式）：清理標籤後把所有空白（含換行）
    壓成單一空格。只用於判定「僅排版差異」，實質差異仍以
    clean_skill_text 後的精確比對為準。"""
    return re.sub(r"\s+", " ", clean_skill_text(text)).strip()


def extract_numbers(text) -> list:
    """抽出文字中的數字多重集（純函式，全形轉半形）。"""
    normalized = str(text or "").translate(_FULLWIDTH_DIGITS)
    return sorted(re.findall(r"\d+", normalized),
                  key=lambda s: (len(s), s))


def _bracket_markers(text) -> list:
    return re.findall(r"【[^】]*】", str(text or ""))


def text_diff_snippet(local: str, official: str, width: int = 40) -> str:
    """第一處差異前後文（純函式），供報告定位不貼整段卡文。"""
    local = str(local or "")
    official = str(official or "")
    idx = 0
    limit = min(len(local), len(official))
    while idx < limit and local[idx] == official[idx]:
        idx += 1
    start = max(0, idx - width // 2)
    return (f"第{idx}字起 本機=「{local[start:idx + width]}」 "
            f"官網=「{official[start:idx + width]}」")


def check_tag_cleaning(raw_text, local_text) -> list:
    """驗證標籤清理不丟內容（純函式）。

    回傳 issue dict 清單（severity/code/message），不含
    card_id/field（由呼叫端補）。檢查：
    - clean_skill_text(原文) 與本機文字精確一致；僅空白/
      換行差異降為警告，實質差異為錯誤。
    - <color=Keyword> 內文字清理後必須保留（關鍵字不丟）。
    - 【】標記與數字多重集清理前後一致。
    - 本機文字殘留已知標籤 / HTML entity 為錯誤。
    - 原文含未知標籤（清理刻意保留）列警告人工確認。
    """
    issues = []
    raw = "" if raw_text is None else str(raw_text)
    local = "" if local_text is None else str(local_text)
    cleaned = clean_skill_text(raw)
    if cleaned != local:
        if normalize_for_compare(raw) == normalize_for_compare(local):
            issues.append({
                "severity": "warning", "code": "text_format_only",
                "message": "與官網原文僅空白/換行排版差異"})
        else:
            issues.append({
                "severity": "error", "code": "text_mismatch",
                "message": "本機文字與官網原文清理後不一致："
                           + text_diff_snippet(local, cleaned)})
    for content in _COLOR_CONTENT_RE.findall(raw):
        keyword = clean_skill_text(content)
        if keyword and keyword not in cleaned:
            issues.append({
                "severity": "error", "code": "keyword_lost",
                "message": f"<color> 關鍵字「{keyword}」清理後遺失"})
    if _bracket_markers(cleaned) != _bracket_markers(local):
        issues.append({
            "severity": "error", "code": "marker_mismatch",
            "message": "【】標記與官網原文不一致："
                       f"本機{_bracket_markers(local)} "
                       f"官網{_bracket_markers(cleaned)}"})
    if extract_numbers(cleaned) != extract_numbers(local):
        issues.append({
            "severity": "error", "code": "number_mismatch",
            "message": "數字與官網原文不一致："
                       f"本機{extract_numbers(local)} "
                       f"官網{extract_numbers(cleaned)}"})
    residue = _KNOWN_TAG_RE.findall(local)
    if residue:
        issues.append({
            "severity": "error", "code": "tag_residue",
            "message": f"本機文字殘留排版標籤：{residue[:5]}"})
    entities = _ENTITY_RE.findall(local)
    if entities:
        issues.append({
            "severity": "error", "code": "entity_residue",
            "message": f"本機文字殘留 HTML entity：{entities[:5]}"})
    unknown = [tag for tag in _ANY_TAG_RE.findall(raw)
               if not _KNOWN_TAG_RE.fullmatch(tag)]
    if unknown:
        issues.append({
            "severity": "warning", "code": "unknown_tag",
            "message": "官網原文含未知標籤（清理保留原文）："
                       f"{sorted(set(unknown))[:5]}"})
    return issues


def language_sanity(official, lang: str) -> list:
    """語言健全性（純函式）：確認抓到的真是該語言版本。

    ja：卡名+卡文應普遍含假名，幾乎無假名代表 locale
    失效抓到中文版，判錯誤（不宣稱日文驗證通過）。
    cht：假名佔比異常高代表抓到日文版，判錯誤。
    樣本太少（<5 張有文字）只警告無法判定。
    """
    cards = _official_cards(official)
    texts = []
    for entry in cards.values():
        common = entry.get("common") or {}
        texts.append(str(common.get("name") or ""))
        texts.append(clean_skill_text(common.get("skill_text")))
    joined = "".join(texts)
    kana = len(_KANA_RE.findall(joined))
    cjk = len(_CJK_RE.findall(joined))
    label = _LANG_CONFIG.get(lang, {}).get("label", lang)
    if len(cards) < 5 or (kana + cjk) == 0:
        return [{"severity": "warning", "code": "lang_unverified",
                 "card_id": None, "field": None,
                 "message": f"{label} 樣本不足，無法判定語言正確性"
                            f"（{len(cards)} 張）"}]
    kana_ratio = kana / (kana + cjk)
    if lang == "ja" and kana_ratio < 0.05:
        return [{"severity": "error", "code": "lang_mismatch",
                 "card_id": None, "field": None,
                 "message": f"宣稱日文版但假名佔比僅 "
                            f"{kana_ratio:.1%}，疑似 locale 失效"
                            "抓到中文版，日文比對不成立"}]
    if lang == "cht" and kana_ratio > 0.20:
        return [{"severity": "error", "code": "lang_mismatch",
                 "card_id": None, "field": None,
                 "message": f"宣稱中文版但假名佔比達 "
                            f"{kana_ratio:.1%}，疑似抓到日文版，"
                            "中文比對不成立"}]
    return []


# ------------------------------------------------------------------
# 抽樣與逐卡比對（純函式）
# ------------------------------------------------------------------

def select_sample(local_cards: dict, sample: int = 0,
                  seed: int = 82) -> list:
    """決定性抽樣（純函式）：sample<=0 或 >=總數回全量。

    排序鍵為 sha256(seed:card_id)，同 seed 結果可重現；
    本機已標 missing_fields/field_conflicts 的可疑卡強制
    納入（抽樣不能剛好跳過已知問題卡），其餘依雜湊序補滿。
    """
    ids = sorted(str(cid) for cid in (local_cards or {}))
    if sample is None or int(sample) <= 0 or int(sample) >= len(ids):
        return ids

    def suspect(cid):
        card = _local_card(local_cards, cid) or {}
        return bool(card.get("missing_fields")
                    or card.get("field_conflicts"))

    forced = [cid for cid in ids if suspect(cid)]
    rest = [cid for cid in ids if cid not in set(forced)]
    rest.sort(key=lambda cid: hashlib.sha256(
        f"{seed}:{cid}".encode("utf-8")).hexdigest())
    chosen = forced + rest[:max(0, int(sample) - len(forced))]
    return sorted(chosen)


def _local_card(local_cards: dict, cid: str):
    card = (local_cards or {}).get(cid)
    if card is None and str(cid).isdigit():
        card = (local_cards or {}).get(int(cid))
    return card if isinstance(card, dict) else None


def _snippet(value, limit: int = 80) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\n", "⏎")
    return text if len(text) <= limit else text[:limit] + "…"


# 本機欄位 -> (官網來源 common/evo, 官網欄位)
_NUMERIC_FIELDS = (
    ("cost", "common", "cost"),
    ("atk", "common", "atk"),
    ("hp", "common", "life"),
    ("class_id", "common", "class"),
    ("deck_enabled_num", "common", "deck_enabled_num"),
    ("evo_atk", "evo", "atk"),
    ("evo_life", "evo", "life"),
)
_BOOL_FIELDS = (
    ("is_token", "common", "is_token"),
    ("is_include_rotation", "common", "is_include_rotation"),
)


def _as_int(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else None


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in (
            "true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    return None


def compare_cards(local_cards, official_cht, official_ja=None,
                  sample: int = 0, seed: int = 82) -> dict:
    """本機 cards.json vs 官網原文逐卡比對（純函式）。

    official_cht/official_ja 為 extract_official_raw 形狀
    {card_id: {common, evo}}（原文未清理）。回傳結果 dict：
    ok（無 error）、checked_ids、errors、warnings、counts。
    全量模式另查存在性：官網有而本機缺 = error（爬蟲漏抓）；
    本機有而官網無 = warning（可能已下架/種子卡，人工確認）。
    抽樣模式只比抽中卡，不宣稱存在性全量通過。
    """
    local_cards = local_cards or {}
    cht = _official_cards(official_cht)
    ja = _official_cards(official_ja) if official_ja else {}
    errors, warnings = [], []

    def add(severity, code, cid, field, message, name=""):
        issue = {"severity": severity, "code": code,
                 "card_id": cid, "name": name, "field": field,
                 "message": message}
        (errors if severity == "error" else warnings).append(issue)

    for lang, official in (("cht", official_cht),
                           ("ja", official_ja)):
        if not official:
            continue
        for issue in language_sanity(official, lang):
            add(issue["severity"], issue["code"], None, None,
                issue["message"])
        for cid in (official.get("_duplicate_ids") or []):
            add("warning", "official_duplicate", cid, None,
                "官網分頁重複回傳同一 card_id（已取第一筆）")

    checked_ids = select_sample(local_cards, sample=sample, seed=seed)
    full = len(checked_ids) >= len(local_cards)
    name_ja_missing = 0

    for cid in checked_ids:
        card = _local_card(local_cards, cid)
        if card is None:
            add("error", "local_unreadable", cid, None,
                "本機 cards.json 該筆不是 dict")
            continue
        name = str(card.get("name") or "")
        entry = cht.get(cid)
        if entry is None:
            add("warning", "local_not_on_official", cid, None,
                "本機有此卡但官網中文版查無（已下架/種子卡/"
                "爬蟲錯位，人工確認）", name)
            continue
        common = entry.get("common") or {}
        evo = entry.get("evo") or {}
        if common.get("_key_mismatch"):
            add("error", "official_id_mismatch", cid, "card_id",
                "官網 outer key 與 common.card_id 不一致"
                f"（{common['_key_mismatch']}）", name)
        if card.get("missing_fields"):
            add("error", "local_missing_fields", cid, None,
                f"本機標記缺漏欄位 {card['missing_fields']}"
                "（佔位值不可信，需重爬）", name)
        if card.get("field_conflicts"):
            add("warning", "local_field_conflicts", cid, None,
                f"本機標記欄位衝突 {card['field_conflicts']}",
                name)

        official_name = str(common.get("name") or "").strip()
        if name.strip() != official_name:
            add("error", "name_mismatch", cid, "name",
                f"卡名不一致：本機「{_snippet(name)}」"
                f"官網「{_snippet(official_name)}」", name)

        for local_field, source, official_field in _NUMERIC_FIELDS:
            official_value = _as_int(
                (common if source == "common" else evo).get(
                    official_field))
            if official_value is None:
                continue
            if local_field not in card:
                if source == "evo":
                    continue  # evo 身材本機可不存（Step74D）
                add("error", "field_missing_local", cid, local_field,
                    f"本機缺 {local_field}，官網={official_value}",
                    name)
                continue
            local_value = _as_int(card.get(local_field))
            if local_value != official_value:
                add("error", "field_mismatch", cid, local_field,
                    f"{local_field} 不一致："
                    f"本機={card.get(local_field)} "
                    f"官網={official_value}", name)
        for local_field, _source, official_field in _BOOL_FIELDS:
            official_value = _as_bool(common.get(official_field))
            if official_value is None or local_field not in card:
                continue
            if _as_bool(card.get(local_field)) != official_value:
                add("error", "field_mismatch", cid, local_field,
                    f"{local_field} 不一致："
                    f"本機={card.get(local_field)} "
                    f"官網={official_value}", name)
        official_type = WB_TYPE_MAP.get(_as_int(common.get("type")))
        if official_type and card.get("type") not in (
                None, official_type):
            add("error", "field_mismatch", cid, "type",
                f"type 不一致：本機={card.get('type')} "
                f"官網={official_type}（raw={common.get('type')}）",
                name)
        if common.get("card_set_id") is not None and \
                card.get("card_set_id") is not None and \
                str(card["card_set_id"]) != str(common["card_set_id"]):
            add("error", "field_mismatch", cid, "card_set_id",
                f"card_set_id 不一致：本機={card['card_set_id']} "
                f"官網={common['card_set_id']}", name)

        for field, raw in (("skill_text", common.get("skill_text")),
                           ("evo_skill_text", evo.get("skill_text"))):
            local_text = card.get(field) or ""
            for issue in check_tag_cleaning(raw, local_text):
                add(issue["severity"], issue["code"], cid, field,
                    issue["message"], name)
        raw_text = card.get("raw_text")
        if raw_text is not None and \
                clean_skill_text(raw_text) != clean_skill_text(
                    card.get("skill_text") or ""):
            add("warning", "local_raw_text_diff", cid, "raw_text",
                "本機 raw_text 與 skill_text 不一致"
                "（舊格式合併文殘留，人工編寫以 skill_text 為準）",
                name)

        if ja:
            ja_entry = ja.get(cid)
            if ja_entry is None:
                add("warning", "ja_missing_card", cid, None,
                    "官網日文版查無此卡（地區/版本差異，人工確認）",
                    name)
            else:
                ja_common = ja_entry.get("common") or {}
                ja_evo = ja_entry.get("evo") or {}
                ja_name = str(ja_common.get("name") or "").strip()
                local_ja = str(card.get("name_ja") or "").strip()
                if not local_ja:
                    name_ja_missing += 1
                elif ja_name and local_ja != ja_name:
                    add("error", "name_ja_mismatch", cid, "name_ja",
                        "日文卡名不一致："
                        f"本機「{_snippet(local_ja)}」"
                        f"官網「{_snippet(ja_name)}」", name)
                for field, cht_raw, ja_raw in (
                        ("skill_text", common.get("skill_text"),
                         ja_common.get("skill_text")),
                        ("evo_skill_text", evo.get("skill_text"),
                         ja_evo.get("skill_text"))):
                    cht_text = clean_skill_text(cht_raw)
                    ja_text = clean_skill_text(ja_raw)
                    if bool(cht_text) != bool(ja_text):
                        add("warning", "ja_text_presence_diff", cid,
                            field,
                            "中日版卡文存在性不一致："
                            f"中文{'有' if cht_text else '無'}文、"
                            f"日文{'有' if ja_text else '無'}文",
                            name)
                        continue
                    if not cht_text:
                        continue
                    if extract_numbers(cht_text) != \
                            extract_numbers(ja_text):
                        add("warning", "ja_number_diff", cid, field,
                            "中日版數字不一致（翻譯寫法可能不同，"
                            "人工複核）："
                            f"中文{extract_numbers(cht_text)} "
                            f"日文{extract_numbers(ja_text)}", name)
                    if len(_bracket_markers(cht_text)) != \
                            len(_bracket_markers(ja_text)):
                        add("warning", "ja_marker_diff", cid, field,
                            "中日版【】標記數不一致（人工複核）："
                            f"中文{len(_bracket_markers(cht_text))} "
                            f"日文{len(_bracket_markers(ja_text))}",
                            name)

    if full:
        local_ids = {str(cid) for cid in local_cards}
        for cid in sorted(set(cht) - local_ids):
            common = (cht[cid].get("common") or {})
            add("error", "official_not_in_local", cid, None,
                "官網中文版有此卡但本機 cards.json 缺漏"
                "（爬蟲漏抓，需重爬）",
                str(common.get("name") or ""))
    if name_ja_missing:
        add("warning", "name_ja_missing", None, "name_ja",
            f"{name_ja_missing} 張本機缺 name_ja（cht 爬蟲本來"
            "就不存日文名；日文名以本次官網日文版為準，"
            "人工編寫/變體對應請用快照或重跑 build-meta）")

    counts = Counter(issue["code"] for issue in errors + warnings)
    return {
        "ok": not errors,
        "full": full,
        "checked": len(checked_ids),
        "checked_ids": checked_ids,
        "total_local": len(local_cards),
        "total_official_cht": len(cht),
        "total_official_ja": len(ja),
        "errors": errors,
        "warnings": warnings,
        "counts": dict(sorted(counts.items())),
    }


def compare_detail_pages(local_cards, details, lang: str = "cht") -> dict:
    """詳情頁抽查比對（純函式）：details 為
    {card_id: parse_card_detail_html 回傳 raw dict}。

    cht：卡名/skill_text/evo_skill_text 與本機精確比對
    （清理後）。ja：日文卡名與本機 name_ja 比對（有存才比），
    卡文只查存在性（跨語言不做文字相等）。
    """
    errors, warnings = [], []

    def add(severity, code, cid, field, message, name=""):
        issue = {"severity": severity, "code": code,
                 "card_id": cid, "name": name, "field": field,
                 "message": message}
        (errors if severity == "error" else warnings).append(issue)

    for cid in sorted(details or {}):
        raw = details[cid] or {}
        card = _local_card(local_cards, cid) or {}
        name = str(card.get("name") or "")
        detail_name = str(raw.get("card_name") or raw.get("name")
                          or "").strip()
        if lang == "cht":
            if detail_name and name.strip() != detail_name:
                add("error", "detail_name_mismatch", cid, "name",
                    f"詳情頁卡名「{_snippet(detail_name)}」與本機"
                    f"「{_snippet(name)}」不一致", name)
            for field in ("skill_text", "evo_skill_text"):
                detail_text = clean_skill_text(
                    raw.get(field) or raw.get(
                        field.replace("_text", "_disc")))
                local_text = clean_skill_text(card.get(field) or "")
                if detail_text != local_text:
                    severity = "warning" if \
                        normalize_for_compare(detail_text) == \
                        normalize_for_compare(local_text) else "error"
                    add(severity, "detail_text_mismatch", cid, field,
                        "詳情頁卡文與本機不一致："
                        + text_diff_snippet(local_text, detail_text),
                        name)
        else:
            local_ja = str(card.get("name_ja") or "").strip()
            if local_ja and detail_name and local_ja != detail_name:
                add("error", "detail_name_ja_mismatch", cid, "name_ja",
                    f"日文詳情頁卡名「{_snippet(detail_name)}」與"
                    f"本機 name_ja「{_snippet(local_ja)}」不一致",
                    name)
            for field in ("skill_text", "evo_skill_text"):
                detail_text = clean_skill_text(
                    raw.get(field) or raw.get(
                        field.replace("_text", "_disc")))
                local_text = clean_skill_text(card.get(field) or "")
                if bool(detail_text) != bool(local_text):
                    add("warning", "detail_ja_presence_diff", cid,
                        field, "日文詳情頁與本機中文卡文存在性"
                        "不一致（人工複核）", name)
    return {"ok": not errors, "checked": len(details or {}),
            "errors": errors, "warnings": warnings}


# ------------------------------------------------------------------
# 官網抓取（Playwright；失敗明示，不回部分資料假裝完整）
# ------------------------------------------------------------------

def fetch_official(lang: str, max_pages: int = DEFAULT_CRAWL_MAX_PAGES,
                   page_delay: float = CRAWL_PAGE_DELAY_SEC,
                   log=print):
    """重抓官網某語言全卡池原文，回傳 (official, complete)。

    complete=False 表示達 max_pages 上限時最後一頁仍滿頁
    （可能還有更多卡），呼叫端必須判失敗或明示非全量。
    任何分頁請求/解析失敗直接 raise RuntimeError——比對
    工具寧可失敗，也不用殘缺資料宣稱驗證通過。
    """
    if lang not in _LANG_CONFIG:
        raise ValueError(f"不支援的語言：{lang}（cht/ja）")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "未安裝 playwright，無法重抓官網原文；請先 "
            "pip install -r requirements.txt 並執行 "
            "python -m playwright install chromium，"
            "或用 --offline-cht/--offline-ja 讀先前快照") from exc
    config = _LANG_CONFIG[lang]
    list_url = JA_LIST_URL if lang == "ja" else build_card_list_url(1)
    payloads = []
    complete = False
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:
            raise RuntimeError(
                f"無法啟動 Chromium（{type(exc).__name__}: {exc}）；"
                "請執行 python -m playwright install chromium"
            ) from exc
        try:
            # Step84：全域 Accept-Language + 等頁面自身
            # CardList 回應驗證語言後才直接請求分頁；舊版
            # goto+400ms 就打 API，語言 context 未建立時
            # cht 回預設日文，產生整批誤判（Nai 實機）。
            context = new_language_context(browser, lang)
            page = context.new_page()
            established = establish_language_context(
                page, list_url, lang, log=log)
            if established["assessment"] and \
                    not established["assessment"]["ok"]:
                raise RuntimeError(
                    f"{config['label']} 語言 context 建立失敗："
                    f"{established['error']}；比對中止，"
                    "不以錯語言資料產生誤判報告或快照，"
                    "請確認網路後重跑")
            offsets = api_page_offsets(max_pages)
            if established["ok"] and established["payload"]:
                # 頁面自身第一頁封包直接用作 offset=0
                payloads.append(established["payload"])
                count = len(extract_official_raw(
                    established["payload"]))
                log(f"[VerifyCards] {config['label']} offset=0 "
                    f"本頁 {count} 張（頁面自身回應，語言已驗證）")
                if not should_continue_api_pagination(
                        count, CARD_LIST_API_PAGE_SIZE):
                    complete = True
                    offsets = []
                else:
                    offsets = offsets[1:]
                    if page_delay > 0:
                        time.sleep(page_delay)
            elif not established["ok"]:
                log(f"[VerifyCards] {config['label']} 語言 "
                    f"context 未確認（{established['error']}），"
                    "逐頁語言驗證把關直接請求")
            for offset in offsets:
                url = build_card_list_api_url(offset)
                payload = None
                last_error = None
                for attempt in range(CRAWL_MAX_RETRIES + 1):
                    try:
                        resp = page.request.get(
                            url,
                            headers={"Referer": list_url,
                                     "Accept": "application/json",
                                     "Accept-Language":
                                         config["accept"]},
                            timeout=30000)
                        payload = json.loads(resp.text())
                        raw = extract_official_raw(payload)
                        if raw:
                            assessment = \
                                assess_card_items_language(
                                    raw, lang)
                            if assessment["ok"]:
                                break
                            last_error = (
                                f"語言錯誤：{assessment['reason']}")
                            payload = None
                            log(f"[VerifyCards] "
                                f"{config['label']} offset="
                                f"{offset} {last_error}，"
                                "重建語言 context 重試")
                            if attempt < CRAWL_MAX_RETRIES:
                                establish_language_context(
                                    page, list_url, lang, log=log)
                                continue
                            break
                        last_error = "封包無 card_details"
                        payload = None
                    except Exception as exc:  # 請求/JSON 解析失敗
                        last_error = f"{type(exc).__name__}: {exc}"
                        payload = None
                    if attempt < CRAWL_MAX_RETRIES:
                        time.sleep(1.0 + attempt)
                if payload is None:
                    raise RuntimeError(
                        f"{config['label']} API offset={offset} "
                        f"抓取失敗：{last_error}；比對中止，"
                        "不以部分資料宣稱驗證通過")
                payloads.append(payload)
                count = len(extract_official_raw(payload))
                log(f"[VerifyCards] {config['label']} offset="
                    f"{offset} 本頁 {count} 張")
                if not should_continue_api_pagination(
                        count, CARD_LIST_API_PAGE_SIZE):
                    complete = True
                    break
                if page_delay > 0:
                    time.sleep(page_delay)
        finally:
            browser.close()
    official = merge_official_pages(payloads)
    log(f"[VerifyCards] {config['label']} 共 "
        f"{len(_official_cards(official))} 張"
        f"（{'完整' if complete else '未確認完整：達頁數上限'}）")
    return official, complete


def fetch_detail_pages(card_ids, lang: str = "cht",
                       delay: float = CRAWL_DETAIL_DELAY_SEC,
                       log=print) -> dict:
    """抽樣開啟官網詳情頁並解析（第二來源抽查）。

    回傳 {card_id: parse_card_detail_html raw}；單張失敗
    明示 log 並略過（抽查性質，不整批失敗），呼叫端以
    實際取得張數報告覆蓋率，不假裝全查。
    """
    if lang not in _LANG_CONFIG:
        raise ValueError(f"不支援的語言：{lang}（cht/ja）")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "未安裝 playwright，無法開啟詳情頁抽查") from exc
    config = _LANG_CONFIG[lang]
    details = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            context = new_language_context(browser, lang)
            page = context.new_page()
            # Step84：先建立語言 context 再開詳情頁，避免
            # 第一張詳情頁在 cookie 未建立時回日文誤判
            list_url = JA_LIST_URL if lang == "ja" else \
                build_card_list_url(1)
            establish_language_context(page, list_url, lang,
                                       log=log)
            for cid in card_ids:
                url = build_card_detail_url(cid, lang=lang) \
                    if lang == "cht" else (
                        "https://shadowverse-wb.com/deck/"
                        f"cardslist/card/?card_id={cid}")
                try:
                    detail = None
                    for attempt in range(2):
                        page.goto(url, wait_until="networkidle",
                                  timeout=30000)
                        page.wait_for_timeout(300)
                        detail = parse_card_detail_html(
                            page.content(), cid)
                        assessment = \
                            assess_card_items_language(
                                [detail], lang)
                        if assessment["ok"]:
                            break
                        log(f"[VerifyCards] 詳情頁 {cid} "
                            f"語言錯誤（{assessment['reason']}）"
                            + ("，重建 context 重試"
                               if attempt == 0 else "，略過此張"))
                        detail = None
                        if attempt == 0:
                            establish_language_context(
                                page, list_url, lang, log=log)
                    if detail is not None:
                        details[str(cid)] = detail
                except Exception as exc:
                    log(f"[VerifyCards] 詳情頁 {cid} 失敗："
                        f"{type(exc).__name__}: {exc}（略過此張）")
                if delay > 0:
                    time.sleep(delay)
        finally:
            browser.close()
    return details


# ------------------------------------------------------------------
# 報告與執行入口
# ------------------------------------------------------------------

def _issue_line(issue) -> str:
    where = issue.get("card_id") or "-"
    if issue.get("name"):
        where += f" {issue['name']}"
    field = f" [{issue['field']}]" if issue.get("field") else ""
    return f"- ({issue['code']}) {where}{field}：{issue['message']}"


def format_report(result, detail_result=None, meta=None) -> str:
    """比對報告文字（純函式）。"""
    meta = meta or {}
    lines = [
        "sv_ai_v2 卡文比對驗證報告（Step82）",
        f"產生時間：{meta.get('generated_at', '-')}",
        f"本機 cards.json：{result['total_local']} 張"
        f"（{meta.get('cards_path', CARDS_PATH)}）",
        f"官網中文版：{result['total_official_cht']} 張"
        f"（來源 {meta.get('cht_source', '官網 API 重抓')}）",
    ]
    if result["total_official_ja"]:
        lines.append(
            f"官網日文版：{result['total_official_ja']} 張"
            f"（來源 {meta.get('ja_source', '官網 API 重抓')}）")
    lines.append(
        f"比對範圍：{'全量' if result['full'] else '抽樣'} "
        f"{result['checked']} 張"
        + ("" if result["full"] else
           f"（seed={meta.get('seed', 82)}，可疑卡強制納入；"
           "抽樣通過不代表全量無誤）"))
    if detail_result is not None:
        lines.append(
            f"詳情頁抽查：{detail_result['checked']} 張"
            f"（錯誤 {len(detail_result['errors'])}、"
            f"警告 {len(detail_result['warnings'])}）")
    verdict = "通過（無錯誤）" if result["ok"] and (
        detail_result is None or detail_result["ok"]) else "未通過"
    lines += [
        f"判定：{verdict}；錯誤 {len(result['errors'])}、"
        f"警告 {len(result['warnings'])}",
        "說明：本比對證明本機資料與官網當下回傳文字一致、"
        "標籤清理未遺失關鍵字/標記/數字；牌效語意仍須 "
        "Step81 逐張人工編寫，不由本工具判定。",
        "",
        "問題分類計數：",
    ]
    if result["counts"]:
        lines += [f"- {code}: {count}"
                  for code, count in result["counts"].items()]
    else:
        lines.append("- （無）")
    lines += ["", f"錯誤（{len(result['errors'])}）："]
    lines += [_issue_line(i) for i in result["errors"]] or ["- （無）"]
    lines += ["", f"警告（{len(result['warnings'])}）："]
    lines += [_issue_line(i) for i in result["warnings"]] or ["- （無）"]
    if detail_result is not None:
        lines += ["", "詳情頁抽查問題："]
        detail_issues = detail_result["errors"] + \
            detail_result["warnings"]
        lines += [_issue_line(i) for i in detail_issues] or ["- （無）"]
    return "\n".join(lines) + "\n"


def load_local_cards(path: str = CARDS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return {str(cid): card for cid, card in data.items()}
    if isinstance(data, list):
        return {str(card.get("id") or card.get("card_id")): card
                for card in data if isinstance(card, dict)}
    raise ValueError(f"cards.json 形狀不支援：{type(data).__name__}")


def load_official_snapshot(path: str) -> dict:
    """讀 --save-official 存的官網原文快照（離線重跑比對）。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "cards" in data:
        return data["cards"]
    return data


def save_official_snapshot(official, lang: str, path: str = None,
                           generated_at: str = "") -> str:
    """存官網原文快照（中/日文自然語言原文，供人工編寫引用
    與離線重跑比對；data/*.json 已被 .gitignore 排除）。"""
    path = path or OFFICIAL_SNAPSHOT_PATHS[lang]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"lang": lang, "generated_at": generated_at,
               "source": "https://shadowverse-wb.com"
                         "/web/CardList/cardList",
               "cards": official}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def run_verify(cards_path: str = CARDS_PATH, sample: int = 0,
               seed: int = 82, langs=("cht", "ja"),
               detail_sample: int = 0, report_path: str = REPORT_PATH,
               max_pages: int = DEFAULT_CRAWL_MAX_PAGES,
               offline: dict = None, save_official: bool = False,
               fetcher=None, detail_fetcher=None, log=print,
               generated_at: str = None) -> int:
    """執行比對並寫報告；回傳 exit code（0 通過 / 1 未通過）。

    fetcher/detail_fetcher 可注入供測試（簽名同
    fetch_official/fetch_detail_pages）。offline 為
    {lang: 快照路徑}，指定語言改讀快照不連網。
    """
    generated_at = generated_at or datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S")
    offline = offline or {}
    fetcher = fetcher or fetch_official
    detail_fetcher = detail_fetcher or fetch_detail_pages
    try:
        local_cards = load_local_cards(cards_path)
    except (OSError, ValueError) as exc:
        log(f"[VerifyCards] 讀不到本機 cards.json（{cards_path}）："
            f"{exc}；請先 crawl 或確認路徑")
        return 1
    if not local_cards:
        log("[VerifyCards] 本機 cards.json 為空，無可比對；"
            "請先 crawl")
        return 1

    officials, sources = {}, {}
    for lang in langs:
        if offline.get(lang):
            try:
                officials[lang] = load_official_snapshot(offline[lang])
            except (OSError, ValueError) as exc:
                log(f"[VerifyCards] 讀不到 {lang} 快照"
                    f"（{offline[lang]}）：{exc}")
                return 1
            sources[lang] = f"離線快照 {offline[lang]}"
            log(f"[VerifyCards] {lang} 使用離線快照 "
                f"{offline[lang]}（"
                f"{len(_official_cards(officials[lang]))} 張）")
            continue
        try:
            official, complete = fetcher(
                lang, max_pages=max_pages, log=log)
        except (RuntimeError, ValueError) as exc:
            log(f"[VerifyCards] {exc}")
            return 1
        if not complete and not sample:
            log(f"[VerifyCards] {lang} 抓取未確認完整"
                f"（達 {max_pages} 頁上限仍滿頁），全量比對"
                "不成立；請加大 --max-pages 或改抽樣")
            return 1
        officials[lang] = official
        sources[lang] = "官網 API 重抓" + (
            "" if complete else "（未確認完整，僅抽樣比對）")
        if save_official:
            path = save_official_snapshot(
                official, lang, generated_at=generated_at)
            log(f"[VerifyCards] 官網原文快照已存 {path}")

    if "cht" not in officials:
        log("[VerifyCards] 必須包含 cht 才能與本機中文卡文比對")
        return 1
    result = compare_cards(
        local_cards, officials["cht"], officials.get("ja"),
        sample=sample, seed=seed)

    detail_result = None
    if detail_sample and int(detail_sample) > 0:
        detail_ids = select_sample(
            {cid: local_cards[cid] for cid in result["checked_ids"]
             if cid in local_cards},
            sample=int(detail_sample), seed=seed + 1)
        try:
            details = detail_fetcher(detail_ids, lang="cht", log=log)
        except (RuntimeError, ValueError) as exc:
            log(f"[VerifyCards] 詳情頁抽查失敗：{exc}")
            return 1
        detail_result = compare_detail_pages(
            local_cards, details, lang="cht")
        if len(details) < len(detail_ids):
            detail_result["warnings"].append({
                "severity": "warning", "code": "detail_coverage",
                "card_id": None, "name": "", "field": None,
                "message": f"詳情頁預計抽查 {len(detail_ids)} 張，"
                           f"實際取得 {len(details)} 張"})

    report = format_report(result, detail_result, meta={
        "generated_at": generated_at, "cards_path": cards_path,
        "cht_source": sources.get("cht", "-"),
        "ja_source": sources.get("ja", "-"), "seed": seed})
    os.makedirs(os.path.dirname(os.path.abspath(report_path)),
                exist_ok=True)
    tmp = report_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(report)
    os.replace(tmp, report_path)
    ok = result["ok"] and (detail_result is None
                           or detail_result["ok"])
    log(f"[VerifyCards] 比對{'通過' if ok else '未通過'}："
        f"檢查 {result['checked']} 張、錯誤 "
        f"{len(result['errors'])}、警告 {len(result['warnings'])}；"
        f"報告 {report_path}")
    if not ok:
        for issue in result["errors"][:20]:
            log("[VerifyCards] " + _issue_line(issue))
        if len(result["errors"]) > 20:
            log(f"[VerifyCards] …其餘 "
                f"{len(result['errors']) - 20} 項見報告")
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="cards.json 與官網中/日文卡文比對驗證（Step82）")
    parser.add_argument("--cards", default=CARDS_PATH,
                        help="本機 cards.json 路徑")
    parser.add_argument("--sample", type=int, default=0,
                        help="抽樣張數（0=全量；可疑卡強制納入）")
    parser.add_argument("--seed", type=int, default=82,
                        help="抽樣種子（同 seed 可重現）")
    parser.add_argument("--langs", default="cht,ja",
                        help="比對語言，逗號分隔（預設 cht,ja）")
    parser.add_argument("--detail-sample", type=int, default=0,
                        help="詳情頁第二來源抽查張數（0=不查）")
    parser.add_argument("--max-pages", type=int,
                        default=DEFAULT_CRAWL_MAX_PAGES,
                        help="官網 API 分頁上限（每頁 30 張）")
    parser.add_argument("--save-official", action="store_true",
                        help="存官網中/日文原文快照到 data/"
                             "official_cht.json / official_ja.json")
    parser.add_argument("--offline-cht", default=None,
                        help="中文版改讀先前快照（不連網）")
    parser.add_argument("--offline-ja", default=None,
                        help="日文版改讀先前快照（不連網）")
    parser.add_argument("--report", default=REPORT_PATH,
                        help="報告輸出路徑")
    args = parser.parse_args(argv)
    langs = tuple(part.strip() for part in args.langs.split(",")
                  if part.strip())
    offline = {}
    if args.offline_cht:
        offline["cht"] = args.offline_cht
    if args.offline_ja:
        offline["ja"] = args.offline_ja
    return run_verify(
        cards_path=args.cards, sample=args.sample, seed=args.seed,
        langs=langs, detail_sample=args.detail_sample,
        report_path=args.report, max_pages=args.max_pages,
        offline=offline, save_official=args.save_official)


if __name__ == "__main__":
    sys.exit(main())
