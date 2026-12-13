"""主流構築 card_id 對應工具（Step 12）。

背景：meta_decks/ 內 8 套現環境主流構築為日文卡名，
meta_archetypes_draft.json 的 deck_ids 為空，直接放入
data/meta_archetypes.json 會被 sanitize_archetypes 全數移除。
本工具在使用者本機執行：

1. 先讀本機 cards.json，若卡片含 name_ja 欄位直接建立
   日文卡名 -> card_id 對照（parse_raw_card 保留 name_ja）。
2. 對照不足時，透過 Playwright 以日文 locale 請求既有
   CardList API（/web/CardList/cardList，Step 5 定版端點）。
   語言 context 注意：crawl 用 /cht/ 頁面 + zh-TW 取得中文名；
   直接請求 API 預設回日文（Step 5 實測），故此處開無語言
   前綴的 cardslist 頁、locale=ja-JP、Accept-Language=ja。
   若回傳卡名不含假名（疑似仍為中文），改以該名稱對照並
   明確提示使用者，不假裝取得日文名。
3. 把 draft 的 deck_ids 填滿、驗證（每套 40 張、同名不超
   上限、sanitize_archetypes 不移除），寫入
   data/meta_archetypes.json（舊檔備份 .bak），並把日文名
   對照快取到 data/card_name_ja.json 供 import-deck 使用。
   對應不到的卡名逐一列出警告，不臆測、不模糊猜測。

用法：python main.py --mode build-meta [--offline]
      或 python build_meta.py [--offline]
--offline 只用本機 cards.json / 既有快取，不連網。
"""
import argparse
import copy
import json
import os
import re
import time
from collections import Counter

from config import BASE_DIR, DATA_DIR, META_ARCHETYPES_PATH, resource_path
from io_utils import atomic_write_json
from variant_model import (
    build_variant_profile, profile_summary,
    slugify_archetype_name,
)
from module_1_database import (
    CRAWL_MAX_RETRIES, CRAWL_PAGE_DELAY_SEC,
    DEFAULT_CRAWL_MAX_PAGES,
    CardDatabase, _edit_distance, api_page_offsets,
    assess_card_items_language, build_card_list_api_url,
    deck_copy_cap, establish_language_context, is_deck_card,
    new_language_context, normalize_card_name,
    should_continue_api_pagination, try_parse_card_payload,
)

# Step 31：BASE_DIR 來自 config（frozen 時為 exe 目錄，與
# data/ 同基準）；meta_decks 優先 exe 旁、退回 _MEIPASS datas。
# 舊版以 __file__ 推導，frozen 後指向 _internal，與 examples/
# 的解析基準不一致。
META_DECKS_DIR = resource_path("meta_decks")
DRAFT_PATH = os.path.join(META_DECKS_DIR, "meta_archetypes_draft.json")


def default_draft_path(base=None, meipass=None) -> str:
    """draft 檔案級路徑（Step 32 S1，呼叫時求值）。

    目錄級 META_DECKS_DIR 的盲點：exe 旁 meta_decks 目錄存在
    但缺 draft 檔（部分複製/使用者刪檔）時不會退回 _MEIPASS。
    檔案級 resource_path 則逐檔判定：exe 旁缺檔、_MEIPASS
    有檔時取後者；皆缺回 exe 旁預設路徑供錯誤訊息指向。
    base/meipass 可注入供測試。
    """
    return resource_path("meta_decks", "meta_archetypes_draft.json",
                         base=base, meipass=meipass)
NAME_JA_CACHE_PATH = os.path.join(DATA_DIR, "card_name_ja.json")
# 日文版 cardslist：官網預設語言為日文、無語言前綴（未實機
# 驗證此 URL；若 404/轉址，API 直接請求預設仍回日文，見
# Step 5 實測，故失敗不阻斷，改以 API 回應語言為準）。
JA_CARD_LIST_URL = ("https://shadowverse-wb.com/deck/cardslist/"
                    "?page=1&class=0,1,2,3,4,5,6,7"
                    "&cost=0,1,2,3,4,5,6,7,8,9,10")


def has_kana(text) -> bool:
    return any("぀" <= c <= "ヿ" for c in str(text or ""))


def build_name_index(cards: dict, name_keys=("name_ja", "name")):
    """正規化卡名 -> [card_id]（純函式）。

    cards 為 {card_id: card dict}。name_keys 全部欄位皆索引
    （Step 77：舊版只取第一個有值欄位，且 build_meta 只傳
    name_ja；evolution 寫 evolved 變體時卡池缺 name_ja 退用
    中文 name，build-meta 以日文索引對中文名必然遺失張數，
    Nai 實機 evolved_g3 只對應 30/40 致 setup_all 中斷）。
    回傳 dict[str, list[str]]，同名多版本全部保留，消歧
    交給 pick_card_id；同一卡多欄位同名不重複加入。
    """
    index = {}
    for cid, info in (cards or {}).items():
        info = info or {}
        seen_keys = set()
        for field in name_keys:
            key = normalize_card_name(info.get(field))
            if key and key not in seen_keys:
                seen_keys.add(key)
                if str(cid) not in index.get(key, []):
                    index.setdefault(key, []).append(str(cid))
    return index


def pick_card_id(candidate_ids, cards: dict, class_id=None,
                 cost=None):
    """同名多版本消歧（純函式），回傳 (card_id|None, ambiguous)。

    優先序：可組牌（非衍生物）> 職業完全相符 > 中立 >
    其他職業 > 費用相符（有提供 cost 時）>
    deck_enabled_num 大者。Step 13：職業完全相符與中立分開
    計分（實機「ストームブラスト」候選跨職業時舊版同分
    暫選）。最高分不只一張時 ambiguous=True，仍回傳排序
    第一張並由呼叫端警告（不靜默猜測）。
    """
    cands = [str(c) for c in (candidate_ids or [])]
    if not cands:
        return None, False
    if len(cands) == 1:
        return cands[0], False

    def rank(cid):
        card = (cards or {}).get(cid) or {}
        cls = card.get("class_id", card.get("raw_class"))
        try:
            cls = int(cls)
        except (TypeError, ValueError):
            cls = None
        class_rank = (2 if class_id is not None and cls == class_id
                      else 1 if cls == 0 else 0)
        cost_ok = (cost is not None
                   and card.get("cost") is not None
                   and int(card["cost"]) == int(cost))
        return (1 if is_deck_card(card) else 0,
                class_rank,
                1 if cost_ok else 0,
                deck_copy_cap(card))

    ranked = sorted(cands, key=rank, reverse=True)
    ambiguous = rank(ranked[0]) == rank(ranked[1])
    return ranked[0], ambiguous


def fuzzy_name_candidates(name, name_index: dict, max_dist=2):
    """正規化後編輯距離最接近的卡名候選（純函式，Step 13）。

    回傳 [(distance, normalized_key, [card_id])] 依距離排序，
    只含距離 <= max_dist 且距離 < 卡名長度 1/3 者（避免短名
    誤配）。呼叫端僅在最佳距離唯一時自動採用並標記，
    否則列候選請人工確認，不臆測。
    """
    key = normalize_card_name(name)
    if not key:
        return []
    scored = []
    for cand_key, ids in (name_index or {}).items():
        if abs(len(cand_key) - len(key)) > max_dist:
            continue
        dist = _edit_distance(key, cand_key)
        if dist <= max_dist and dist * 3 < max(len(key), 3):
            scored.append((dist, cand_key, list(ids)))
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored


def _map_deck_entries(entries, name_index, cards, class_id):
    """deck_cards 清單 -> (deck_ids, unresolved, ambiguous,
    fuzzy, suggestions)，就地填 entry card_id/status（Step 38
    抽出供代表構築與 variant 共用，行為與 Step 12/13 一致）。"""
    deck_ids, unresolved, ambiguous, fuzzy = [], [], [], []
    suggestions = {}
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        name_ja = entry.get("name_ja") or entry.get("name")
        try:
            count = int(entry.get("count") or 0)
        except (TypeError, ValueError):
            count = 0
        # Step 77：牌表內嵌 card_id（evolved 變體逐行註記）或
        # 卡名本身即 card_id（evolution 無卡名時退用 id）且
        # 存在本機卡池時直接採用，不經卡名語言對應；id 不在
        # 卡池則退回卡名對應（同名再版仍可對到），不臆測。
        preset = str(entry.get("card_id") or "").strip()
        if not preset and str(name_ja or "").strip().isdigit():
            preset = str(name_ja).strip()
        if preset and preset in (cards or {}):
            entry["card_id"] = preset
            entry["status"] = "已對應（card_id）"
            deck_ids.extend([preset] * count)
            continue
        cands = name_index.get(normalize_card_name(name_ja), [])
        fuzzy_key = None
        if not cands:
            # Step 13：正規化後仍對應不到時以編輯距離找最接近
            # 候選；最佳距離唯一才自動採用並標記，否則列候選
            # 請人工確認，不臆測。
            near = fuzzy_name_candidates(name_ja, name_index)
            if near:
                suggestions[name_ja] = [
                    (d, k, ids) for d, k, ids in near[:3]]
                if len(near) == 1 or near[0][0] < near[1][0]:
                    fuzzy_key = near[0][1]
                    cands = near[0][2]
        cid, amb = pick_card_id(
            cands, cards, class_id=class_id,
            cost=entry.get("cost"))
        if cid is None:
            entry["card_id"] = None
            entry["status"] = "對應不到 card_id"
            unresolved.append(name_ja)
            continue
        entry["card_id"] = cid
        if fuzzy_key is not None:
            entry["status"] = "已對應（模糊比對，待確認）"
            fuzzy.append((name_ja, fuzzy_key, cid))
        else:
            entry["status"] = ("已對應（同名多版本，待確認）"
                               if amb else "已對應")
        if amb:
            ambiguous.append((name_ja, cands, cid))
        deck_ids.extend([cid] * count)
    return deck_ids, unresolved, ambiguous, fuzzy, suggestions


def _attach_variant_profile(arch, cards):
    """為 mapped arch 附加 variant_model 摘要與 inclusion_estimate。

    inclusion_estimate 為推估/empirical 頻率的唯讀紀錄（供查閱
    與記牌器），belief 載入時由 variant_model 重算 profile，
    不把推估值當 explicit 策展資料回讀，避免來源混淆。
    """
    caps = {}
    cids = set(str(c) for c in arch.get("deck_ids") or [])
    for var in arch.get("variants") or []:
        if isinstance(var, dict):
            cids |= set(str(c) for c in var.get("deck_ids") or [])
    for cid in cids:
        card = (cards or {}).get(cid)
        if card is not None:
            caps[cid] = deck_copy_cap(card)
    profile = build_variant_profile(arch, card_caps=caps)
    arch["variant_model"] = profile_summary(profile)
    arch["inclusion_estimate"] = {
        cid: {"p_include": entry["p_include"],
              "expected_count": entry["expected_count"],
              "base_count": entry["base_count"],
              "is_flex": entry["is_flex"],
              "source": entry["source"]}
        for cid, entry in sorted(profile["cards"].items())}
    return profile


def map_draft(draft: dict, name_index: dict, cards: dict):
    """把 draft 的日文卡名對應 card_id（純函式）。

    回傳 (mapped, report)：mapped 為填好 deck_ids 與
    deck_cards[].card_id/status 的 draft 深拷貝；report 為
    每套構築的對應結果 list（含 unresolved / ambiguous 清單）。
    對應不到的卡不放入 deck_ids（不臆測），逐一記錄。

    Step 38：arch["variants"][] 的 deck_cards 同樣對應並填
    variant deck_ids；flex_cards 的 name_ja 對應 card_id；
    每套附加 variant_model 摘要與 inclusion_estimate（無
    variant 資料時為啟發式彈性位推估，明示 estimated）。
    report 另含 variant_count / variant_unresolved。
    """
    mapped = copy.deepcopy(draft or {})
    report = []
    for cls_id, archs in mapped.items():
        try:
            class_id = int(cls_id)
        except (TypeError, ValueError):
            class_id = None
        for arch in archs or []:
            if not isinstance(arch, dict):
                continue
            deck_ids, unresolved, ambiguous, fuzzy, suggestions = \
                _map_deck_entries(arch.get("deck_cards"),
                                  name_index, cards, class_id)
            arch["deck_ids"] = deck_ids
            variant_unresolved = []
            variant_total = 0
            for var in arch.get("variants") or []:
                if not isinstance(var, dict):
                    continue
                if var.get("deck_cards"):
                    v_ids, v_unres, v_amb, v_fuzzy, v_sugg = \
                        _map_deck_entries(var.get("deck_cards"),
                                          name_index, cards,
                                          class_id)
                    var["deck_ids"] = v_ids
                    variant_unresolved.extend(
                        f"{var.get('name', 'variant')}: {n}"
                        for n in v_unres)
                    ambiguous.extend(v_amb)
                    fuzzy.extend(v_fuzzy)
                    suggestions.update(v_sugg)
                variant_total += 1
            for entry in arch.get("flex_cards") or []:
                if not isinstance(entry, dict) \
                        or entry.get("card_id"):
                    continue
                name_ja = entry.get("name_ja") or entry.get("name")
                if not name_ja:
                    continue
                cands = name_index.get(
                    normalize_card_name(name_ja), [])
                cid, _amb = pick_card_id(
                    cands, cards, class_id=class_id,
                    cost=entry.get("cost"))
                if cid is None:
                    variant_unresolved.append(
                        f"flex: {name_ja}")
                else:
                    entry["card_id"] = cid
            profile = _attach_variant_profile(arch, cards)
            report.append({
                "class_id": cls_id, "name": arch.get("name", "?"),
                "total": len(deck_ids),
                "expected": sum(int(e.get("count") or 0)
                                for e in arch.get("deck_cards", [])
                                if isinstance(e, dict)),
                "unresolved": unresolved, "ambiguous": ambiguous,
                "fuzzy": fuzzy, "suggestions": suggestions,
                "variant_count": variant_total,
                "variant_unresolved": variant_unresolved,
                "variant_model": profile_summary(profile),
            })
    return mapped, report


# --- variant 牌表檔案（Step 38）---
# 慣例：meta_decks/variants/<archetype_slug>/*.txt，每檔一份
# variant 構築（格式同 meta_decks/*.txt：檔頭註解 + 牌組名稱
# + 卡名 x數量，日文卡名）。檔頭可寫：
#   # variant_name: 名稱（缺漏以檔名計）
#   # weight: 1.0（相對權重，缺漏 1）
#   # 來源: URL
#   # 2026-12-12 蒐集
# 亦支援 variants/<slug>__<variant>.txt 單檔寫法。
# slug 由構築名稱 slugify（Combo Forestcraft ->
# combo_forestcraft），或 draft arch 明示 variant_dir。

_VARIANT_META_PATTERNS = {
    "name": re.compile(
        r"^(?:variant_name|變體名稱|variant)\s*[:：]\s*(.+)$", re.I),
    "weight": re.compile(
        r"^(?:weight|權重|prior_share)\s*[:：]\s*([0-9.]+)", re.I),
    "source_url": re.compile(
        r"^(?:來源|source)\s*[:：]?\s*(https?://\S+)", re.I),
    "collected_at": re.compile(
        r"(\d{4}-\d{1,2}-\d{1,2})\s*(?:蒐集|收集)"),
}


def parse_variant_deck_text(text, fallback_name="variant"):
    """variant 牌表文字 -> variant dict（純函式）。

    回傳 {name, weight, deck_cards:[{name_ja,count,card_id,
    status}], total, source_url?, collected_at?}。只解析，
    不對應 card_id（交 map_draft）；無數量行以 1 張計。
    """
    name = None
    weight = 1.0
    meta = {}
    counts = {}
    order = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if line.startswith("#"):
            comment = line.lstrip("#").strip()
            for key, pat in _VARIANT_META_PATTERNS.items():
                m = pat.search(comment)
                if not m:
                    continue
                if key == "name" and name is None:
                    name = m.group(1).strip()
                elif key == "weight":
                    try:
                        weight = float(m.group(1))
                    except ValueError:
                        pass
                elif key not in meta:
                    meta[key] = m.group(1)
            continue
        if not line:
            continue
        m = re.match(r"^(?:牌組名稱|deck(?:\s*name)?)\s*[:：]\s*(.+)$",
                     line, re.I)
        if m:
            if name is None:
                name = m.group(1).strip()
            continue
        # Step 77：逐行尾註 card_id（evolved 變體寫入），
        # build-meta 對應時優先採用，不受卡名語言影響。
        line_card_id = None
        m = re.search(r"#\s*card_id\s*[:：]\s*(\d+)\s*$", line, re.I)
        if m:
            line_card_id = m.group(1)
            line = line[:m.start()].rstrip()
            if not line:
                continue
        qty, card_name = 1, line
        m = re.match(r"^(.+?)\s*[x×*]\s*(\d{1,2})\s*張?$", line, re.I)
        if m:
            card_name, qty = m.group(1).strip(), int(m.group(2))
        else:
            m = re.match(r"^(\d{1,2})\s*[x×*]\s*(.+)$", line, re.I)
            if m:
                qty, card_name = int(m.group(1)), m.group(2).strip()
        # 同名再版不同 card_id 分開計（Step 77），無 id 者
        # 維持舊行為以卡名合併。
        key = (card_name, line_card_id)
        if key not in counts:
            order.append(key)
        counts[key] = counts.get(key, 0) + qty
    variant = {
        "name": name or fallback_name,
        "weight": weight,
        "deck_cards": [
            {"name_ja": n, "count": counts[(n, cid)],
             "card_id": cid,
             "status": "待對應 card_id"} for n, cid in order],
        "deck_ids": [],
        "total": sum(counts.values()),
    }
    variant.update(meta)
    return variant


def discover_variant_decks(meta_decks_dir, draft):
    """掃描 meta_decks/variants 並合併進 draft 深拷貝。

    回傳 (merged_draft, found)；found 為 {arch_name: [variant
    名稱]}。同名 variant（draft 已有）以 draft 為準不重複
    加入；目錄不存在回原 draft 與空 found，不 raise。
    """
    merged = copy.deepcopy(draft or {})
    found = {}
    variants_root = os.path.join(str(meta_decks_dir or ""),
                                 "variants")
    if not os.path.isdir(variants_root):
        return merged, found
    # slug -> (arch dict) 索引（variant_dir 明示優先）
    slug_index = {}
    for archs in merged.values():
        for arch in archs or []:
            if not isinstance(arch, dict):
                continue
            slug = arch.get("variant_dir") or \
                slugify_archetype_name(arch.get("name"))
            slug_index.setdefault(str(slug), arch)

    def _add(arch, variant):
        existing = {str(v.get("name"))
                    for v in arch.get("variants") or []
                    if isinstance(v, dict)}
        if variant["name"] in existing:
            return
        arch.setdefault("variants", []).append(variant)
        found.setdefault(str(arch.get("name", "?")), []).append(
            variant["name"])

    for entry in sorted(os.listdir(variants_root)):
        path = os.path.join(variants_root, entry)
        if os.path.isdir(path):
            arch = slug_index.get(entry)
            if arch is None:
                continue
            for fname in sorted(os.listdir(path)):
                if not fname.lower().endswith(".txt") \
                        or fname.startswith("_"):
                    continue
                try:
                    with open(os.path.join(path, fname), "r",
                              encoding="utf-8") as f:
                        text = f.read()
                except (OSError, UnicodeDecodeError):
                    continue
                _add(arch, parse_variant_deck_text(
                    text, fallback_name=fname[:-4]))
        elif entry.lower().endswith(".txt") \
                and "__" in entry and not entry.startswith("_"):
            slug, var_name = entry[:-4].split("__", 1)
            arch = slug_index.get(slug)
            if arch is None:
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except (OSError, UnicodeDecodeError):
                continue
            _add(arch, parse_variant_deck_text(
                text, fallback_name=var_name))
    return merged, found


def prune_bad_variants(mapped: dict, cards: dict):
    """略過對應不完整的 variant（Step 77 容錯），就地修改。

    回傳 dropped：[{archetype, variant, reasons}]。variant
    deck_ids 非 40 張、含未知 card_id 或同名超上限者整份
    略過不寫入（部分對應的變體會扭曲 belief empirical 頻率
    與訓練輪替），明示警告但不讓 build-meta 失敗中斷
    setup_all——代表構築仍由 validate_mapped 嚴格把關，
    壞掉才致命。有略過的 arch 重算 variant profile，避免
    inclusion_estimate 殘留壞變體成分。
    """
    dropped = []
    for archs in (mapped or {}).values():
        for arch in archs or []:
            if not isinstance(arch, dict):
                continue
            kept, arch_dropped = [], []
            for var in arch.get("variants") or []:
                if not isinstance(var, dict):
                    continue
                deck_ids = [str(c) for c in
                            var.get("deck_ids", [])]
                reasons = []
                if len(deck_ids) != 40:
                    reasons.append(
                        f"deck_ids 共 {len(deck_ids)} 張，需為 40 張")
                for cid, qty in Counter(deck_ids).items():
                    card = (cards or {}).get(cid)
                    if card is None:
                        reasons.append(
                            f"card_id {cid} 不在本機卡池")
                    elif qty > deck_copy_cap(card):
                        reasons.append(
                            f"{card.get('name', cid)} x{qty} "
                            f"超過同名上限 {deck_copy_cap(card)}")
                if reasons:
                    arch_dropped.append({
                        "archetype": arch.get("name", "?"),
                        "variant": var.get("name", "variant"),
                        "reasons": reasons})
                else:
                    kept.append(var)
            if arch_dropped:
                arch["variants"] = kept
                dropped.extend(arch_dropped)
                _attach_variant_profile(arch, cards)
    return dropped


def validate_mapped(mapped: dict, cards: dict):
    """驗證對應結果（純函式），回傳問題清單 list[str]。

    每套 deck_ids 須合計 40、同名不超上限（限制卡 ≤1 由
    deck_copy_cap 涵蓋）、且 sanitize_archetypes 不移除
    （合法張數仍為 40）。cards 為本機資料庫，未知 id 視為
    問題（表示本機卡池未含該卡，需先 crawl 更新）。
    Step 38：variant deck_ids（若有）同樣須 40 張且不超
    上限；flex_cards 機率須在 [0,1]。
    """
    from module_3_belief_tracker import sanitize_archetypes

    problems = []

    def _check_deck(label, deck_ids):
        if len(deck_ids) != 40:
            problems.append(
                f"[{label}] deck_ids 共 {len(deck_ids)} 張，"
                "需為 40 張")
        for cid, qty in Counter(deck_ids).items():
            card = (cards or {}).get(cid)
            if card is None:
                problems.append(
                    f"[{label}] card_id {cid} 不在本機卡池"
                    "（請先跑 crawl 更新）")
            elif qty > deck_copy_cap(card):
                problems.append(
                    f"[{label}] {card.get('name', cid)} x{qty} "
                    f"超過同名上限 {deck_copy_cap(card)}")

    for cls_id, archs in (mapped or {}).items():
        for arch in archs or []:
            if not isinstance(arch, dict):
                continue
            name = arch.get("name", "?")
            _check_deck(name, [str(c) for c in
                               arch.get("deck_ids", [])])
            for var in arch.get("variants") or []:
                if not isinstance(var, dict):
                    continue
                _check_deck(
                    f"{name}/{var.get('name', 'variant')}",
                    [str(c) for c in var.get("deck_ids", [])])
            for entry in arch.get("flex_cards") or []:
                if not isinstance(entry, dict):
                    continue
                p = entry.get("p_include", entry.get("p"))
                if p is not None:
                    try:
                        p_val = float(p)
                    except (TypeError, ValueError):
                        p_val = -1
                    if not 0.0 <= p_val <= 1.0:
                        problems.append(
                            f"[{name}] flex_cards p_include "
                            f"{p} 不在 [0,1]")
    clean, warnings = sanitize_archetypes(mapped, _CardsView(cards))
    for cls_id, archs in (mapped or {}).items():
        kept = {a.get("name"): a for a in clean.get(str(cls_id), [])}
        for arch in archs or []:
            if not isinstance(arch, dict):
                continue
            name = arch.get("name", "?")
            if name not in kept:
                problems.append(
                    f"[{name}] sanitize_archetypes 會移除此構築")
            elif len(kept[name].get("deck_ids", [])) != 40:
                problems.append(
                    f"[{name}] sanitize 後剩 "
                    f"{len(kept[name].get('deck_ids', []))} 張")
    return problems, warnings


class _CardsView:
    """sanitize_archetypes 只讀 db.cards，提供最小介面。"""

    def __init__(self, cards):
        self.cards = cards or {}


def load_name_ja_cache(path=NAME_JA_CACHE_PATH) -> dict:
    """讀日文名對照快取 {name_ja: card_id}，無檔回 {}。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {str(k): str(v) for k, v in data.items()} \
            if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def fetch_api_names(lang="ja", max_pages=DEFAULT_CRAWL_MAX_PAGES,
                    page_delay=CRAWL_PAGE_DELAY_SEC):
    """以指定語言 locale 請求 CardList API，回傳 {card_id: raw}。

    lang="ja" 時開無語言前綴 cardslist 頁建立 context，
    Accept-Language=ja（直接請求預設回日文，Step 5 實測）。
    失敗回 {} 並印出原因，不 raise。
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("[BuildMeta] 未安裝 playwright，無法連網對應；"
              "請先 pip install -r requirements.txt 並執行 "
              "python -m playwright install chromium")
        return {}
    accept = {"ja": "ja-JP,ja;q=0.9",
              "cht": "zh-TW,zh;q=0.9"}.get(lang, "ja-JP,ja;q=0.9")
    list_url = JA_CARD_LIST_URL if lang == "ja" else \
        "https://shadowverse-wb.com/cht/deck/cardslist/?page=1"
    items_by_id = {}
    language_failed = False
    with sync_playwright() as p:
        # Step 32 G6：Chromium 未安裝時 launch 拋例外；友善
        # 失敗回 {}（呼叫端以本機對照續行並列缺漏），不 traceback。
        try:
            browser = p.chromium.launch(headless=True)
        except Exception as exc:
            print(f"[BuildMeta] 無法啟動 Chromium"
                  f"（{type(exc).__name__}: {exc}）。")
            print("[BuildMeta] Chromium 可能尚未安裝：原始碼版"
                  "請執行 python -m playwright install chromium；"
                  "打包 exe 版需先在該機安裝 Chromium（exe 本身"
                  "不含瀏覽器），或改用已備好的 data 資料。"
                  "本次改以本機對照續行。")
            return {}
        context = new_language_context(browser, lang)
        page = context.new_page()
        # Step84：等頁面自身 CardList 回應驗證語言，第一頁
        # 直接採用；語言確證錯誤回 {} 不冒充目標語言卡名。
        established = establish_language_context(
            page, list_url, lang, log=print)
        if established["assessment"] and \
                not established["assessment"]["ok"]:
            print(f"[BuildMeta] 語言 context 建立失敗"
                  f"（{established['error']}），本次不使用 "
                  "API 卡名，改以本機對照續行。")
            browser.close()
            return {}
        offsets = api_page_offsets(max_pages)
        if established["ok"] and established["items"]:
            for item in established["items"]:
                cid = str(item.get("card_id") or item.get("id")
                          or "")
                if cid:
                    items_by_id.setdefault(cid, item)
            print(f"[BuildMeta] API offset=0 完成（頁面自身回應，"
                  f"語言已驗證），本頁 "
                  f"{len(established['items'])} 張，累計 "
                  f"{len(items_by_id)} 張")
            if not should_continue_api_pagination(
                    len(established["items"])):
                offsets = []
            else:
                offsets = offsets[1:]
                if page_delay > 0:
                    time.sleep(page_delay)
        for offset in offsets:
            url = build_card_list_api_url(offset)
            items, ok = [], False
            for attempt in range(CRAWL_MAX_RETRIES + 1):
                try:
                    resp = page.request.get(
                        url, headers={"Referer": list_url,
                                      "Accept": "application/json",
                                      "Accept-Language": accept},
                        timeout=30000)
                    items, error = try_parse_card_payload(
                        resp.text(), url=url, image_lang="cht")
                    if not error:
                        assessment = \
                            assess_card_items_language(items, lang)
                        if assessment["ok"]:
                            ok = True
                            break
                        print(f"[BuildMeta] API offset={offset} "
                              f"語言錯誤：{assessment['reason']}，"
                              "重建語言 context 重試")
                        language_failed = True
                        if attempt < CRAWL_MAX_RETRIES:
                            establish_language_context(
                                page, list_url, lang, log=print)
                            continue
                        break
                    print(f"[BuildMeta] API offset={offset} 解析失敗"
                          f"：{error}")
                except Exception as exc:
                    print(f"[BuildMeta] API offset={offset} 請求失敗"
                          f"：{type(exc).__name__}: {exc}")
                if attempt < CRAWL_MAX_RETRIES:
                    time.sleep(1.0 + attempt)
            if not ok:
                break
            for item in items:
                cid = str(item.get("card_id") or item.get("id")
                          or "")
                if cid:
                    items_by_id.setdefault(cid, item)
            print(f"[BuildMeta] API offset={offset} 完成，"
                  f"本頁 {len(items)} 張，累計 {len(items_by_id)} 張")
            if not should_continue_api_pagination(len(items)):
                break
            if page_delay > 0:
                time.sleep(page_delay)
        browser.close()
    if language_failed and items_by_id:
        print("[BuildMeta] 警告：部分分頁語言錯誤已丟棄，"
              f"僅使用已驗證語言的 {len(items_by_id)} 張對照。")
    return items_by_id


def build_meta(offline: bool = False, draft_path: str = None,
               out_path: str = META_ARCHETYPES_PATH,
               cache_path: str = NAME_JA_CACHE_PATH) -> dict:
    """執行對應並寫入 data/meta_archetypes.json，回傳摘要 dict。

    draft_path=None 時於呼叫時以檔案級 resource_path 解析
    （Step 32 S1：exe 旁缺檔退回 _MEIPASS）；draft 缺失/損壞
    印中文提示回 {"ok": False, ...}，不 traceback。
    """
    if draft_path is None:
        draft_path = default_draft_path()
    try:
        with open(draft_path, "r", encoding="utf-8") as f:
            draft = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[BuildMeta] 找不到或無法讀取主流構築草稿 "
              f"{draft_path}（{type(exc).__name__}: {exc}）。")
        print("[BuildMeta] 請確認 meta_decks\\"
              "meta_archetypes_draft.json 存在於程式目錄旁"
              "（打包版請整包複製 dist\\sv_ai_v2\\，不要只複製 "
              "exe）；補齊後重跑 build-meta。")
        return {"ok": False, "report": [],
                "problems": [f"draft 缺失或損壞：{draft_path}"],
                "dropped_variants": [],
                "out_path": out_path, "cache_path": cache_path}
    # Step 38：合併 meta_decks/variants/<slug>/*.txt 變體牌表
    draft, variant_found = discover_variant_decks(
        os.path.dirname(os.path.abspath(draft_path)), draft)
    for arch_name, var_names in variant_found.items():
        print(f"[BuildMeta] [{arch_name}] 合併 variant 牌表 "
              f"{len(var_names)} 份：{'、'.join(var_names)}")
    if not variant_found:
        print("[BuildMeta] 無 variant 牌表（meta_decks/variants/），"
              "belief 以啟發式彈性位模型推估變體不確定性；"
              "加入變體牌表後重跑可升級為 empirical 頻率。")
    db = CardDatabase()
    cards = dict(db.cards or {})

    # 1) 本機對照：cards.json 的 name_ja + 中文 name/card_name
    # （Step 77：evolved 變體可能以中文名寫入）+ 既有快取
    name_index = build_name_index(
        cards, name_keys=("name_ja", "name", "card_name"))
    for name_ja, cid in load_name_ja_cache(cache_path).items():
        key = normalize_card_name(name_ja)
        if key and cid not in name_index.get(key, []):
            name_index.setdefault(key, []).append(cid)
    _, probe = map_draft(draft, name_index, cards)
    unresolved = [n for r in probe for n in r["unresolved"]] \
        + [n.split(": ", 1)[-1] for r in probe
           for n in r.get("variant_unresolved", [])]

    # 2) 對照不足且允許連網：日文 locale 請求 API
    fetched = {}
    if unresolved and not offline:
        print(f"[BuildMeta] 本機對照缺 {len(set(unresolved))} 種卡名，"
              "改以日文 locale 請求 CardList API…")
        fetched = fetch_api_names(lang="ja")
        if fetched:
            kana = sum(1 for it in fetched.values()
                       if has_kana(it.get("name")))
            print(f"[BuildMeta] API 取得 {len(fetched)} 張，"
                  f"其中卡名含假名 {kana} 張。")
            if kana == 0:
                print("[BuildMeta] 警告：回傳卡名不含假名，疑似"
                      "仍為中文名；改以回傳名稱對照（日文牌表"
                      "多半對應不到），請確認語言 context。")
            for cid, item in fetched.items():
                key = normalize_card_name(item.get("name"))
                if key and cid not in name_index.get(key, []):
                    name_index.setdefault(key, []).append(cid)
                # API 卡片併入驗證用卡池（不寫回 cards.json）
                cards.setdefault(cid, {
                    "id": cid, "name": item.get("name"),
                    "cost": item.get("cost"),
                    "class_id": item.get("class",
                                         item.get("class_id", 0)),
                    "deck_enabled_num": item.get(
                        "deck_enabled_num"),
                    "is_token": item.get("is_token", False),
                    "is_deck_card": is_deck_card(item),
                })
    elif unresolved and offline:
        print("[BuildMeta] --offline：只用本機對照，缺漏卡名"
              "將逐一列出。")

    mapped, report = map_draft(draft, name_index, cards)
    # Step 77 容錯：對應不完整的 variant 整份略過不中斷
    # （代表構築壞掉仍由 validate_mapped 判定失敗）。
    dropped_variants = prune_bad_variants(mapped, cards)
    problems, sanitize_warnings = validate_mapped(mapped, cards)
    for r in report:
        status = "OK" if r["total"] == 40 and not r["unresolved"] \
            else "未完成"
        print(f"[BuildMeta] [{status}] {r['name']}（職業 "
              f"{r['class_id']}）：對應 {r['total']}/{r['expected']} 張"
              f"；{(r.get('variant_model') or {}).get('label', '')}")
        for name_ja in r.get("variant_unresolved", []):
            print(f"[BuildMeta]   variant 對應不到：{name_ja}")
        for name_ja in r["unresolved"]:
            print(f"[BuildMeta]   對應不到：{name_ja}")
            for dist, key, ids in r.get("suggestions", {}).get(
                    name_ja, []):
                print(f"[BuildMeta]     接近候選（距離 {dist}）："
                      f"{key} {ids}，請人工確認後改牌表卡名")
        for name_ja, key, chosen in r.get("fuzzy", []):
            print(f"[BuildMeta]   模糊比對採用：{name_ja} -> "
                  f"{key}（{chosen}），請人工確認")
        for name_ja, cands, chosen in r["ambiguous"]:
            print(f"[BuildMeta]   同名多版本：{name_ja} 候選 "
                  f"{cands}，暫選 {chosen}，請人工確認")
    for d in dropped_variants:
        print(f"[BuildMeta] 警告：略過變體 "
              f"{d['archetype']}/{d['variant']}"
              f"（{'；'.join(d['reasons'])}），不寫入訓練池，"
              "其餘構築照常；修正該變體牌表後重跑即可納入。")
    for w in sanitize_warnings:
        print(f"[BuildMeta] sanitize 警告：{w}")
    for p in problems:
        print(f"[BuildMeta] 驗證問題：{p}")

    # 3) 寫入（舊檔備份）；未完全對應也寫入，belief 以
    # completeness 降權，未對應構築不會被誤當完整構築。
    # Step36：原子寫入 + 備份（舊版手寫 .bak 且直接覆寫）
    atomic_write_json(out_path, mapped, backup=True)
    # 日文名快取供 import-deck 使用（只存已確認對應）
    cache = load_name_ja_cache(cache_path)
    for archs in mapped.values():
        for arch in archs or []:
            entries = list(arch.get("deck_cards", []) or [])
            for var in arch.get("variants") or []:
                if isinstance(var, dict):
                    entries.extend(var.get("deck_cards", []) or [])
            entries.extend(arch.get("flex_cards", []) or [])
            for entry in entries:
                if isinstance(entry, dict) and entry.get("card_id") \
                        and entry.get("name_ja"):
                    cache[entry["name_ja"]] = str(entry["card_id"])
    for cid, item in fetched.items():
        if has_kana(item.get("name")):
            cache.setdefault(item["name"], cid)
    atomic_write_json(cache_path, cache)
    ok = not problems
    partial = [r for r in report if r["total"] < r["expected"]]
    print(f"[BuildMeta] 已寫入 {out_path}"
          f"（{'全部驗證通過' if ok else '有驗證問題，見上'}）；"
          f"日文名快取 {cache_path} 共 {len(cache)} 筆。")
    if partial:
        # Step 13：未滿 40 不是全失敗——已對應部分仍寫入，
        # belief 以 completeness 降權使用，缺失質量以同職業
        # 組牌池補抽（sanitize_archetypes 行為）。
        detail = "、".join(
            f"{r['name']} {r['total']}/{r['expected']} 張"
            for r in partial)
        print(f"[BuildMeta] 注意：{detail} 未完全對應，但已"
              "對應部分仍會寫入並供 belief 使用（依完整度"
              "降權、缺失以同職業卡池補抽），不是全失敗；"
              "補齊上方對應不到的卡名後重跑即可升級為完整"
              "構築。")
    print("[BuildMeta] 重啟 live 後 belief 將使用主流構築"
          "推斷對手。")
    return {"ok": ok, "report": report, "problems": problems,
            "variants_found": variant_found,
            "dropped_variants": dropped_variants,
            "out_path": out_path, "cache_path": cache_path}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="主流構築日文卡名 -> card_id 對應工具")
    parser.add_argument("--offline", action="store_true",
                        help="只用本機 cards.json/快取，不連網")
    args = parser.parse_args(argv)
    result = build_meta(offline=args.offline)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
