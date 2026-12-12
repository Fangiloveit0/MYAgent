"""記牌器側邊欄的面板資料組裝（Step 2，純函式、無 Qt 依賴）。

overlay 只接收本模組產出的 plain dict，不直接依賴
PlayerDeckManager / OpponentBeliefTracker 的內部結構；
組裝與機率計算集中在此，方便單元測試。

面板資料結構：
{
  "self": {
    "total_remaining": int,          # 牌庫剩餘總張數
    "rows": [{"id", "name", "cost", "count", "next_draw_prob"}],
    "truncated_kinds": int,          # 因列數上限省略的卡種數
    "truncated_cards": int,          # 省略的張數
  },
  "opponent": {
    "archetype_name": str,           # 無推斷時為「未知構築」
    "confidence": float | None,      # 0~1；未知時 None
    "rows": [{"id", "name", "cost", "remaining", "exposed"}],
    "total_remaining": int,          # 代表構築尚未交出的總張數
    "expected_total_remaining": float,  # 變體期望剩餘（Step38）
    "variant": dict | None,          # 變體不確定性摘要（推估明示）
    "variant_label": str | None,
    "exposed_total": int,            # 已曝光總張數
    "truncated_kinds": int,
  },
}
"""
from collections import Counter

from variant_model import (
    build_variant_profile, expected_remaining, profile_summary,
)

UNKNOWN_ARCHETYPE = "未知構築"
DEFAULT_MAX_SELF_ROWS = 18
DEFAULT_MAX_OPP_ROWS = 12

# Step 24: 職業 id -> 名稱（與 class_icon 模板編號一致）
CLASS_NAMES = {"1": "精靈", "2": "皇家", "3": "巫師", "4": "龍族",
               "5": "夜魔", "6": "主教", "7": "超越者"}
_CLASS_SOURCE_LABELS = {"icon": "徽章辨識",
                        "exposed_cards": "曝光卡推斷"}


def _observed_number(obs, key):
    """取觀測數值；<key>_ok 明確為 False 時視為未觀測回 None。"""
    if not isinstance(obs, dict) or obs.get(f"{key}_ok") is False:
        return None
    value = obs.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def detect_special_mode(obs: dict | None) -> dict:
    """單人/特殊模式判定（Step 24 純函式，tracker 與感知共用）。

    實機 BOSS 戰雙方血量 25、牌庫 45 張，與記牌器 40 張基準
    不一致。判定：任一血量觀測 >20（且 <=30）或任一牌庫張數
    OCR >40（且 <=60）。超出合理上限的值視為 OCR 誤讀不採信；
    <欄位>_ok=False 的欄位不採信。回傳 {special, reasons,
    label, note, my_hp, opp_hp, my_deck_count, opp_deck_count}；
    note 明示記牌仍以 40 張牌組計、不依顯示張數誤扣。
    """
    obs = obs or {}
    # 允許呼叫端以 observed_* / deck_count 別名傳入
    merged = dict(obs)
    for alias, key in (("observed_deck_count", "my_deck_count"),
                       ("deck_count", "my_deck_count"),
                       ("observed_opp_deck_count", "opp_deck_count")):
        if key not in merged and alias in merged:
            merged[key] = merged[alias]
            if f"{alias}_ok" in merged:
                merged[f"{key}_ok"] = merged[f"{alias}_ok"]
    my_hp = _observed_number(merged, "my_hp")
    opp_hp = _observed_number(merged, "opp_hp")
    my_deck = _observed_number(merged, "my_deck_count")
    opp_deck = _observed_number(merged, "opp_deck_count")
    reasons = []
    for name, hp in (("我方", my_hp), ("對手", opp_hp)):
        if hp is not None and 20 < hp <= 30:
            reasons.append(f"{name}血量{int(hp)}>20")
    for name, deck in (("我方", my_deck), ("對手", opp_deck)):
        if deck is not None and 40 < deck <= 60:
            reasons.append(f"{name}牌庫{int(deck)}>40")
    special = bool(reasons)
    note = None
    if special:
        shown = my_deck if (my_deck is not None
                            and 40 < my_deck <= 60) else None
        if shown is not None:
            note = (f"牌庫顯示{int(shown)}，記牌以40張牌組計"
                    "（單人/特殊模式，不誤扣）")
        else:
            note = "單人/特殊模式：記牌以40張牌組計，不誤扣"
    return {
        "special": special,
        # Step 25C: latch 狀態由感知層填入（純函式恆 False）
        "latched": False,
        "reasons": reasons,
        "label": "單人/特殊模式" if special else None,
        "note": note,
        "my_hp": my_hp, "opp_hp": opp_hp,
        "my_deck_count": my_deck, "opp_deck_count": opp_deck,
    }


def _has_kana(text):
    return any("\u3040" <= c <= "\u30ff" for c in str(text or ""))


def _display_name(info, cid):
    """顯示名優先中文（Step 20）：cards.json 部分卡 name 為日文
    （crawl 語言混雜），若任一欄位有非假名名稱優先使用；
    只有日文名時才顯示日文，不捏造中文譯名。"""
    candidates = []
    for key in ("name_zh", "name_cht", "name_tw", "card_name",
                "name", "name_ja"):
        value = (info or {}).get(key)
        if value and str(value) not in candidates:
            candidates.append(str(value))
    for name in candidates:
        if not _has_kana(name):
            return name
    return candidates[0] if candidates else f"卡片{cid}"


def _card_name_cost(cid, card, card_lookup):
    info = card if isinstance(card, dict) else None
    lookup_info = card_lookup.get(cid) if card_lookup else None
    # 代表卡與 lookup 皆檢查，中文名優先（Step 20）
    merged = {}
    if isinstance(lookup_info, dict):
        merged.update(lookup_info)
    if isinstance(info, dict):
        merged.update(info)
        # info 的日文名不可蓋掉 lookup 的中文名
        if _has_kana(info.get("name")) and isinstance(lookup_info, dict) \
                and not _has_kana(lookup_info.get("name")):
            merged["name"] = lookup_info.get("name")
    info = merged or None
    if isinstance(info, dict):
        name = _display_name(info, cid)
        try:
            cost = int(info.get("cost", 0))
        except (TypeError, ValueError):
            cost = 0
        return str(name), cost
    return f"卡片{cid}", 0


def _build_self_section(remaining_cards, card_lookup, max_rows,
                        deck_imported=True, hand_observed=True,
                        special_mode=None, unknown_deduction=0,
                        opp_unidentified=0):
    """remaining_cards: 剩餘牌庫的卡片 dict 清單（每張一筆）或 id 清單。"""
    cards = list(remaining_cards or [])
    # Step30/31: 只有手牌未辨識佔位（unknown_hand/unit/空字串）
    # 推估佔牌庫張數，總數須扣除（明細為推估）。已知 id 的
    # 衍生卡（token/生成卡）不在牌組內、remaining 本就不扣，
    # 不得再以 unknown_deduction 誤扣（Gemini 審查 Step29-30 #1）。
    unknown_deduction = max(0, int(unknown_deduction or 0))
    total = max(0, len(cards) - unknown_deduction)
    counts = Counter()
    representative = {}
    for card in cards:
        if isinstance(card, dict):
            cid = str(card.get("id", "unknown"))
            representative.setdefault(cid, card)
        elif card is None:
            continue
        else:
            cid = str(card)
        counts[cid] += 1

    rows = []
    for cid, count in counts.items():
        name, cost = _card_name_cost(cid, representative.get(cid), card_lookup)
        rows.append({
            "id": cid,
            "name": name,
            "cost": cost,
            "count": count,
            # 下一抽抽到此卡的機率 = 剩餘張數 / 牌庫總數
            "next_draw_prob": (count / total) if total > 0 else 0.0,
        })
    rows.sort(key=lambda r: (r["cost"], r["name"], r["id"]))

    truncated = rows[max_rows:] if max_rows is not None else []
    return {
        "total_remaining": total,
        "rows": rows[:max_rows] if max_rows is not None else rows,
        "truncated_kinds": len(truncated),
        "truncated_cards": sum(r["count"] for r in truncated),
        # Step 7: 未匯入牌組時 remaining 為組牌池推估，面板須標示
        "deck_imported": bool(deck_imported),
        "estimated": (not deck_imported) or unknown_deduction > 0,
        "unknown_deduction": unknown_deduction,
        "opp_unidentified": int(opp_unidentified or 0),
        # Step 20: 手牌尚未辨識時剩餘未扣手牌，面板須標示
        "hand_observed": bool(hand_observed),
        # Step 24: 單人/特殊模式（牌庫顯示 45 等）僅標示差異，
        # total_remaining 仍為 40 張牌組扣除手牌/seen 的結果，
        # 不依顯示張數放大或誤扣。
        "special_mode": bool((special_mode or {}).get("special")),
        "mode_label": (special_mode or {}).get("label"),
        "mode_note": (special_mode or {}).get("note"),
        "observed_deck_count": (special_mode or {}).get(
            "my_deck_count"),
    }


def _normalize_posteriors(posteriors):
    """接受 [(arch_dict, prob), ...] 或 [{name, probability/confidence,
    deck_ids}, ...]，回傳 [(arch_dict, prob), ...]（prob clamp 0~1）。"""
    normalized = []
    for item in posteriors or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            arch, prob = item
        elif isinstance(item, dict):
            arch = item
            prob = item.get("probability", item.get("confidence", 0.0))
        else:
            continue
        if not isinstance(arch, dict):
            continue
        try:
            prob = float(prob)
        except (TypeError, ValueError):
            prob = 0.0
        normalized.append((arch, max(0.0, min(1.0, prob))))
    return normalized


def _class_fields(opp_class_id=None, class_source=None,
                  class_uncertain=False):
    """Step 24 對手職業欄位：名稱/來源/不確定標記（純函式）。"""
    cid = str(opp_class_id) if opp_class_id is not None else "unknown"
    if cid not in CLASS_NAMES:
        return {"opp_class_id": "unknown", "opp_class_name": None,
                "class_source": None, "class_uncertain": False,
                "class_label": None}
    source_label = _CLASS_SOURCE_LABELS.get(class_source)
    label = f"對手職業：{CLASS_NAMES[cid]}"
    if source_label:
        label += f"（{source_label}）"
    if class_uncertain:
        label += "（不確定）"
    return {"opp_class_id": cid, "opp_class_name": CLASS_NAMES[cid],
            "class_source": class_source,
            "class_uncertain": bool(class_uncertain),
            "class_label": label}


def _build_opponent_section(posteriors, exposed_cards, card_lookup,
                            key_card_ids, max_rows,
                            opp_class_id=None, class_source=None,
                            class_uncertain=False):
    exposed = Counter()
    if exposed_cards:
        items = (exposed_cards.items()
                 if hasattr(exposed_cards, "items")
                 else Counter(str(c) for c in exposed_cards).items())
        for cid, qty in items:
            try:
                qty = int(qty)
            except (TypeError, ValueError):
                continue
            if qty > 0:
                exposed[str(cid)] += qty
    exposed_total = sum(exposed.values())

    posts = _normalize_posteriors(posteriors)
    if not posts:
        return {
            "archetype_name": UNKNOWN_ARCHETYPE,
            "confidence": None,
            "rows": [],
            "total_remaining": 0,
            "expected_total_remaining": 0.0,
            "variant": None,
            "variant_label": None,
            "exposed_total": exposed_total,
            "truncated_kinds": 0,
            "has_evidence": exposed_total > 0,
            **_class_fields(opp_class_id, class_source,
                            class_uncertain),
        }

    top_arch, confidence = max(posts, key=lambda x: x[1])
    # Step 7 防線：同名上限 3。belief 載入已 sanitize（Step 6），
    # 但面板組裝不信任來源——舊種子構築曾顯示 28 張同名關鍵牌。
    deck_counts = Counter(
        {cid: min(qty, 3) for cid, qty in Counter(
            str(cid) for cid in top_arch.get("deck_ids", [])).items()})
    # Step 38：變體 profile（inclusion/期望剩餘）。arch 已含
    # variant_model 摘要時仍重算完整分布；無變體資料為啟發式
    # 推估，variant_label 明示，不把代表構築當確定牌表。
    caps = {}
    if card_lookup:
        for cid in deck_counts:
            info = card_lookup.get(cid) or {}
            cap = info.get("deck_enabled_num")
            if cap:
                try:
                    caps[cid] = max(1, min(3, int(cap)))
                except (TypeError, ValueError):
                    pass
    profile = build_variant_profile(top_arch, card_caps=caps)
    variant = profile_summary(profile)
    profile_cards = profile.get("cards") or {}

    # 關鍵牌：呼叫端有指定 key_card_ids 時只列那些；未指定時列
    # 代表構築尚有剩餘的卡種 + 變體/flex 替代卡（期望剩餘
    # >=0.2 才列，避免面板被低機率替代卡淹沒）。
    if key_card_ids is not None:
        candidate_ids = [str(cid) for cid in key_card_ids]
    else:
        candidate_ids = list(deck_counts.keys())
        for cid, entry in profile_cards.items():
            if cid not in deck_counts and expected_remaining(
                    entry, exposed.get(cid, 0)) >= 0.2:
                candidate_ids.append(cid)

    rows = []
    total_remaining = 0
    expected_total = 0.0
    for cid in candidate_ids:
        in_deck = deck_counts.get(cid, 0)
        seen = exposed.get(cid, 0)
        remaining = max(0, in_deck - seen)
        total_remaining += remaining
        entry = profile_cards.get(cid)
        exp_remaining = expected_remaining(entry, seen) \
            if entry else float(remaining)
        expected_total += exp_remaining
        if remaining <= 0 and exp_remaining < 0.2:
            continue
        name, cost = _card_name_cost(cid, None, card_lookup)
        rows.append({
            "id": cid,
            "name": name,
            "cost": cost,
            "remaining": remaining,
            # Step 38：變體期望剩餘與 inclusion（彈性位標示）
            "expected_remaining": round(exp_remaining, 2),
            "inclusion_prob": (entry or {}).get("p_include"),
            "is_flex": bool((entry or {}).get("is_flex")),
            "exposed": seen,
        })
    rows.sort(key=lambda r: (r["cost"], r["name"], r["id"]))

    truncated = rows[max_rows:] if max_rows is not None else []
    return {
        "archetype_name": str(top_arch.get("name") or UNKNOWN_ARCHETYPE),
        "confidence": confidence,
        "rows": rows[:max_rows] if max_rows is not None else rows,
        "total_remaining": total_remaining,
        "expected_total_remaining": round(expected_total, 2),
        "variant": variant,
        "variant_label": variant.get("label"),
        "exposed_total": exposed_total,
        "truncated_kinds": len(truncated),
        # Step 20: 無曝光時 confidence 僅為 prior，面板須標示
        "has_evidence": exposed_total > 0,
        **_class_fields(opp_class_id, class_source, class_uncertain),
    }


def build_tracker_panel_data(remaining_cards=None, posteriors=None,
                             exposed_cards=None, card_lookup=None,
                             key_card_ids=None,
                             max_self_rows=DEFAULT_MAX_SELF_ROWS,
                             max_opp_rows=DEFAULT_MAX_OPP_ROWS,
                             deck_imported=True,
                             hand_observed=True,
                             special_mode=None,
                             observed_deck_count=None,
                             observed_opp_deck_count=None,
                             my_hp=None, opp_hp=None,
                             opp_class_id=None, class_source=None,
                             class_uncertain=False,
                             unknown_deduction=0,
                             opp_unidentified=0) -> dict:
    """組裝記牌器面板資料（純函式）。

    remaining_cards: 我方剩餘牌庫（卡片 dict 或 id 清單，每張一筆）。
    posteriors: belief.get_posteriors() 的 [(arch, prob), ...]，
        arch 需含 name 與 deck_ids；空清單視為未知構築。
    exposed_cards: 對手已曝光卡計數（Counter/dict 或 id 清單）。
    card_lookup: {card_id: card_dict}，供名稱/費用查詢（可為 db.cards）。
    key_card_ids: 指定要列出的對手關鍵牌 id；None 表示列全部剩餘卡種。
    空資料/未知構築一律回傳可直接顯示的結構，不 raise。
    Step 24: special_mode 為 detect_special_mode 結果（或以
    observed_deck_count/my_hp/opp_hp 直接判定）；特殊模式僅
    標示，不改變 40 張基準的剩餘計算。
    """
    if special_mode is None:
        special_mode = detect_special_mode({
            "my_deck_count": observed_deck_count,
            "opp_deck_count": observed_opp_deck_count,
            "my_hp": my_hp, "opp_hp": opp_hp})
    return {
        "self": _build_self_section(remaining_cards, card_lookup,
                                    max_self_rows,
                                    deck_imported=deck_imported,
                                    hand_observed=hand_observed,
                                    special_mode=special_mode,
                                    unknown_deduction=unknown_deduction,
                                    opp_unidentified=opp_unidentified),
        "opponent": _build_opponent_section(
            posteriors, exposed_cards, card_lookup, key_card_ids,
            max_opp_rows, opp_class_id=opp_class_id,
            class_source=class_source,
            class_uncertain=class_uncertain),
        "special_mode": special_mode,
    }


def build_from_managers(deck_mgr, belief, hand_ids=None, seen_ids=None,
                        card_lookup=None, key_card_ids=None,
                        special_mode=None) -> dict:
    """以 duck-typing 從 deck_mgr / belief 取資料組裝面板（main.py 使用）。

    任一來源缺漏或例外時以空資料降級顯示，不讓背景執行緒崩潰。
    """
    remaining = []
    # Step30: 手牌品質判定；Step31（Gemini 審查 #1）修正扣減
    # 語意：unknown_deduction 只計手牌未辨識佔位。已知 id 無論
    # 在 hand 或 seen、是否命中牌組，一律不扣——衍生卡不在
    # 牌組內，get_remaining_self_deck 本就不扣，再扣即誤扣
    # （衍生多的對局剩餘總數會系統性偏低）。邊界：unknown_hand
    # 也可能是未辨識的衍生卡，此時仍會多扣，屬推估範圍
    # （estimated=True 已標示）。
    hand_list = list(hand_ids or [])
    unknown_in_hand = sum(
        1 for c in hand_list
        if str(c) in ("unknown_hand", "unit", ""))
    hand_observed = hand_ids is not None and not (
        hand_list and unknown_in_hand > len(hand_list) / 2)
    unknown_deduction = unknown_in_hand
    try:
        if deck_mgr is not None:
            remaining = deck_mgr.get_remaining_self_deck(
                list(hand_ids or []), list(seen_ids or []))
    except Exception:
        remaining = []

    posteriors = []
    exposed = None
    try:
        if belief is not None:
            posteriors = belief.get_posteriors()
            exposed = getattr(belief, "exposed_cards", None)
    except Exception:
        posteriors, exposed = [], None

    if card_lookup is None:
        db = getattr(deck_mgr, "db", None) or getattr(belief, "db", None)
        card_lookup = getattr(db, "cards", None)

    # Step 7: 是否已匯入真實牌組（deck_mgr 無此屬性時以
    # active_deck_ids 判斷；皆缺視為未匯入，保守標示推估）
    deck_imported = getattr(deck_mgr, "has_imported_deck", None)
    if deck_imported is None:
        deck_imported = bool(getattr(deck_mgr, "active_deck_ids", None))

    # Step 24: 對手職業（徽章/曝光卡推斷）隨面板顯示來源與
    # 不確定標記；belief 缺欄位（舊物件）時降級 unknown。
    return build_tracker_panel_data(
        remaining_cards=remaining,
        posteriors=posteriors,
        exposed_cards=exposed,
        card_lookup=card_lookup,
        key_card_ids=key_card_ids,
        deck_imported=bool(deck_imported),
        hand_observed=hand_observed,
        special_mode=special_mode,
        opp_class_id=getattr(belief, "active_class_id", None),
        class_source=getattr(belief, "class_source", None),
        class_uncertain=bool(getattr(belief, "class_uncertain", False)),
        unknown_deduction=unknown_deduction,
        opp_unidentified=int(
            getattr(belief, "opp_unidentified_count", 0) or 0),
    )
