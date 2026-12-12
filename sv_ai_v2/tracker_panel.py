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
    "total_remaining": int,          # 該構築尚未交出的總張數
    "exposed_total": int,            # 已曝光總張數
    "truncated_kinds": int,
  },
}
"""
from collections import Counter

UNKNOWN_ARCHETYPE = "未知構築"
DEFAULT_MAX_SELF_ROWS = 18
DEFAULT_MAX_OPP_ROWS = 12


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
                        deck_imported=True, hand_observed=True):
    """remaining_cards: 剩餘牌庫的卡片 dict 清單（每張一筆）或 id 清單。"""
    cards = list(remaining_cards or [])
    total = len(cards)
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
        "estimated": not deck_imported,
        # Step 20: 手牌尚未辨識時剩餘未扣手牌，面板須標示
        "hand_observed": bool(hand_observed),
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


def _build_opponent_section(posteriors, exposed_cards, card_lookup,
                            key_card_ids, max_rows):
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
            "exposed_total": exposed_total,
            "truncated_kinds": 0,
            "has_evidence": exposed_total > 0,
        }

    top_arch, confidence = max(posts, key=lambda x: x[1])
    # Step 7 防線：同名上限 3。belief 載入已 sanitize（Step 6），
    # 但面板組裝不信任來源——舊種子構築曾顯示 28 張同名關鍵牌。
    deck_counts = Counter(
        {cid: min(qty, 3) for cid, qty in Counter(
            str(cid) for cid in top_arch.get("deck_ids", [])).items()})

    # 關鍵牌：呼叫端有指定 key_card_ids 時只列那些；未指定時列出該構築
    # 全部尚有剩餘的卡種（依費用排序，過長截斷）。
    if key_card_ids is not None:
        candidate_ids = [str(cid) for cid in key_card_ids]
    else:
        candidate_ids = list(deck_counts.keys())

    rows = []
    total_remaining = 0
    for cid in candidate_ids:
        in_deck = deck_counts.get(cid, 0)
        seen = exposed.get(cid, 0)
        remaining = max(0, in_deck - seen)
        total_remaining += remaining
        if remaining <= 0:
            continue
        name, cost = _card_name_cost(cid, None, card_lookup)
        rows.append({
            "id": cid,
            "name": name,
            "cost": cost,
            "remaining": remaining,
            "exposed": seen,
        })
    rows.sort(key=lambda r: (r["cost"], r["name"], r["id"]))

    truncated = rows[max_rows:] if max_rows is not None else []
    return {
        "archetype_name": str(top_arch.get("name") or UNKNOWN_ARCHETYPE),
        "confidence": confidence,
        "rows": rows[:max_rows] if max_rows is not None else rows,
        "total_remaining": total_remaining,
        "exposed_total": exposed_total,
        "truncated_kinds": len(truncated),
        # Step 20: 無曝光時 confidence 僅為 prior，面板須標示
        "has_evidence": exposed_total > 0,
    }


def build_tracker_panel_data(remaining_cards=None, posteriors=None,
                             exposed_cards=None, card_lookup=None,
                             key_card_ids=None,
                             max_self_rows=DEFAULT_MAX_SELF_ROWS,
                             max_opp_rows=DEFAULT_MAX_OPP_ROWS,
                             deck_imported=True,
                             hand_observed=True) -> dict:
    """組裝記牌器面板資料（純函式）。

    remaining_cards: 我方剩餘牌庫（卡片 dict 或 id 清單，每張一筆）。
    posteriors: belief.get_posteriors() 的 [(arch, prob), ...]，
        arch 需含 name 與 deck_ids；空清單視為未知構築。
    exposed_cards: 對手已曝光卡計數（Counter/dict 或 id 清單）。
    card_lookup: {card_id: card_dict}，供名稱/費用查詢（可為 db.cards）。
    key_card_ids: 指定要列出的對手關鍵牌 id；None 表示列全部剩餘卡種。
    空資料/未知構築一律回傳可直接顯示的結構，不 raise。
    """
    return {
        "self": _build_self_section(remaining_cards, card_lookup,
                                    max_self_rows,
                                    deck_imported=deck_imported,
                                    hand_observed=hand_observed),
        "opponent": _build_opponent_section(posteriors, exposed_cards,
                                            card_lookup, key_card_ids,
                                            max_opp_rows),
    }


def build_from_managers(deck_mgr, belief, hand_ids=None, seen_ids=None,
                        card_lookup=None, key_card_ids=None) -> dict:
    """以 duck-typing 從 deck_mgr / belief 取資料組裝面板（main.py 使用）。

    任一來源缺漏或例外時以空資料降級顯示，不讓背景執行緒崩潰。
    """
    remaining = []
    hand_observed = hand_ids is not None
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

    return build_tracker_panel_data(
        remaining_cards=remaining,
        posteriors=posteriors,
        exposed_cards=exposed,
        card_lookup=card_lookup,
        key_card_ids=key_card_ids,
        deck_imported=bool(deck_imported),
        hand_observed=hand_observed,
    )
