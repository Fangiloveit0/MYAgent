"""Step 17：換牌（mulligan）建議，規則式純函式。

依使用中牌組費用曲線與先後手，給出每張起始手牌的保留/換掉
建議與理由。原則（不臆測卡片強度，只用費用曲線與通用訊號）：
- 低費曲線優先：先手 4 張、後手 5 張（+額外 PP），確保前
  2-3 回合有牌可打，避免前期空過。
- 關鍵卡保留：低費抽牌/跳費引擎、或牌組中稀有（1-2 張）的
  中費核心卡，後手可保留一張；引擎卡計入關鍵卡名額。
- 曲線保留有上限（Step 21 A1）：低費曲線至多保留 3 張、
  3 費至多保留 2 張，多出的低費換找中費/關鍵卡。
- 高費（>=6）與重複中高費一律換掉；同名第二張以上中費換掉，
  重複 3 費不以補曲線/稀有理由救回。
- 牌組曲線本身偏高（低費卡稀少）時放寬保留門檻，避免把
  唯一能打的牌換掉換回更差的曲線。

無法確定時回 None（不顯示建議）：手牌張數非 4/5、含未辨識
卡、無使用中牌組。先後手由手牌張數判定（先手 4、後手 5），
呼叫端也可明確傳入 is_second。
"""
from collections import Counter

# 關鍵卡訊號：effects 抽牌/跳費（legacy）或 effects_v2 分支
# 含 draw/ramp action。只作「保留加分」，不單獨決定保留高費卡。
def _is_engine_card(card: dict) -> bool:
    eff = card.get("effects") or {}
    if eff.get("draw", 0) > 0 or eff.get("ramp", 0) > 0:
        return True
    v2 = card.get("effects_v2") or {}
    for br in v2.get("branches", []):
        for act in br.get("actions", []):
            if act.get("action_type") in ("draw", "ramp") \
                    and act.get("value", 0) > 0:
                return True
    return False


def deck_curve(deck_cards: list) -> dict:
    """牌組費用曲線統計（純函式）：各費用張數與低費占比。"""
    costs = [int(c.get("cost", 0)) for c in deck_cards or []]
    total = len(costs)
    return {
        "total": total,
        "by_cost": dict(sorted(Counter(costs).items())),
        "low_cost": sum(1 for c in costs if c <= 2),
        "low_ratio": (sum(1 for c in costs if c <= 2) / total
                      if total else 0.0),
        "avg_cost": (sum(costs) / total) if total else 0.0,
    }


def advise_mulligan(hand_cards: list, deck_cards: list,
                    is_second: bool = None) -> dict | None:
    """回傳換牌建議 dict；條件不足回 None（不顯示、不臆測）。

    hand_cards: 起始手牌卡 dict 清單（4 或 5 張，皆已辨識）。
    deck_cards: 使用中牌組完整 40 張卡 dict 清單。
    回傳 {is_second, keep:[idx], replace:[idx],
          cards:[{index,name,cost,keep,reason}], curve, summary}
    """
    hand = list(hand_cards or [])
    deck = list(deck_cards or [])
    if len(hand) not in (4, 5) or len(deck) < 20:
        return None
    if any(not c or c.get("id") in (None, "unknown_hand")
           for c in hand):
        return None
    if is_second is None:
        is_second = len(hand) == 5
    curve = deck_curve(deck)
    deck_counts = Counter(str(c.get("id")) for c in deck)
    # 曲線偏高（<=2 費占比 <25%）時放寬：3 費視同低費保留
    low_threshold = 3 if curve["low_ratio"] < 0.25 else 2
    # 後手有額外 PP 與多一張牌，可保留一張中費關鍵卡
    key_cost_cap = 5 if is_second else 4

    decisions = []
    kept_low = 0
    kept_key = 0
    kept_three = 0
    seen_counts = Counter()
    # 先依費用由低至高評估保留名額，輸出仍依手牌原順序；
    # 同費用引擎卡優先佔名額（Step 21 A1 上限下先保引擎）。
    order = sorted(
        range(len(hand)),
        key=lambda i: (int(hand[i].get("cost", 0)),
                       0 if _is_engine_card(hand[i]) else 1, i))
    verdict = {}
    for idx in order:
        card = hand[idx]
        cost = int(card.get("cost", 0))
        cid = str(card.get("id"))
        seen_counts[cid] += 1
        duplicate = seen_counts[cid] > 1
        engine = _is_engine_card(card)
        rare = deck_counts.get(cid, 0) <= 2
        # Step 21 A1 保留上限：曲線保留 kept_low<=3、3 費保留
        # 至多 2 張（不論以曲線/引擎/稀有理由保留皆計入）；
        # 引擎卡不論走哪個分支保留都計 kept_key，關鍵卡名額
        # （kept_key<1）不再被低費引擎繞過；重複 3 費不被
        # 「補足曲線」或稀有分支救回。
        three_ok = cost != 3 or kept_three < 2
        if cost <= low_threshold and kept_low < 3 and three_ok \
                and not (duplicate and cost >= 3):
            keep, reason = True, f"{cost}費低費曲線，前期可打"
            kept_low += 1
            kept_three += cost == 3
            kept_key += bool(engine)
        elif cost <= 3 and kept_low < 2 and three_ok \
                and not (duplicate and cost >= 3):
            keep, reason = True, f"{cost}費補足前期曲線"
            kept_low += 1
            kept_three += cost == 3
            kept_key += bool(engine)
        elif engine and cost <= key_cost_cap and not duplicate \
                and kept_key < 1 and three_ok \
                and not (cost <= low_threshold and kept_low >= 3):
            keep, reason = True, f"{cost}費抽牌/跳費引擎，關鍵卡保留"
            kept_key += 1
            kept_three += cost == 3
        elif rare and cost <= key_cost_cap and kept_key < 1 \
                and kept_low >= 2 and three_ok and not duplicate:
            keep, reason = True, f"{cost}費牌組稀有核心卡，保留一張"
            kept_key += 1
            kept_three += cost == 3
        elif cost >= 6:
            keep, reason = False, f"{cost}費過高，前期無法打出"
        elif duplicate:
            keep, reason = False, f"同名重複（{cost}費），換找曲線"
        elif cost == 3 and kept_three >= 2:
            keep, reason = False, "3費已保留2張，換找曲線"
        elif cost <= low_threshold and kept_low >= 3:
            keep, reason = False, "低費曲線已保留3張，換找中費"
        elif cost >= 5 and not is_second:
            keep, reason = False, f"先手{cost}費太慢，換找低費"
        else:
            keep, reason = False, f"{cost}費非前期所需，換找低費曲線"
        verdict[idx] = (keep, reason)

    # 保底：全換光風險高，若一張都不保留，保留最低費一張
    if not any(k for k, _ in verdict.values()):
        idx = order[0]
        verdict[idx] = (True, "保底保留最低費，避免全換")

    cards = []
    for idx, card in enumerate(hand):
        keep, reason = verdict[idx]
        cards.append({
            "index": idx,
            "name": card.get("name", "?"),
            "cost": int(card.get("cost", 0)),
            "keep": keep,
            "reason": reason,
        })
        decisions.append(keep)
    keep_idx = [c["index"] for c in cards if c["keep"]]
    replace_idx = [c["index"] for c in cards if not c["keep"]]
    side = "後手" if is_second else "先手"
    summary = (f"換牌建議（{side}）：保留 {len(keep_idx)} 張、"
               f"換掉 {len(replace_idx)} 張")
    return {
        "is_second": bool(is_second),
        "keep": keep_idx,
        "replace": replace_idx,
        "cards": cards,
        "curve": curve,
        "summary": summary,
    }
