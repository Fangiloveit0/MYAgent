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

Step 27 換牌畫面校準（Nai 實機截圖）：新增多訊號計分
（CHANGE/KEEP 標題、中央提示、「決定」鈕文字+藍色、
行動順序面板）、先攻/後攻解析、格位空位分類與 overlay
卡位標記組裝，皆為純函式供感知層與 diag 共用。
"""
from collections import Counter

# 關鍵卡訊號：effects 抽牌/跳費（legacy）或 effects_v2 分支
# 含 draw/ramp/gain_evidence action（Step 27：證據連携皇家
# 的證據引擎與抽牌引擎同為前期關鍵卡）。只作「保留加分」，
# 不單獨決定保留高費卡。
def _is_engine_card(card: dict) -> bool:
    eff = card.get("effects") or {}
    if eff.get("draw", 0) > 0 or eff.get("ramp", 0) > 0:
        return True
    v2 = card.get("effects_v2") or {}
    for br in v2.get("branches", []):
        for act in br.get("actions", []):
            if act.get("action_type") in (
                    "draw", "ramp", "gain_evidence") \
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
    # Step 27: 中費（>=4）關鍵名額獨立計數。低費/3費引擎
    # 計 kept_key（A1 防稀有卡額外保留）但不佔中費名額，
    # 後攻仍可另留一張 5 費；4/5費引擎或稀有卡已保留時
    # 中費名額用掉，不再額外留 5 費。
    kept_mid_key = 0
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
            keep, reason = True, f"{cost}費抽牌/跳費/證據引擎，關鍵卡保留"
            kept_key += 1
            kept_mid_key += cost >= 4
            kept_three += cost == 3
        elif rare and cost <= key_cost_cap and kept_key < 1 \
                and kept_low >= 2 and three_ok and not duplicate:
            keep, reason = True, f"{cost}費牌組稀有核心卡，保留一張"
            kept_key += 1
            kept_mid_key += cost >= 4
            kept_three += cost == 3
        elif is_second and cost == 5 and not duplicate \
                and kept_low >= 2 and kept_mid_key < 1:
            # Step 27 證據連携皇家原則：5 費以上原則換掉，
            # 但後攻多一張牌+額外 PP，前期曲線已保留 2 張
            # （<=3 費）時可留一張 5 費銜接中盤；曲線未足
            # 或先手則換掉找低費。中費名額保證只留一張
            # 中高費（4/5費引擎/稀有已佔名額時不再額外留；
            # 3費證據引擎不佔中費名額）。
            keep, reason = True, "後攻曲線已足，保留一張5費"
            kept_key += 1
            kept_mid_key += 1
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


# ---------------------------------------------------------------------------
# Step 27: 換牌畫面多訊號偵測（純函式）
#
# 舊偵測（module_5.detect_mulligan_phase）要求雙方血量相等、
# 手牌張數 4/5、結束回合鈕未亮藍且「決定」鈕 ROI OCR 命中，
# 但舊 ROI 在畫面中央下方（實機決定鈕在右側）、換牌畫面未必
# 有血量/手牌資訊列、且決定鈕與結束回合鈕 ROI 重疊會觸發
# is_my_turn——三重不符使偵測從未觸發。新偵測改以換牌畫面
# 本身的專屬元素計分，不依賴對局 HUD：
#   CHANGE 標題 2 / KEEP 標題 2 / 中央提示 2 /
#   「決定」鈕文字 2 / 決定鈕藍色比例 1 / 行動順序面板 1
# 總分 >=5 認定。任一 OCR 漏讀仍可由其餘訊號補足；一般對局
# 只有結束回合鈕藍色（且文字含「結束」時藍色不計分）至多
# 1 分，選單無標題/提示，皆不會誤判。
# ---------------------------------------------------------------------------
MULLIGAN_SIGNAL_WEIGHTS = {
    "change_title": 2.0,
    "keep_title": 2.0,
    "prompt": 2.0,
    "decide_text": 2.0,
    "decide_blue": 1.0,
    "order_panel": 1.0,
}
MULLIGAN_SCORE_THRESHOLD = 5.0
# 決定圓鈕（直徑約 200px）佔 ROI（200x220）面積約七成，
# 扣文字/圖示後藍色比例預期 >0.3；門檻取 0.20 保守，
# diag 印出實際比例供實機微調。
MULLIGAN_BLUE_RATIO_THRESHOLD = 0.20

_PROMPT_KEYWORDS = ("交換", "移至上方", "上方框", "請將")
_ORDER_KEYWORDS = ("行動順序", "先攻", "後攻", "先手", "後手")


def _norm_ocr_text(text) -> str:
    return "".join(str(text or "").split())


def parse_turn_order(text) -> bool | None:
    """解析行動順序面板文字：後攻/後手回 True（is_second）、
    先攻/先手回 False、讀不到或兩者並存（歧義）回 None。"""
    s = _norm_ocr_text(text)
    second = "後攻" in s or "後手" in s
    first = "先攻" in s or "先手" in s
    if second == first:
        return None
    return second


def score_mulligan_signals(obs: dict) -> dict:
    """換牌畫面多訊號計分（純函式）。

    obs: {change_title_text, keep_title_text, prompt_text,
          decide_text, decide_blue_ratio, order_text}
    回傳 {is_mulligan, score, max_score, threshold, signals,
          is_second（行動順序解析，None=未知）}。
    """
    obs = obs or {}
    change = _norm_ocr_text(obs.get("change_title_text")).upper()
    keep = _norm_ocr_text(obs.get("keep_title_text")).upper()
    prompt = _norm_ocr_text(obs.get("prompt_text"))
    decide = _norm_ocr_text(obs.get("decide_text"))
    order = _norm_ocr_text(obs.get("order_text"))
    try:
        blue_ratio = float(obs.get("decide_blue_ratio") or 0.0)
    except (TypeError, ValueError):
        blue_ratio = 0.0
    signals = {
        "change_title": "CHANGE" in change,
        "keep_title": "KEEP" in keep,
        "prompt": any(kw in prompt for kw in _PROMPT_KEYWORDS),
        "decide_text": ("決定" in decide or "確定" in decide)
                       and "結束" not in decide,
        # 一般對局結束回合鈕與決定鈕 ROI 重疊：文字讀到
        # 「結束」時藍色歸因於結束回合鈕，不計換牌分。
        "decide_blue": blue_ratio >= MULLIGAN_BLUE_RATIO_THRESHOLD
                       and "結束" not in decide,
        "order_panel": any(kw in order for kw in _ORDER_KEYWORDS),
    }
    score = sum(MULLIGAN_SIGNAL_WEIGHTS[k]
                for k, hit in signals.items() if hit)
    return {
        "is_mulligan": score >= MULLIGAN_SCORE_THRESHOLD,
        "score": score,
        "max_score": sum(MULLIGAN_SIGNAL_WEIGHTS.values()),
        "threshold": MULLIGAN_SCORE_THRESHOLD,
        "signals": signals,
        "is_second": parse_turn_order(order),
    }


def expected_mulligan_count(is_second) -> int | None:
    """先攻起手 4 張、後攻 5 張；先後手未知回 None。"""
    if is_second is None:
        return None
    return 5 if is_second else 4


# 格位空位分類門檻（未實機校準，diag 印統計供微調）：
# 卡圖（插畫+卡框+文字）灰階標準差與邊緣密度明顯高於
# 空格（半透明暗框+背景）。std>=28 或 edge>=0.10 認定
# 有卡；std<12 且 edge<0.03 認定空位；其間為 uncertain，
# 感知層以卡名 OCR 是否命中裁決，無卡名時保守視為
# 有卡未辨識（不顯示建議），避免把漏讀的卡當空位而
# 用殘缺手牌給建議。
SLOT_OCCUPIED_STD = 28.0
SLOT_OCCUPIED_EDGE = 0.10
SLOT_EMPTY_STD = 12.0
SLOT_EMPTY_EDGE = 0.03


def classify_slot_occupancy(stats: dict) -> str:
    """依格位影像統計分類：occupied / empty / uncertain。

    stats: {std, edge_density}（感知層以 numpy 計算）。
    統計缺失回 uncertain（不臆測空位）。
    """
    if not stats:
        return "uncertain"
    try:
        std = float(stats.get("std"))
        edge = float(stats.get("edge_density"))
    except (TypeError, ValueError):
        return "uncertain"
    if std >= SLOT_OCCUPIED_STD or edge >= SLOT_OCCUPIED_EDGE \
            or (std >= 18.0 and edge >= 0.05):
        return "occupied"
    if std < SLOT_EMPTY_STD and edge < SLOT_EMPTY_EDGE:
        return "empty"
    return "uncertain"


def build_mulligan_marks(advice: dict, slots: list) -> list:
    """把建議對齊到格位，組 overlay 卡位標記（純函式）。

    slots 為已佔據格清單（與 advice 手牌順序一致），每筆
    含 zone/index/box。回傳 [{box, zone, slot_index, keep,
    label（保留/換掉）, reason, name, cost}]；advice 或
    slots 缺失/長度不符回空清單（不畫錯位標記）。
    """
    if not advice or not slots:
        return []
    cards = advice.get("cards") or []
    if len(cards) != len(slots):
        return []
    marks = []
    for card, slot in zip(cards, slots):
        if not slot or not slot.get("box"):
            return []
        keep = bool(card.get("keep"))
        marks.append({
            "box": tuple(slot["box"]),
            "zone": slot.get("zone"),
            "slot_index": slot.get("index"),
            "keep": keep,
            "label": "保留" if keep else "換掉",
            "reason": card.get("reason", ""),
            "name": card.get("name", "?"),
            "cost": card.get("cost", 0),
        })
    return marks
