from enum import Enum, auto
import threading
import time
from contextlib import nullcontext
import re
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from config import (
    ROI_MAP, HSV_GREEN_GLOW, HSV_RED_COST, HSV_PURPLE_SEVO,
    HSV_EP_ORB, HSV_SEP_ORB, HSV_END_TURN_BLUE, HSV_ATK_BADGE_BLUE,
    HSV_MULLIGAN_BLUE,
    LEADER_HP_MAX, DECK_COUNT_MAX,
    board_slot_boxes, hand_slot_boxes, hand_banner_x2,
    mulligan_slot_boxes,
)
from tracker_panel import detect_special_mode
from module_1_database import (
    CardDatabase, card_name_similarity, clean_ocr_card_name,
)
from module_2_simulator import SVHeadlessEnv, Follower
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker

# Step 1 計數器合理上限（防 OCR 雜訊塞入巨量值污染張量）
MAX_EP = 2
MAX_SEP = 2
MAX_COMBO = 9
MAX_EARTH_SIGILS = 99  # Step137：土之印為護符攜帶數，可遠超場地格數
MAX_GRAVEYARD = 40
# Step 24: 單人/特殊模式血量上限（實機 25；一般對戰 20）
MAX_LEADER_HP = LEADER_HP_MAX
# Step 25C（Gemini 審查採納 9+10、補充 A/B）：特殊模式 latch
# 只接受確認訊號——血量 >20 連續 SPECIAL_HP_CONFIRM_TICKS tick
# 或牌庫兩 tick 確認值 >40；確認後一局內保持至離開對局重置，
# 不因血量/牌庫降回門檻消失。牌庫確認值在連續未再確認
# DECK_CONFIRMED_MAX_AGE tick 後過期（顯示不再用陳舊張數）。
SPECIAL_HP_CONFIRM_TICKS = 2
DECK_CONFIRMED_MAX_AGE = 3


def parse_deck_count_text(text) -> tuple[int | None, bool]:
    """解析牌庫張數 OCR（Step 24 純函式）：1-2 位數字、0..60。

    超出範圍（如誤讀三位數）回 (None, False) 不 clamp 假裝
    合理值；牌庫數僅供特殊模式標示/對局訊號，不參與記牌。
    """
    digits = "".join(c for c in str(text or "") if c.isdigit())
    if not digits or len(digits) > 2:
        return None, False
    value = int(digits)
    if not 0 <= value <= DECK_COUNT_MAX:
        return None, False
    return value, True


def clamp_int(value, lo: int, hi: int, fallback: int = 0) -> int:
    """將任意輸入安全轉為 [lo, hi] 內的 int；None/非數值回傳 fallback。"""
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return max(lo, min(hi, int(fallback)))


def parse_ocr_int(text, fallback: int, lo: int, hi: int) -> tuple[int, bool]:
    """從 OCR 文字解析整數。成功回 (clamp 後的值, True)；
    無數字/空值回 (fallback, False)，呼叫端據此標記低信心。"""
    if text is None:
        return clamp_int(fallback, lo, hi), False
    digits = "".join(c for c in str(text) if c.isdigit())
    if not digits:
        return clamp_int(fallback, lo, hi), False
    return clamp_int(int(digits), lo, hi), True


def parse_hand_cost_text(text) -> int | None:
    """解析費用圓圈 OCR 文字為 0..10 的費用（Step 11，純函式）。

    只接受 1-2 位數字且值 <=10；「30」等誤讀（牌庫數混入）
    或無數字回 None，不猜測。費用僅供卡名歧義消歧，讀不到
    時辨識退回純卡名比對，不影響既有路徑。
    """
    digits = "".join(c for c in str(text or "") if c.isdigit())
    if not digits or len(digits) > 2:
        return None
    value = int(digits)
    return value if 0 <= value <= 10 else None


def prepare_ocr_image(img: np.ndarray, min_height: int = 90,
                      scale: int = 3) -> np.ndarray:
    """數字 ROI 送 OCR 前的前處理：小圖放大 scale 倍（共用邏輯）。

    實機校準圖驗證：HP/PP/墓地等小數字裁切放大 3 倍後 RapidOCR
    可穩定讀出；calibrator 與感知層共用此函式，避免兩處分歧。
    """
    if img is None or getattr(img, "size", 0) == 0:
        return img
    h, w = img.shape[:2]
    if h >= min_height or h == 0 or w == 0:
        return img
    try:
        return cv2.resize(img, (w * scale, h * scale),
                          interpolation=cv2.INTER_CUBIC)
    except Exception:
        try:
            return cv2.resize(img, (w * scale, h * scale))
        except Exception:
            return img


def join_ocr_segments(res) -> str | None:
    """合併 RapidOCR 多段結果（依文字框左緣 x 排序）。

    PP 牌常被切成「1」「/1」兩段，只取第一段會遺失 max PP；
    合併後得到「1/1」供 parse_pp_text 解析。空結果回 None。
    """
    if not res:
        return None
    segments = []
    for item in res:
        try:
            box, text = item[0], item[1]
            x = min(float(pt[0]) for pt in box)
        except (IndexError, TypeError, ValueError):
            continue
        if text:
            segments.append((x, str(text)))
    if not segments:
        return None
    segments.sort(key=lambda t: t[0])
    return "".join(text for _, text in segments)


def _upscale_pad(img: np.ndarray, scale: int = 4,
                 pad: int = 16, pad_value: int = 0) -> np.ndarray:
    """numpy 放大 + 邊框填充（不依賴 cv2，stub 環境亦可跑）。

    RapidOCR 的文字偵測對貼邊文字不友善：手牌張數 ROI 緊貼
    數字（Step 8 ROI 僅約 37x75px），偵測框容易被裁掉而讀不到
    或誤讀。放大後四周留邊是小數字 OCR 的關鍵修正。
    """
    arr = np.asarray(img)
    if arr.size == 0:
        return arr
    big = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    pad_width = [(pad, pad), (pad, pad)]
    if big.ndim == 3:
        pad_width.append((0, 0))
    return np.pad(big, pad_width, mode="constant",
                  constant_values=pad_value)


def hand_count_ocr_variants(img: np.ndarray) -> list:
    """手牌張數數字（白字深底小數字）的多種 OCR 前處理（Step 9）。

    回傳 [(策略名, 影像)]：
    - padded：4x 放大 + 深色邊框（保留原白字深底）
    - inverted：灰階反色二值化（黑字白底）+ 白邊框，RapidOCR
      對一般文件式黑字白底通常更穩
    - original：既有 prepare_ocr_image（3x cubic 放大）對照組
    三者投票取眾數，避免單一前處理誤讀（6 誤讀 9）或漏讀
    就整體退回易高估的費用錨點計數。
    """
    if img is None or getattr(img, "size", 0) == 0:
        return []
    variants = [("padded", _upscale_pad(img, 4, 16, 0))]
    try:
        gray = (img.mean(axis=2) if img.ndim == 3
                else np.asarray(img, dtype=float))
        # 白字（亮）→ 黑字：以中間亮度二值化後反色
        binary = np.where(gray > 140, 0, 255).astype(np.uint8)
        variants.append(("inverted", _upscale_pad(binary, 4, 16, 255)))
    except Exception:
        pass
    variants.append(("original", prepare_ocr_image(img)))
    return variants


def count_banner_clusters(column_scores, min_width: int = 35,
                          max_gap: int = 8,
                          min_center_gap: int = 90) -> int:
    """由卡名橫幅帶的逐欄文字分數數出手牌張數（純函式）。

    column_scores 為每欄「白色文字像素比例」；>0.04 視為文字欄。
    文字欄群集（允許 max_gap 欄的筆畫間隙）寬度達 min_width
    才算一張卡的橫幅（費用圓圈數字群集較窄、與橫幅相鄰通常
    合併為同一群）；中心距 < min_center_gap 的群集合併，避免
    一張卡的卡名被斷成兩群高估。
    """
    scores = column_scores if column_scores is not None else []
    cols = [i for i, s in enumerate(scores) if s > 0.04]
    if not cols:
        return 0
    clusters = []
    start = prev = cols[0]
    for c in cols[1:]:
        if c - prev > max_gap + 1:
            clusters.append((start, prev))
            start = c
        prev = c
    clusters.append((start, prev))
    centers = [(a + b) / 2 for a, b in clusters
               if b - a + 1 >= min_width]
    merged = []
    for cx in centers:
        if not merged or cx - merged[-1] >= min_center_gap:
            merged.append(cx)
    return min(9, len(merged))


def choose_hand_count(ocr_votes, anchors: int = 0,
                      banner: int | None = None) -> tuple[int, bool, str]:
    """手牌張數多策略投票（Step 9，純函式）。

    策略與權重：張數 OCR 多前處理眾數（>=2 票一致權重 2，
    單票權重 1）、費用圓圈錨點（權重 1，易因卡圖綠光高估）、
    卡名橫幅群集（權重 1）。同分時優先序 OCR > 橫幅 > 錨點。
    回傳 (count, ok, source)；ok 表示 OCR 多數一致或三策略
    全一致（高信心），source 為 "ocr"/"vote"/"banner"/
    "anchors"/"none"。全策略皆無結果回 (0, False, "none")，
    不假設滿額 9 張。
    """
    votes = [int(v) for v in (ocr_votes or [])
             if v is not None and 0 <= int(v) <= 9]
    ocr_mode, ocr_agree = None, 0
    if votes:
        ocr_mode = max(set(votes), key=votes.count)
        ocr_agree = votes.count(ocr_mode)
    weights: dict[int, float] = {}
    priority: dict[int, int] = {}

    def add(value, weight, prio):
        if value is None:
            return
        value = int(value)
        if not 0 <= value <= 9:
            return
        weights[value] = weights.get(value, 0) + weight
        priority[value] = max(priority.get(value, 0), prio)

    if ocr_mode is not None:
        add(ocr_mode, 2 if ocr_agree >= 2 else 1, 3)
    if banner:
        add(banner, 1, 2)
    if anchors:
        add(anchors, 1, 1)
    if not weights:
        # OCR 一致讀到 0（空手）也走上面 weights；到這裡代表
        # 三策略皆無任何訊號。
        return 0, False, "none"
    count = max(weights, key=lambda v: (weights[v], priority[v]))
    unanimous = (ocr_mode == count and banner == count
                 and anchors == count)
    ok = bool(unanimous or (count == ocr_mode and ocr_agree >= 2))
    supporters = sum([count == ocr_mode and ocr_mode is not None,
                      bool(banner) and count == banner,
                      bool(anchors) and count == anchors])
    if supporters >= 2:
        source = "vote"
    elif count == ocr_mode:
        source = "ocr"
    elif count == banner and banner:
        source = "banner"
    else:
        source = "anchors"
    return count, ok, source


def parse_pp_text(text) -> tuple[int, int, bool]:
    """解析 PP OCR 文字為 (cur_pp, max_pp, ok)。

    容忍斜線被誤讀為其他字元（如「0D/1」）：取文字中前兩個整數。
    無法取得兩個整數時回 (0, 0, False)。
    """
    nums = [int(n) for n in re.findall(r"\d+", str(text or ""))]
    if len(nums) == 1:
        # 斜線被誤讀為「1」時整段黏成一個數字，如實機圖「0/6」讀成
        # 「016」：三位數且中間為 1 時拆為 cur/max；「1010」視為 10/10。
        digits = re.findall(r"\d+", str(text or ""))[0]
        if len(digits) == 3 and digits[1] == "1":
            cur, max_pp = int(digits[0]), int(digits[2])
            if 1 <= max_pp <= 10 and cur <= max_pp:
                return cur, max_pp, True
        if digits == "1010":
            return 10, 10, True
        return 0, 0, False
    if len(nums) < 2:
        return 0, 0, False
    cur = clamp_int(nums[0], 0, 10)
    max_pp = clamp_int(nums[1], 0, 10)
    return cur, max_pp, True


def count_lit_orbs(color_ratios: list[float], threshold: float = 0.18) -> int:
    """依每個菱形中心區的亮色比例計算亮起數（純函式，可測試）。

    門檻 0.18 依第二輪實機量測：亮起 EP 中心比例 0.61-0.87、
    亮起 SEP 0.27-0.43，未解鎖灰 SEP <=0.14、已消耗 <=0.06。
    """
    return sum(1 for r in color_ratios if r is not None and r > threshold)


def classify_orb_cell(color_ratio: float, mean_value: float,
                      threshold: float = 0.18) -> str:
    """分類單顆 EP/SEP 菱形狀態（純函式，可測試）。

    - "lit"：亮色（可用，或 EP 未解鎖的淡金，點數仍在）
    - "spent"：中心深暗（mean V < 95，已消耗）
    - "locked"：灰色未解鎖（SEP），點數仍在
    剩餘點數 = lit + locked。
    """
    if color_ratio is not None and color_ratio > threshold:
        return "lit"
    if mean_value is not None and mean_value < 95:
        return "spent"
    return "locked"


def choose_board_count(scores: dict, min_score: float = 0.15) -> int:
    """由各數量假設的佔據分數選場上數量（純函式，可測試）。

    scores 為 {count: 分數}，分數已含每格懲罰；最高分不超過
    min_score 時視為空場回 0。
    """
    if not scores:
        return 0
    best = max(scores, key=lambda c: scores[c])
    return int(best) if scores[best] > min_score else 0


MAX_TURN = 15


def estimate_turn(current_turn, max_pp) -> int:
    """以 max_pp 校正回合數（Step 7，純函式）。

    實機截圖頂部顯示 Turn 1/2 但 PP 已 0/6：FSM 僅靠回合切換
    邊緣累加，漏接切換（背景 tick 間隔/畫面變化門檻）即永久
    落後。max_pp 每個我方回合 +1（上限 10），故我方回合數
    ≈ max_pp；跳費（ramp）會使 max_pp 比回合多 1、後攻與
    Extra PP 亦有 ±1 誤差，皆屬可容忍近似（g_vec turn/15）。
    只升不降：max_pp OCR 偶發誤讀小值不可把回合拉回去；
    新對局由 reset_match 歸 1。max_pp<=0（未讀到）不校正。
    """
    turn = clamp_int(current_turn, 1, MAX_TURN, 1)
    pp = clamp_int(max_pp, 0, 10, 0)
    if pp >= 1:
        turn = max(turn, pp)
    return turn


def count_earth_sigils(board_cards: list[dict]) -> int:
    """統計場上卡片中 is_earth_sigil 的護符數（純函式，可測試）。

    優先看 effects_v2.is_earth_sigil，其次看卡片本身的 is_earth_sigil 欄位。
    """
    count = 0
    for card in board_cards or []:
        if not isinstance(card, dict):
            continue
        v2 = card.get("effects_v2") or {}
        if v2.get("is_earth_sigil") or card.get("is_earth_sigil"):
            count += 1
    return clamp_int(count, 0, MAX_EARTH_SIGILS)


# Step 25A: live 計數器（證據/連携/融合）合理上限，防推估灌水。
# Step136：證據是場上證據護符攜帶數，只依觀測到的證據護符
# 進場/消耗/消失推估，不再以回合數為基線；
# 連携為累計進場從者數（衍生物可超過牌組張數）；融合為累計
# 素材數（sim 語意：fuse value，非融合事件次數）。
MAX_EVIDENCE = 30
MAX_RALLY = 60
MAX_FUSION = 40
# 線JZ255：信仰值無累計上限（Nai 定版）；MAX_FAITH 僅
# 感知輸入防垃圾值的安全界，遠超實局可達值，非規則上限。
# 紋章每方上限 5、同名不重複（信仰佔一格計入）。
MAX_FAITH = 9999
MAX_EMBLEMS = 5


def emblem_key(name) -> str:
    """紋章同名鍵：重複去除「紋章：」前綴（同 sim _emblem_key）。"""
    key = str(name or "").strip()
    while key.startswith("紋章："):
        key = key[len("紋章："):].strip()
    return key


def make_emblem(act: dict, card_name=None) -> dict:
    """由 gain_emblem 動作組紋章 dict（鏡像 sim gain_emblem
    實體形狀，供 apply_snapshot_state 直接填入 env.emblems）。"""
    import copy as _copy
    key = emblem_key(act.get("token_name") or card_name)
    emblem = {
        "id": "emblem", "name": "紋章：" + key,
        "type": "amulet", "cost": 0, "atk": 0, "hp": 0,
        "keywords": [],
        "effects_v2": {"target_mode": "none", "keywords": [],
                       "is_emblem": True,
                       "branches": _copy.deepcopy(
                           act.get("emblem_branches") or [])},
    }
    cd = clamp_int(act.get("emblem_countdown", -1), -1, 99, -1)
    if cd >= 0:
        emblem["countdown"] = cd
    return emblem


def card_counter_effects(card, trigger: str = "fanfare") -> dict:
    """由卡片 effects_v2 取入場計數器效果（Step 25A，純函式）。

    只計 fanfare 分支的 gain_evidence / fuse（與 sim 出牌時
    execute_compiled_branches(trigger="fanfare") 一致）；choose
    群組只計第一個帶計數效果的選項（Step26D Gemini 審查：
    第一選項無計數效果時不遮蔽後續選項；多選項時標
    conditional，因曝光無法得知實際選擇，不取各選項最大值
    併集避免互斥選項疊加）。evolve/start_of_turn 等其他
    trigger 的增益在曝光當下尚未發生，不計（已知低估來源）。
    回傳 {gain_evidence, fuse_materials, conditional}；分支帶
    condition 時 conditional=True，呼叫端標低信心（條件未必成立，
    實機融合亦可選擇不融合，曝光不等於已融合）。
    """
    result = {"gain_evidence": 0, "fuse_materials": 0,
              "conditional": False, "evidence_banish": False,
              "gain_faith": 0, "gain_faith_opp": 0, "emblems": []}
    if not isinstance(card, dict):
        return result
    v2 = card.get("effects_v2") or {}
    branches = [br for br in v2.get("branches", []) or []
                if isinstance(br, dict)
                and br.get("trigger") == trigger]

    def _group(br):
        try:
            return int(br.get("choose_group", 0) or 0)
        except (TypeError, ValueError):
            return 0

    group_sizes = {}
    for br in branches:
        if _group(br) > 0:
            group_sizes[_group(br)] = \
                group_sizes.get(_group(br), 0) + 1
    seen_groups = set()
    for br in branches:
        group = _group(br)
        if group > 0 and group in seen_groups:
            continue
        acts = [a for a in br.get("actions", []) or []
                if isinstance(a, dict)
                and a.get("action_type") in (
                    "gain_evidence", "fuse", "summon_follower",
                    "banish_amulet", "gain_faith",
                    "gain_emblem")]
        if not acts:
            continue  # 不標 seen：後選項的計數效果仍可計
        if group > 0:
            seen_groups.add(group)
            if group_sizes.get(group, 0) > 1:
                result["conditional"] = True
        if br.get("condition_type", "none") not in (None, "none"):
            result["conditional"] = True
        for act in acts:
            if act["action_type"] == "gain_evidence":
                # Step136：gain_evidence 為場上證據護符攜帶數
                # 增減（負值消耗），保留正負號。
                result["gain_evidence"] += clamp_int(
                    act.get("value", 0), -9, 9, 0)
            elif act["action_type"] == "fuse":
                result["fuse_materials"] += clamp_int(
                    act.get("value", 1), 0, 9, 1)
            elif act["action_type"] == "summon_follower" and (
                    act.get("token_name") == "神域的物證"):
                # 召喚證據護符進場：證據數 +1（與舊護符合併）。
                result["gain_evidence"] += clamp_int(
                    act.get("secondary_value", 1), 1, 9, 1)
            elif act["action_type"] == "banish_amulet" and \
                    act.get("filter_trait") == "證據":
                result["evidence_banish"] = True
            elif act["action_type"] == "gain_faith":
                # 線BM255：信仰增減保留正負號；side=opp 歸對手
                # （sim gain_faith side 語意），clamp 於套用端。
                key = ("gain_faith_opp" if act.get("side") == "opp"
                       else "gain_faith")
                # 線JZ255：信仰值無累計上限，單筆亦不封頂
                result[key] += clamp_int(act.get("value", 0),
                                         -MAX_FAITH, MAX_FAITH, 0)
            elif act["action_type"] == "gain_emblem":
                result["emblems"].append({
                    "side": 1 if act.get("side") == "opp" else 0,
                    "emblem": make_emblem(act, card.get("name"))})
    return result


def evidence_baselines(turn, is_my_turn: bool,
                       is_first_player) -> tuple[int, int]:
    """證據基線（Step136 廢止回合推導）。

    證據是場上證據護符攜帶的證據數，開局與每回合開始皆
    不自動增加；無觀測證據時基線為 0。保留函式介面供舊
    呼叫端相容，恆回 (0, 0)。
    """
    return (0, 0)

def format_counter_state(state: dict | None) -> str:
    """計數器狀態列片段（Step 25A，Step30 精簡格式，純函式）。

    格式「證a/b 連c/d(e/f) 融g/h（推估）」：a/b=我/敵證據、
    c/d=我/敵連携（e/f=本回合連携）、g/h=我/敵融合；各欄
    依自身上限 clamp（證 MAX_EVIDENCE、連 MAX_RALLY、融
    MAX_FUSION）。來源/信心明細見 FSM.counter_state()，
    狀態列僅標推估避免誤認為實測值。state 為 counter_state()
    或 resource_state() 形狀皆可（缺欄位以 0 顯示）。
    """
    s = state or {}

    def _v(cap, *keys):
        # Step26D：各計數器依自身上限 clamp，不一律 MAX_RALLY
        for key in keys:
            if s.get(key) is not None:
                return clamp_int(s[key], 0, cap)
        return 0

    # Step30: 狀態列精簡（證/連/融 我/敵）
    return (
        f"證{_v(MAX_EVIDENCE, 'evidence_count')}"
        f"/{_v(MAX_EVIDENCE, 'opp_evidence_count')}"
        f" 連{_v(MAX_RALLY, 'rally_count')}"
        f"/{_v(MAX_RALLY, 'opp_rally_count')}"
        f"({_v(MAX_RALLY, 'rally_this_turn')}"
        f"/{_v(MAX_RALLY, 'opp_rally_this_turn')})"
        f" 融{_v(MAX_FUSION, 'fusion_count')}"
        f"/{_v(MAX_FUSION, 'opp_fusion_count')}（推估）")


def apply_snapshot_state(env: SVHeadlessEnv, state: dict) -> SVHeadlessEnv:
    """把感知到的職業資源/進化點狀態填入 env（純函式，可測試）。

    state 可含 ep/sep/opp_ep/opp_sep/combo_count/earth_sigils/
    graveyard/opp_graveyard/has_super_evolved/opp_has_super_evolved，
    以及 Step 25A 計數器 evidence_count/opp_evidence_count/
    rally_count/opp_rally_count/rally_this_turn/
    opp_rally_this_turn/fusion_count/opp_fusion_count，供
    ISMCTS 搜尋以 live 累積值為起點（不再恆為預設 0）。
    缺漏欄位保留 env 現值；所有計數器一律 clamp。
    """
    if "ep" in state:
        env.ep[0] = clamp_int(state["ep"], 0, MAX_EP, env.ep[0])
    if "sep" in state:
        env.sep[0] = clamp_int(state["sep"], 0, MAX_SEP, env.sep[0])
    if "opp_ep" in state:
        env.ep[1] = clamp_int(state["opp_ep"], 0, MAX_EP, env.ep[1])
    if "opp_sep" in state:
        env.sep[1] = clamp_int(state["opp_sep"], 0, MAX_SEP, env.sep[1])
    if "combo_count" in state:
        env.combo_count[0] = clamp_int(state["combo_count"], 0, MAX_COMBO, 0)
    if "earth_sigils" in state:
        env.earth_sigils[0] = clamp_int(state["earth_sigils"], 0, MAX_EARTH_SIGILS, 0)
    if "graveyard" in state:
        env.graveyard[0] = clamp_int(state["graveyard"], 0, MAX_GRAVEYARD, 0)
    if "opp_graveyard" in state:
        env.graveyard[1] = clamp_int(state["opp_graveyard"], 0, MAX_GRAVEYARD, 0)
    if "has_super_evolved" in state:
        env.has_super_evolved[0] = bool(state["has_super_evolved"])
    if "opp_has_super_evolved" in state:
        env.has_super_evolved[1] = bool(state["opp_has_super_evolved"])
    # 第一層 Batch A：extra_pp_used 僅在來源明確提供時寫入
    # （extra_pp_used=[段1,段2] 或 extra_pp_used_early/late）。
    # 現行感知/FSM 無此記錄來源，不在此推估；缺漏保留 env
    # 現值，快照端標低信心（見 _capture_full_snapshot_locked）。
    _epu = state.get("extra_pp_used")
    if isinstance(_epu, (list, tuple)) and len(_epu) >= 2:
        env.extra_pp_used = [bool(_epu[0]), bool(_epu[1])]
    else:
        if state.get("extra_pp_used_early") is not None:
            env.extra_pp_used[0] = bool(
                state["extra_pp_used_early"])
        if state.get("extra_pp_used_late") is not None:
            env.extra_pp_used[1] = bool(
                state["extra_pp_used_late"])
    # 線AW254：主戰者屏障感知輸入（GLOBAL32 不擴充，僅
    # sim 狀態供搜尋/顯示；缺欄位保留 env 現值）
    if "leader_barrier" in state or "opp_leader_barrier" in state:
        ensure_lb = getattr(env, "_ensure_state", None)
        if callable(ensure_lb):
            ensure_lb()
        current_lb = list(getattr(env, "leader_barrier",
                                  [False, False]))
        if state.get("leader_barrier") is not None:
            current_lb[0] = bool(state["leader_barrier"])
        if state.get("opp_leader_barrier") is not None:
            current_lb[1] = bool(state["opp_leader_barrier"])
        try:
            env.leader_barrier = current_lb
        except AttributeError:
            pass
    # Step 25A: 證據/連携/融合計數器寫入 env（雙方）。
    # 手刻 env 可能缺 Step22 欄位，先補預設再寫入。
    _counter_keys = ("evidence_count", "opp_evidence_count",
                     "rally_count", "opp_rally_count",
                     "fusion_count", "opp_fusion_count",
                     "rally_this_turn", "opp_rally_this_turn",
                     "faith_count", "opp_faith_count",
                     "evolve_count", "opp_evolve_count")
    ensure = getattr(env, "_ensure_state", None)
    if callable(ensure) and any(k in state for k in _counter_keys):
        ensure()
    for key, attr, idx, cap in (
            ("evidence_count", "evidence_count", 0, MAX_EVIDENCE),
            ("opp_evidence_count", "evidence_count", 1, MAX_EVIDENCE),
            ("rally_count", "rally_count", 0, MAX_RALLY),
            ("opp_rally_count", "rally_count", 1, MAX_RALLY),
            ("fusion_count", "fusion_count", 0, MAX_FUSION),
            ("opp_fusion_count", "fusion_count", 1, MAX_FUSION),
            ("faith_count", "faith_count", 0, MAX_FAITH),
            ("opp_faith_count", "faith_count", 1, MAX_FAITH),
            ("evolve_count", "evolve_count", 0, 99),
            ("opp_evolve_count", "evolve_count", 1, 99)):
        if key in state and state[key] is not None:
            values = getattr(env, attr, None)
            if values is None:
                values = [0, 0]
                try:
                    setattr(env, attr, values)
                except AttributeError:
                    continue
            values[idx] = clamp_int(state[key], 0, cap, values[idx])
    # rally_this_turn 為 Step23 sim 欄位；舊版 sim __slots__ 無此
    # 欄位時 setattr 會 AttributeError，容錯跳過（合併 Step23
    # sim 後自動生效），不讓快照組裝崩潰。
    if ("rally_this_turn" in state
            or "opp_rally_this_turn" in state):
        current = list(getattr(env, "rally_this_turn", [0, 0]))
        if state.get("rally_this_turn") is not None:
            current[0] = clamp_int(
                state["rally_this_turn"], 0, MAX_RALLY, current[0])
        if state.get("opp_rally_this_turn") is not None:
            current[1] = clamp_int(
                state["opp_rally_this_turn"], 0, MAX_RALLY, current[1])
        try:
            env.rally_this_turn = current
        except AttributeError:
            pass
    # 線BM255：紋章/已進化旗標寫入 env。紋章僅接受 dict 清單，
    # 同名去重、上限 5（同 sim _add_emblem 定版）；深複製防
    # 搜尋 clone/結算回寫污染 FSM 追蹤清單。
    import copy as _copy
    for key, idx in (("emblems", 0), ("opp_emblems", 1)):
        if isinstance(state.get(key), (list, tuple)):
            seen, cleaned = set(), []
            for e in state[key]:
                if not isinstance(e, dict):
                    continue
                k = emblem_key(e.get("name"))
                if not k or k in seen:
                    continue
                seen.add(k)
                cleaned.append(_copy.deepcopy(e))
                if len(cleaned) >= MAX_EMBLEMS:
                    break
            try:
                env.emblems[idx] = cleaned
            except (AttributeError, TypeError, IndexError):
                pass
    for key, idx in (("evolved_this_turn", 0),
                     ("opp_evolved_this_turn", 1)):
        if key in state:
            try:
                env.evolved_this_turn[idx] = bool(state[key])
            except (AttributeError, TypeError, IndexError):
                pass
    return env


class MatchPhase(Enum):
    IDLE = auto()
    MULLIGAN = auto()
    MY_TURN = auto()
    OPP_TURN = auto()
    GAME_OVER = auto()


# Step 17：換牌按鈕 OCR 關鍵字（legacy 偵測，見下）。
# Step 27 已依實機截圖校準 ROI 並新增畫面多訊號計分
# （detect_mulligan_screen / mulligan.score_mulligan_signals）；
# legacy 路徑保留作 HUD 訊號齊全時的備援與舊測試相容。
MULLIGAN_BTN_KEYWORDS = ("決定", "確定", "換牌", "交換", "確認")


def detect_mulligan_screen(obs: dict) -> dict:
    """換牌畫面多訊號計分（Step 27，純函式包裝）。

    obs 為 probe_mulligan_screen 收集的各 ROI OCR 文字與
    決定鈕藍色比例；計分規則見 mulligan.score_mulligan_signals。
    回傳含 is_mulligan/score/signals/is_second 的 dict。
    """
    from mulligan import score_mulligan_signals
    return score_mulligan_signals(obs)


def _is_number(value) -> bool:
    """數值型別檢查（Step26D）：bool 為 int 子類，True/False
    不可偽裝成血量/PP/張數 1/0 參與偵測計分。"""
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool)


def detect_mulligan_phase(obs: dict) -> bool:
    """保守判定換牌階段（純函式）：多訊號全成立才回 True。

    必要條件：雙方血量 OCR 明確讀到且相等、介於 20..30
    （一般 20/20；Step 24 單人模式 25/25）、我方 max_pp<=1、
    雙方場上皆空、非我方回合（結束回合鈕未亮藍）、換牌按鈕
    ROI OCR 含關鍵字、手牌 4 張（先攻/後攻皆 4 張）。
    Turn 1 正常對局會因
    按鈕文字/回合鈕訊號不符而排除。
    """
    if not obs:
        return False
    if not (obs.get("my_hp_ok") and obs.get("opp_hp_ok")):
        return False
    if obs.get("my_hp") != obs.get("opp_hp") \
            or not _is_number(obs.get("my_hp")) \
            or not 20 <= obs["my_hp"] <= MAX_LEADER_HP:
        return False
    if (obs.get("my_max_pp") or 0) > 1:
        return False
    if obs.get("my_board_count") or obs.get("opp_board_count"):
        return False
    if obs.get("is_my_turn"):
        return False
    if obs.get("hand_count") != 4:
        return False
    btn_text = obs.get("mulligan_btn_text") or ""
    return any(kw in btn_text for kw in MULLIGAN_BTN_KEYWORDS)


def detect_gameover(obs: dict) -> bool:
    """保守判定對局結束（純函式）：血量 OCR 明確讀到 <=0。

    投降/斷線時血量未歸零，無法由此判定，回 False（對局紀錄
    結果記 unknown，不臆測勝負）。
    """
    if not obs:
        return False

    def _dead(hp, ok):
        return bool(ok) and _is_number(hp) and hp <= 0

    return (_dead(obs.get("my_hp"), obs.get("my_hp_ok"))
            or _dead(obs.get("opp_hp"), obs.get("opp_hp_ok")))


def detect_in_match(obs: dict) -> dict:
    """對局畫面偵測（Step 20 多訊號計分，Step 24 單人模式）。

    訊號：雙方血量 OCR 皆成功且合理（0~30、至少一方 >0，
    Step 24 放寬：單人 BOSS 戰血量 25）2 分、PP OCR 成功
    且 1<=max_pp<=10 且 cur<=max 2 分、牌庫張數 OCR 成功
    且 1~60（任一方）1 分、結束回合鈕藍色比例 >0.04 1 分、
    手牌 1~9 張 1 分。
    認定：換牌階段直接認定；或總分 >=4、血量核心訊號成立，
    且（PP 成立 或 手牌+牌庫兩訊號同時成立）——後者使單人
    開局 PP 尚為 0/0 時也能即時進入，不必等 PP 出現。
    選單防誤判保留：血量 OCR 失敗時即使按鈕/手牌/牌庫
    訊號齊全（3 分）也不認定；血量單獨成立僅 2 分。
    strong=True（總分 >=5 且血量+PP 成立，或換牌認定）供
    InMatchDebouncer 即時進入、免等去抖 tick。
    回傳 {"in_match", "score", "signals", "strong",
    "special_mode"}。
    """
    obs = obs or {}
    signals = {}
    my_hp, opp_hp = obs.get("my_hp"), obs.get("opp_hp")
    signals["hp_pair"] = bool(
        obs.get("my_hp_ok") and obs.get("opp_hp_ok")
        and _is_number(my_hp) and _is_number(opp_hp)
        and 0 <= my_hp <= MAX_LEADER_HP
        and 0 <= opp_hp <= MAX_LEADER_HP
        and (my_hp > 0 or opp_hp > 0))
    cur_pp, max_pp = obs.get("my_cur_pp"), obs.get("my_max_pp")
    signals["pp"] = bool(
        obs.get("pp_ok")
        and _is_number(max_pp) and 1 <= max_pp <= 10
        and _is_number(cur_pp) and 0 <= cur_pp <= max_pp)
    def _deck_ok(key):
        value = obs.get(key)
        return bool(obs.get(f"{key}_ok")
                    and _is_number(value)
                    and 1 <= value <= DECK_COUNT_MAX)
    signals["deck_count"] = bool(
        _deck_ok("my_deck_count") or _deck_ok("opp_deck_count"))
    ratio = obs.get("end_turn_blue_ratio")
    signals["end_turn_btn"] = bool(
        _is_number(ratio) and ratio > 0.04)
    hand_count = obs.get("hand_count")
    signals["hand"] = bool(
        obs.get("hand_count_ok")
        and _is_number(hand_count)
        and 1 <= hand_count <= 9)
    score = (2 * signals["hp_pair"] + 2 * signals["pp"]
             + signals["deck_count"] + signals["end_turn_btn"]
             + signals["hand"])
    in_match = bool(obs.get("is_mulligan")) or (
        score >= 4 and signals["hp_pair"]
        and (signals["pp"]
             or (signals["hand"] and signals["deck_count"])))
    strong = bool(obs.get("is_mulligan")) or (
        in_match and score >= 5 and signals["hp_pair"]
        and signals["pp"])
    return {"in_match": in_match, "score": score,
            "signals": signals, "strong": strong,
            "special_mode": detect_special_mode(obs)}


class InMatchDebouncer:
    """對局畫面去抖（Step 20）：連續 enter_ticks 次陽性才進入、
    連續 exit_ticks 次陰性才離開，避免單 tick OCR 閃爍造成
    FSM 反覆重置或選單殘留。初始為非對局（等待對局）。"""

    def __init__(self, enter_ticks: int = 2, exit_ticks: int = 3):
        self.enter_ticks = max(1, int(enter_ticks))
        self.exit_ticks = max(1, int(exit_ticks))
        self.confirmed = False
        self._pos = 0
        self._neg = 0

    def update(self, raw_in_match: bool, strong: bool = False) -> bool:
        # Step 24: 強訊號（多訊號齊全，見 detect_in_match）
        # 即時進入，免等 enter_ticks 造成開局「等待對局」延遲；
        # 弱訊號維持去抖，選單閃爍不誤入。
        if raw_in_match and strong:
            self._pos = self.enter_ticks
            self._neg = 0
            self.confirmed = True
            return self.confirmed
        if raw_in_match:
            self._pos += 1
            self._neg = 0
            if self._pos >= self.enter_ticks:
                self.confirmed = True
        else:
            self._neg += 1
            self._pos = 0
            if self._neg >= self.exit_ticks:
                self.confirmed = False
        return self.confirmed

    def reset(self):
        self.confirmed = False
        self._pos = 0
        self._neg = 0


# Step 21 S4: 對局誤退出寬限秒數。in_match 偵測偶發誤判
# （動畫/特效遮擋 OCR）會讓 FSM 退出又重入，若每次都重置
# belief/seen，中盤記牌與構築推斷全毀；寬限內且血量/PP
# 連續時視為同一局續接，不重置。
MATCH_RESUME_GRACE_SECONDS = 10.0


def match_resume_continuous(prev: dict, cur: dict, elapsed,
                            grace_seconds: float =
                            MATCH_RESUME_GRACE_SECONDS) -> bool:
    """誤退出重入是否為同一局續接（Step 21 S4，純函式）。

    條件：距退出 <grace_seconds（預設 10 秒），且血量/PP
    連續——雙方血量皆有觀測、皆 >0、未大幅回復（增加 <=2，
    容忍小回復/OCR 誤差；新局血量跳回 20 會被排除）、下降
    <=10（容忍寬限期間受擊）；max_pp 相同或 +1（容忍回合
    推進；新局 max_pp 回退至 0/1 會被排除）。任一欄位缺失
    或不連續回 False（保守重置，不臆測續接）。
    prev/cur 為 {my_hp, opp_hp, my_max_pp} 快照 dict。
    """
    if not prev or not cur:
        return False
    try:
        elapsed = float(elapsed)
    except (TypeError, ValueError):
        return False
    if elapsed < 0 or elapsed >= grace_seconds:
        return False
    for key in ("my_hp", "opp_hp"):
        before, after = prev.get(key), cur.get(key)
        if not isinstance(before, (int, float)) \
                or not isinstance(after, (int, float)):
            return False
        if after <= 0 or after - before > 2 or before - after > 10:
            return False
    prev_pp, cur_pp = prev.get("my_max_pp"), cur.get("my_max_pp")
    if not isinstance(prev_pp, (int, float)) \
            or not isinstance(cur_pp, (int, float)):
        return False
    return cur_pp in (prev_pp, prev_pp + 1)


class ZeroDiskRingBuffer:
    """純記憶體 2 槽位環形緩衝區：零硬碟寫入，降採樣計算畫面變動率"""
    def __init__(self, height: int = 1080, width: int = 1920):
        self.slots = [
            np.zeros((height, width, 3), dtype=np.uint8),
            np.zeros((height, width, 3), dtype=np.uint8),
        ]
        self.cursor = 0
        self.has_prev = False

    def push(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if frame.shape[0] != self.slots[0].shape[0] or frame.shape[1] != self.slots[0].shape[1]:
            frame = cv2.resize(frame, (self.slots[0].shape[1], self.slots[0].shape[0]))
        np.copyto(self.slots[self.cursor], frame)
        curr = self.slots[self.cursor]
        prev = self.slots[1 - self.cursor]
        self.cursor = 1 - self.cursor

        if not self.has_prev:
            self.has_prev = True
            return curr, 1.0

        diff = cv2.absdiff(curr[::8, ::8], prev[::8, ::8])
        change_ratio = float(np.count_nonzero(diff > 18)) / diff.size
        return curr, change_ratio


class MatchLifecycleTracker:
    """對局生命週期有限狀態機與真實回合數追蹤器。

    Step 1 新增職業資源狀態保存：combo_count（本回合已打出手牌數）、
    has_super_evolved、earth_sigils、ep/sep（雙方）、graveyard（雙方）。
    所有計數器一律 clamp；回合切換進入我方回合時 combo_count 強制歸零。
    對手職業辨識尚未實作，opp_class_id 保留 "unknown"，不臆測。
    """
    def __init__(self, belief: OpponentBeliefTracker):
        self.belief = belief
        self.phase = MatchPhase.IDLE
        self.turn = 1
        self.last_max_pp = 0
        self.match_id = 0
        self._match_active = False  # Step 20: 是否已進入對局畫面
        # Step 21 S4: 誤退出寬限——退出時刻/退出前血量 PP 快照/
        # 最近對局快照，供重入時判定是否同一局續接。
        self._exited_at = None
        self._exit_snapshot = None
        self._last_match_snapshot = None
        self.seen_self_cards: list[str] = []
        self._reset_resource_state()

    def _reset_resource_state(self):
        self.combo_count = 0
        self.has_super_evolved = False
        self.opp_has_super_evolved = False
        self.earth_sigils = 0
        self.ep = MAX_EP
        self.sep = MAX_SEP
        self.opp_ep = MAX_EP
        self.opp_sep = MAX_SEP
        self.graveyard = 0
        self.opp_graveyard = 0
        self.opp_class_id = "unknown"
        self.last_hand_count: int | None = None
        self.low_confidence_fields: set[str] = set()
        # Step 2: 上次觀測手牌計數（None=尚無基準），供 seen_self_cards
        # 以「離手差分」追蹤已打出/已離開手牌的卡。
        self._prev_hand_counter = None
        # Step 25A: live 計數器累積（[我方, 對手]）。新對局重置；
        # 等待對局（in_match=False）不累積也不重置，誤退出寬限
        # 續接保留（見 update）。證據=回合基線+gain_evidence 額外
        # 增益；連携=進場從者推估；融合=fuse 素材推估。皆為推估
        # 值，來源/信心見 counter_state()，不冒充實測。
        self.evidence_count = [0, 0]
        self.rally_count = [0, 0]
        self.rally_this_turn = [0, 0]
        self.fusion_count = [0, 0]
        # 線BM255：信仰/紋章/進化次數追蹤（原完全缺漏，live
        # env faith 恆 0、emblems 恆空、evolve_count 恆 0，
        # 信仰條件/紋章觸發/奧義計數在搜尋中全失真）。
        self.faith_count = [0, 0]
        self.emblems = [[], []]
        self.evolve_count = [0, 0]
        self.super_evolve_count = [0, 0]
        self.evolved_this_turn = [False, False]
        self._evidence_extra = [0, 0]
        self._evidence_baseline = [0, 0]
        # 我方離手從者訊號，待與場上進場差分對帳（取 max 不重複
        # 計）；resource_state 有效值含 pending。
        self._pending_rally = [0, 0]
        self.is_first_player = None
        self.first_player_source = None
        self._had_my_turn = False
        self._had_opp_turn = False
        self._prev_board_counter = [None, None]
        self._prev_board_count = [None, None]
        self._board_baseline_stale = [False, False]
        self._card_cache: dict = {}
        self._last_graveyard_delta = [0, 0]
        self._last_max_pp_obs = 0
        self.counter_confidence = {
            "evidence": "medium", "rally": "low", "fusion": "low",
            "faith": "low", "emblem": "low", "evolve": "low"}
        self._counter_events: list[dict] = []

    def _ensure_counters(self):
        """__new__ 舊物件缺 Step25A 欄位時補齊（不覆寫既有值）。"""
        defaults = {
            "evidence_count": [0, 0], "rally_count": [0, 0],
            "rally_this_turn": [0, 0], "fusion_count": [0, 0],
            "faith_count": [0, 0], "emblems": [[], []],
            "evolve_count": [0, 0], "super_evolve_count": [0, 0],
            "evolved_this_turn": [False, False],
            "_evidence_extra": [0, 0], "_evidence_baseline": [0, 0],
            "_pending_rally": [0, 0], "is_first_player": None,
            "first_player_source": None, "_had_my_turn": False,
            "_had_opp_turn": False,
            "_prev_board_counter": [None, None],
            "_prev_board_count": [None, None],
            "_board_baseline_stale": [False, False],
            "_card_cache": {}, "_last_graveyard_delta": [0, 0],
            "_last_max_pp_obs": 0,
            "counter_confidence": {"evidence": "medium",
                                   "rally": "low", "fusion": "low",
                                   "faith": "low", "emblem": "low",
                                   "evolve": "low"},
            "_counter_events": [],
        }
        for name, value in defaults.items():
            if getattr(self, name, None) is None:
                setattr(self, name, value)

    def _counter_event(self, kind: str, side: int, delta: int,
                       source: str):
        self._ensure_counters()
        if delta:
            self._counter_events.append({
                "kind": kind, "side": side, "delta": int(delta),
                "source": source, "turn": getattr(self, "turn", 1)})
            del self._counter_events[:-50]

    def register_cards(self, cards) -> None:
        """登記已辨識卡片 dict，供離手/曝光 id 查卡型與效果。

        FSM 本身無 db；卡片查詢順序為此快取 -> belief.db.cards。
        未知 id 不猜卡型（連携/融合不計、標低信心）。
        """
        self._ensure_counters()
        for card in cards or []:
            if isinstance(card, dict) and card.get("id"):
                self._card_cache[str(card["id"])] = card

    def _lookup_card(self, cid):
        self._ensure_counters()
        card = self._card_cache.get(str(cid))
        if card is not None:
            return card
        db = getattr(getattr(self, "belief", None), "db", None)
        cards = getattr(db, "cards", None) or {}
        return cards.get(str(cid))

    def _apply_faith_emblem(self, effects: dict, side: int,
                            source: str):
        """線BM255：信仰增減/紋章獲得套用至追蹤狀態。

        信仰無累計上限（負值消耗不低於 0）；
        紋章同名不重複、每方上限 5（定版），第 6 個/重複者
        不獲得。side 為出牌方，動作 side=opp 者歸另一方。
        """
        self._ensure_counters()
        for rel, delta in ((0, effects.get("gain_faith", 0)),
                           (1, effects.get("gain_faith_opp", 0))):
            if delta:
                target = side if rel == 0 else 1 - side
                self.faith_count[target] = clamp_int(
                    self.faith_count[target] + delta, 0, MAX_FAITH)
                self._counter_event("faith", target, delta, source)
                self.counter_confidence["faith"] = (
                    "low" if effects.get("conditional")
                    else "medium")
        for item in effects.get("emblems") or []:
            target = side if item.get("side", 0) == 0 else 1 - side
            emblem = item.get("emblem") or {}
            key = emblem_key(emblem.get("name"))
            if not key or len(self.emblems[target]) >= MAX_EMBLEMS:
                continue
            if any(emblem_key(e.get("name")) == key
                   for e in self.emblems[target]):
                continue
            import copy as _copy
            self.emblems[target].append(_copy.deepcopy(emblem))
            self._counter_event("emblem", target, 1, source)
            self.counter_confidence["emblem"] = (
                "low" if effects.get("conditional") else "medium")

    def _record_counter_card(self, cid, side: int, source: str):
        """一張卡打出/曝光時的融合與證據額外增益推估。

        僅計 fanfare gain_evidence/fuse（card_counter_effects）；
        條件分支標低信心。未知卡不計。回傳效果 dict。
        """
        self._ensure_counters()
        card = self._lookup_card(cid)
        effects = card_counter_effects(card)
        if card is None:
            self.counter_confidence["fusion"] = "low"
            return effects
        self._apply_faith_emblem(effects, side, source)
        if effects["fuse_materials"]:
            self.fusion_count[side] = clamp_int(
                self.fusion_count[side] + effects["fuse_materials"],
                0, MAX_FUSION)
            self._counter_event("fusion", side,
                                effects["fuse_materials"], source)
            self.counter_confidence["fusion"] = (
                "low" if effects["conditional"] else "medium")
        # Step136：證據推估只依觀測事件——證據護符本身
        # 進場 +1、召喚神域的物證 +1、gain_evidence 增減、
        # 證據護符消失歸零。不再以回合數推導。
        delta = effects["gain_evidence"]
        if card.get("type") in ("amulet", 2, 3) and (  # Step190
                21 in set(card.get("tribes") or [])
                or card.get("name") in (
                    "神域的物證", "理想鄉‧尼坎赫亞")):
            delta += 1
        if effects.get("evidence_banish"):
            self.evidence_count[side] = 0
            self._evidence_extra[side] = 0
            self._counter_event("evidence_banish", side, -1,
                                source)
        if delta:
            self.evidence_count[side] = clamp_int(
                self.evidence_count[side] + delta,
                0, MAX_EVIDENCE)
            self._evidence_extra[side] = self.evidence_count[side]
            self._counter_event("evidence_extra", side, delta,
                                source)
            self.counter_confidence["evidence"] = (
                "low" if effects["conditional"] else "medium")
        return effects

    def refresh_evidence(self, is_my_turn: bool | None = None,
                         turn_hint=None):
        """證據推估刷新（Step136：不依回合推導）。

        證據是場上證據護符攜帶數；感知層只在觀測到證據
        護符進場/消耗/消失（_record_counter_card）或明確
        觀測值（update_resources）時更新。此函式保留介面
        相容，僅 clamp 現值並標信心，不隨回合增加。
        """
        self._ensure_counters()
        for side in (0, 1):
            self.evidence_count[side] = clamp_int(
                self.evidence_count[side], 0, MAX_EVIDENCE)
            self._evidence_baseline[side] = 0
            self._evidence_extra[side] = self.evidence_count[side]
        if self.counter_confidence.get("evidence") == "high":
            pass  # 明確觀測值來源維持 high
        else:
            self.counter_confidence["evidence"] = "medium"
        return list(self.evidence_count)

    def _infer_first_player(self, obs: dict, entered: bool = False):
        """先後手推斷（Step 25A/28B，保守：證據不足維持 unknown）。

        優先序：obs 明確值（換牌階段由行動順序面板 OCR 投票
        傳入）> 開局對手先行動（進入對局即對手回合且
        max_pp<=1、或我方 T1 對手已有場上/墓地）。
        Step 28B 更正：先攻/後攻起手皆 4 張、後攻補償是
        Bonus PP，手牌/牌庫張數不可推斷先後手（舊 mulligan_
        hand 4/5 與牌庫 36/35 路徑已移除）。中盤加入不推斷，
        證據對手基線保守低估 1。
        """
        self._ensure_counters()
        explicit = obs.get("is_first_player")
        if isinstance(explicit, bool):
            self.is_first_player = explicit
            self.first_player_source = "explicit"
            return
        if self.is_first_player is not None:
            return
        if obs.get("is_mulligan"):
            # 換牌階段回合尚未開始，is_my_turn=False 不代表
            # 對手先行動；先後手僅接受行動順序面板明確值
            # （上方 explicit），讀不到維持未知，不以張數推斷。
            return
        max_pp = obs.get("my_max_pp") or 0
        if self.turn <= 1 and max_pp <= 1:
            opp_active = bool(
                obs.get("opp_board_ids")
                or (obs.get("opp_board_count") or 0) > 0
                or (obs.get("opp_graveyard") or 0) > 0)
            if opp_active and obs.get("is_my_turn"):
                self.is_first_player = False
                self.first_player_source = "opp_board_turn1"
                return
            if (entered and not obs.get("is_my_turn")
                    and not self._had_my_turn):
                self.is_first_player = False
                self.first_player_source = "opp_turn_first"
                return

    def observe_board_state(self, my_count=None, opp_count=None,
                            my_ids=None, opp_ids=None,
                            opp_newly_exposed=None) -> dict:
        """場上進場差分 -> 連携推估（Step 25A）。

        每方訊號取 max 對帳不重複計：場上從者 id 正差分（替換
        進場亦計、已知護符/法術排除、未知 id 計入標低信心）、
        僅張數時的淨增（護符混入可能高估）、我方離手從者
        pending（進場後同回合死亡、場上差分看不到者靠此補）。
        首次觀測以場上從者數為累計下限（中盤加入保底，不計入
        本回合連携，時機未知）。進化本身不計連携（與 sim 一致：
        進化不進場；進化觸發召喚會以場上差分計入）。
        opp_newly_exposed 為 belief 去重後新曝光 id，僅與本次
        場上正差分（或首次觀測）交集者計融合/證據增益，避免
        重複 tick 灌水。回傳本次各方連携增量 {0: n, 1: n}。
        """
        from collections import Counter
        self._ensure_counters()
        deltas = {0: 0, 1: 0}
        for side, count, ids in ((0, my_count, my_ids),
                                 (1, opp_count, opp_ids)):
            if count is None and ids is None:
                continue
            follower_counter = None
            unknown_ids = 0
            placeholder_ids = 0
            if ids is not None:
                follower_counter = Counter()
                for cid in ids:
                    if not cid:
                        continue
                    if str(cid) in ("unit", "unknown_hand"):
                        # Step26D：Alt+S 未辨識佔位 id 非真實身分，
                        # 不入 id 差分（否則 unit->真實 id 重複計
                        # 連携）；首次觀測 floor 另計格子數，之後
                        # 待辨識出真實 id 時才計入（延遲不重複）。
                        placeholder_ids += 1
                        unknown_ids += 1
                        continue
                    card = self._lookup_card(cid)
                    if card is None:
                        unknown_ids += 1
                        follower_counter[str(cid)] += 1
                    elif card.get("type", "follower") == "follower":
                        follower_counter[str(cid)] += 1
                if count is None:
                    count = len([c for c in ids if c])
            prev_counter = self._prev_board_counter[side]
            prev_count = self._prev_board_count[side]
            first_obs = prev_counter is None and prev_count is None
            entries = 0
            id_delta = Counter()
            source = "board_count"
            if first_obs:
                floor = (min(clamp_int(count, 0, 5),
                             sum(follower_counter.values())
                             + placeholder_ids)
                         if follower_counter is not None
                         else clamp_int(count, 0, 5))
                effective = self.rally_count[side] \
                    + self._pending_rally[side]
                if floor > effective:
                    self.rally_count[side] = clamp_int(
                        floor - self._pending_rally[side],
                        0, MAX_RALLY)
                    deltas[side] = floor - effective
                    self._counter_event("rally", side,
                                        deltas[side], "board_floor")
                self.counter_confidence["rally"] = "low"
                if side == 1 and opp_newly_exposed:
                    for cid in opp_newly_exposed:
                        self._record_counter_card(
                            cid, 1, "opp_exposed")
            elif self._board_baseline_stale[side]:
                # 回合切換時 pending 已結算，舊基準差分含已計
                # 進場，僅重建基準不重複計（代價：切換期間對方
                # 效果召喚我方從者可能漏計）。
                source = "board_rebaseline"
            else:
                if (follower_counter is not None
                        and prev_counter is not None):
                    for cid, qty in follower_counter.items():
                        diff = qty - prev_counter.get(cid, 0)
                        if diff > 0:
                            id_delta[cid] = diff
                    entries = sum(id_delta.values())
                    source = "board_ids"
                elif count is not None and prev_count is not None:
                    entries = max(0, clamp_int(count, 0, 5)
                                  - prev_count)
                pending = self._pending_rally[side]
                delta = max(entries, pending)
                if delta:
                    self.rally_count[side] = clamp_int(
                        self.rally_count[side] + delta, 0, MAX_RALLY)
                    # 本回合連携歸屬：該方回合中進場計入；我方
                    # 從者在對手回合進場依 sim 保留至我方回合；
                    # 對手進場遲至我方回合才觀測到者僅計累計
                    # （sim 已於對手回合結束歸零，不污染下回合）。
                    if (side == 0
                            or self.phase == MatchPhase.OPP_TURN):
                        self.rally_this_turn[side] = clamp_int(
                            self.rally_this_turn[side] + delta,
                            0, MAX_RALLY)
                    deltas[side] = delta
                    self._counter_event(
                        "rally", side, delta,
                        source if entries >= pending
                        else "hand_left_follower")
                self._pending_rally[side] = 0
                if unknown_ids or source == "board_count":
                    self.counter_confidence["rally"] = "low"
                elif entries or delta:
                    self.counter_confidence["rally"] = "medium"
                if side == 1 and opp_newly_exposed:
                    # 僅本次實際新進場者計融合/證據，防重複曝光
                    # 清單（stub/遲到）灌水。
                    remaining = Counter(id_delta)
                    for cid in opp_newly_exposed:
                        if remaining.get(str(cid), 0) > 0:
                            remaining[str(cid)] -= 1
                            self._record_counter_card(
                                cid, 1, "opp_exposed")
            self._prev_board_counter[side] = follower_counter
            self._prev_board_count[side] = (
                clamp_int(count, 0, 5) if count is not None else None)
            self._board_baseline_stale[side] = False
        return deltas

    def counter_state(self) -> dict:
        """計數器值 + 來源/信心（diag/狀態列/快照 meta 用）。"""
        self._ensure_counters()
        self.refresh_evidence()
        state = self.resource_state()
        return {
            **{k: state[k] for k in (
                "evidence_count", "opp_evidence_count",
                "rally_count", "opp_rally_count",
                "rally_this_turn", "opp_rally_this_turn",
                "fusion_count", "opp_fusion_count",
                "faith_count", "opp_faith_count",
                "evolve_count", "opp_evolve_count")},
            "emblem_names": [[e.get("name") for e in side]
                             for side in self.emblems],
            "is_first_player": self.is_first_player,
            "first_player_source": self.first_player_source,
            "sources": {
                "evidence": "場上證據護符推估"
                            + (f"（觀測增減{self._evidence_extra}）"
                               if any(self._evidence_extra) else ""),
                "rally": "場上差分/離手從者推估",
                "fusion": "曝光/出牌融合卡推估",
                "faith": "曝光/出牌/進化信仰增益推估",
                "emblem": "曝光/出牌/進化紋章推估",
                "evolve": "進化事件/紫框偵測推估",
            },
            "confidence": dict(self.counter_confidence),
            "pending_rally": list(self._pending_rally),
            "events": list(self._counter_events[-10:]),
            "label": format_counter_state(state),
        }

    def reset_match(self, reason: str):
        self._match_active = True
        self._exited_at = None
        self._exit_snapshot = None
        self.match_id += 1
        self.turn = 1
        self.last_max_pp = 0
        self.seen_self_cards.clear()
        self._reset_resource_state()
        # Step 20: 職業未辨識以 unknown 重置（跨職業 prior 聚合），
        # 不再預設皇家造成選單顯示 Clue Swordcraft 100%。
        self.belief.reset_for_new_match("unknown")
        print(f"[FSM] 新對局 #{self.match_id} 重置完成 ({reason})")

    # --- Step 1 純邏輯方法（不依賴擷取流程，可單元測試）---
    def record_card_played(self, count: int = 1) -> int:
        """記錄我方本回合打出 count 張手牌，回傳更新後 combo_count。"""
        self.combo_count = clamp_int(
            self.combo_count + clamp_int(count, 0, MAX_COMBO), 0, MAX_COMBO)
        return self.combo_count

    def observe_hand_count(self, hand_count: int, is_my_turn: bool = True) -> int:
        """以手牌數變化推估出牌：我方回合手牌減少視為打出該差額張數。

        手牌增加（抽牌/回手）只更新基準不計 combo；非我方回合不推估。
        回傳本次推估的出牌張數。
        """
        hand_count = clamp_int(hand_count, 0, 9)
        played = 0
        if (is_my_turn and self.last_hand_count is not None
                and hand_count < self.last_hand_count):
            played = self.last_hand_count - hand_count
            self.record_card_played(played)
        self.last_hand_count = hand_count
        return played

    def observe_hand_cards(self, hand_ids, is_my_turn: bool = True) -> list[str]:
        """以手牌 id 差分追蹤已離手的我方卡片，填入 seen_self_cards。

        語意（Step 2）：
        - 首次觀測只建立基準，不記錄（開局手牌仍在手上，由
          get_remaining_self_deck 以 hand_ids 扣除，不可重複扣）。
        - 之後某 id 在手牌中的張數減少，減少量視為已打出/棄置，
          逐張加入 seen_self_cards；抽牌（張數增加）不記錄。
        - 回手再打出同一張會再次離手而多記一次；每 id 在 seen 中
          上限 3 張（牌組同名上限）作為防線，扣除時亦不超過牌組張數。
        - unknown_hand 等未辨識 id 不記錄，避免污染扣除。
        - combo 同步更新：我方回合離手總張數計入 combo_count
          （與 observe_hand_count 語意一致，二者擇一呼叫勿重複）。
        - Step 25A 計數器：我方回合離手卡逐張推估——已知從者
          記連携 pending（待場上差分對帳）、fanfare 融合/證據
          增益計入；非我方回合離手（棄牌效果）不計。離手追蹤
          不受 seen 上限 3 影響（回手再打仍計連携）。
        回傳本次新加入 seen 的 id 清單。
        """
        from collections import Counter
        self._ensure_counters()
        current = Counter(
            str(cid) for cid in (hand_ids or [])
            if cid and str(cid) != "unknown_hand"
        )
        newly_seen: list[str] = []
        if (self._prev_hand_counter is None
                and self.last_hand_count is not None
                and self.phase != MatchPhase.MULLIGAN):
            # 先前僅以張數觀測（observe_hand_count）：只能推估 combo，
            # 不知離手的是哪些 id，故不填 seen，僅建立 id 基準。
            # 計數器亦不知卡型，不猜連携/融合（場上差分可補連携）。
            left = self.last_hand_count - sum(current.values())
            if is_my_turn and left > 0:
                self.record_card_played(left)
                self.counter_confidence["rally"] = "low"
            self._prev_hand_counter = current
            self.last_hand_count = sum(current.values())
            return newly_seen
        if self.phase == MatchPhase.MULLIGAN:
            # 換牌階段離手是退回牌庫，不可記為 seen；僅更新基準。
            self._prev_hand_counter = current
            self.last_hand_count = sum(current.values())
            return newly_seen
        if self._prev_hand_counter is not None:
            left_total = 0
            left_ids: list[str] = []
            for cid, prev_qty in self._prev_hand_counter.items():
                left = prev_qty - current.get(cid, 0)
                for _ in range(max(0, left)):
                    left_total += 1
                    left_ids.append(cid)
                    if self.seen_self_cards.count(cid) < 3:
                        self.seen_self_cards.append(cid)
                        newly_seen.append(cid)
            if is_my_turn and left_total:
                self.record_card_played(left_total)
                for cid in left_ids:
                    card = self._lookup_card(cid)
                    if card is None:
                        self.counter_confidence["rally"] = "low"
                    elif card.get("type", "follower") == "follower":
                        self._pending_rally[0] += 1
                    self._record_counter_card(cid, 0, "my_played")
        self._prev_hand_counter = current
        self.last_hand_count = sum(current.values())
        return newly_seen

    def record_evolve(self, side: int = 0, super_evolve: bool = False,
                      card_id=None) -> None:
        """線BM255：明確記錄一次（超）進化事件。

        原僅有 has_super_evolved 布林：evolve_count（奧義計數
        來源）與 evolved_this_turn 從未追蹤、一般進化無記錄
        入口、第二次超進化不扣 SEP。呼叫端確知事件發生時用
        本函式（每次呼叫計一次、扣 EP/SEP）；card_id 提供時
        另套該卡 evolve/super_evolve 分支的信仰/紋章增益
        （覆寫中 gain_emblem 多數掛此二 trigger，曝光推估
        計不到）。進化本身不計連携（與 sim 一致）。
        """
        self._ensure_counters()
        side = 1 if side == 1 else 0
        self.evolve_count[side] = clamp_int(
            self.evolve_count[side] + 1, 0, 99)
        self.evolved_this_turn[side] = True
        if super_evolve:
            self.super_evolve_count[side] = clamp_int(
                self.super_evolve_count[side] + 1, 0, MAX_SEP)
            if side == 0:
                self.sep = clamp_int(self.sep - 1, 0, MAX_SEP)
                self.has_super_evolved = True
            else:
                self.opp_sep = clamp_int(
                    self.opp_sep - 1, 0, MAX_SEP)
                self.opp_has_super_evolved = True
        else:
            if side == 0:
                self.ep = clamp_int(self.ep - 1, 0, MAX_EP)
            else:
                self.opp_ep = clamp_int(
                    self.opp_ep - 1, 0, MAX_EP)
        self._counter_event(
            "super_evolve" if super_evolve else "evolve",
            side, 1, "record_evolve")
        self.counter_confidence["evolve"] = "medium"
        if card_id is not None:
            card = self._lookup_card(card_id)
            if card is not None:
                for trigger in (("super_evolve", "evolve")
                                if super_evolve else ("evolve",)):
                    self._apply_faith_emblem(
                        card_counter_effects(card, trigger),
                        side, f"record_{trigger}")

    def record_super_evolve(self, side: int = 0) -> None:
        """記錄某方已發動超進化（side 0=我方、1=對手）。

        快照紫框偵測路徑：同一超進化者會在每次 Alt+S 重複
        被偵測，故僅 False->True 轉換時計次/扣 SEP，避免
        重複快照灌水。已知限制：第二次超進化（has 已 True）
        紫框路徑分辨不出、不計次，須靠 record_evolve 明確
        事件或 EP/SEP 圓球觀測校正（update_resources）。
        進化本身不計連携（與 sim 一致）。
        """
        self._ensure_counters()
        already = (self.has_super_evolved if side == 0
                   else self.opp_has_super_evolved)
        if not already:
            self.record_evolve(side, super_evolve=True)

    def set_earth_sigils(self, count: int) -> int:
        self.earth_sigils = clamp_int(count, 0, MAX_EARTH_SIGILS)
        return self.earth_sigils

    def update_resources(self, obs: dict) -> None:
        """以觀測值更新資源狀態；obs 中 <欄位>_ok 為 False 時標記低信心，
        且不覆寫 last-known 值（由呼叫端保證傳入的是 fallback 值）。

        Step 25A：墓地變化量記錄於 _last_graveyard_delta（連携
        推估佐證：離手從者+墓地增加≈進場後死亡或棄置，僅供
        信心判斷不直接計連携，法術進墓地會高估）；obs 明確提供
        計數器欄位時視為實測覆寫推估值。
        """
        self._ensure_counters()
        fields = {
            "ep": (0, MAX_EP), "sep": (0, MAX_SEP),
            "opp_ep": (0, MAX_EP), "opp_sep": (0, MAX_SEP),
            "earth_sigils": (0, MAX_EARTH_SIGILS),
            "graveyard": (0, MAX_GRAVEYARD),
            "opp_graveyard": (0, MAX_GRAVEYARD),
            "combo_count": (0, MAX_COMBO),
        }
        for name, (lo, hi) in fields.items():
            if name in obs and obs[name] is not None:
                old = getattr(self, name)
                new = clamp_int(obs[name], lo, hi, old)
                setattr(self, name, new)
                if name in ("graveyard", "opp_graveyard") \
                        and obs.get(f"{name}_ok", True):
                    side = 0 if name == "graveyard" else 1
                    self._last_graveyard_delta[side] = max(
                        0, new - old)
                if obs.get(f"{name}_ok", True):
                    self.low_confidence_fields.discard(name)
                else:
                    self.low_confidence_fields.add(name)
        for key, attr, idx, cap in (
                ("evidence_count", "evidence_count", 0, MAX_EVIDENCE),
                ("opp_evidence_count", "evidence_count", 1,
                 MAX_EVIDENCE),
                ("rally_count", "rally_count", 0, MAX_RALLY),
                ("opp_rally_count", "rally_count", 1, MAX_RALLY),
                ("rally_this_turn", "rally_this_turn", 0, MAX_RALLY),
                ("opp_rally_this_turn", "rally_this_turn", 1,
                 MAX_RALLY),
                ("fusion_count", "fusion_count", 0, MAX_FUSION),
                ("opp_fusion_count", "fusion_count", 1, MAX_FUSION),
                ("faith_count", "faith_count", 0, MAX_FAITH),
                ("opp_faith_count", "faith_count", 1, MAX_FAITH),
                ("evolve_count", "evolve_count", 0, 99),
                ("opp_evolve_count", "evolve_count", 1, 99)):
            if obs.get(key) is not None \
                    and obs.get(f"{key}_ok", True) is not False:
                # Step26D：明確值覆寫須同步推估狀態——rally
                # 明確總數已含離手 pending，清 pending 防
                # resource_state 重複疊加；evidence 明確值
                # 同步 extra（explicit-baseline），後續回合
                # 基線成長不被舊 extra 重複計、亦不拉回。
                # ok=False 的低信心值不覆寫（原僅不標 high）。
                values = getattr(self, attr)
                values[idx] = clamp_int(
                    obs[key], 0, cap, values[idx])
                if attr == "rally_count":
                    self._pending_rally[idx] = 0
                elif attr == "evidence_count":
                    self._evidence_extra[idx] = values[idx]
                kind = attr.replace("_count", "").replace(
                    "_this_turn", "")
                if kind in self.counter_confidence:
                    self.counter_confidence[kind] = "high"
        if obs.get("has_super_evolved"):
            self.has_super_evolved = True
        if obs.get("opp_has_super_evolved"):
            self.opp_has_super_evolved = True
        # 對手職業：僅在呼叫端提供明確辨識結果時才接受，否則保留 unknown
        opp_class = obs.get("opp_class_id")
        if opp_class and opp_class != "unknown":
            self.opp_class_id = str(opp_class)

    def resource_state(self) -> dict:
        """回傳可直接餵給 apply_snapshot_state 的狀態 dict。

        Step 25A 計數器為有效值：連携含尚未與場上差分對帳的
        離手從者 pending；證據先依回合基線刷新。
        """
        self._ensure_counters()
        self.refresh_evidence()
        return {
            "ep": self.ep, "sep": self.sep,
            "opp_ep": self.opp_ep, "opp_sep": self.opp_sep,
            "combo_count": self.combo_count,
            "earth_sigils": self.earth_sigils,
            "graveyard": self.graveyard,
            "opp_graveyard": self.opp_graveyard,
            "has_super_evolved": self.has_super_evolved,
            "opp_has_super_evolved": self.opp_has_super_evolved,
            "evidence_count": self.evidence_count[0],
            "opp_evidence_count": self.evidence_count[1],
            "rally_count": clamp_int(
                self.rally_count[0] + self._pending_rally[0],
                0, MAX_RALLY),
            "opp_rally_count": clamp_int(
                self.rally_count[1] + self._pending_rally[1],
                0, MAX_RALLY),
            "rally_this_turn": clamp_int(
                self.rally_this_turn[0] + self._pending_rally[0],
                0, MAX_RALLY),
            "opp_rally_this_turn": clamp_int(
                self.rally_this_turn[1] + self._pending_rally[1],
                0, MAX_RALLY),
            "fusion_count": self.fusion_count[0],
            "opp_fusion_count": self.fusion_count[1],
            "faith_count": self.faith_count[0],
            "opp_faith_count": self.faith_count[1],
            "emblems": [dict(e) for e in self.emblems[0]],
            "opp_emblems": [dict(e) for e in self.emblems[1]],
            "evolve_count": self.evolve_count[0],
            "opp_evolve_count": self.evolve_count[1],
            "evolved_this_turn": self.evolved_this_turn[0],
            "opp_evolved_this_turn": self.evolved_this_turn[1],
        }

    @staticmethod
    def _obs_snapshot(obs: dict) -> dict:
        """取血量/PP 快照（誤退出續接判定用）；缺欄位不填。"""
        snap = {}
        for key in ("my_hp", "opp_hp", "my_max_pp"):
            value = obs.get(key)
            if isinstance(value, (int, float)) \
                    and obs.get(f"{key}_ok", True) is not False:
                snap[key] = value
        return snap

    @staticmethod
    def _obs_now(obs: dict) -> float:
        """obs 可注入 now/timestamp（測試）；否則 monotonic。"""
        for key in ("now", "timestamp"):
            value = obs.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return time.monotonic()

    def update(self, obs: dict):
        # Step 20: 明確非對局畫面時回 IDLE 且不更新 belief/seen/
        # combo（選單 OCR 垃圾值不可污染狀態）；obs 未含 in_match
        # 為舊呼叫端/測試，維持既有行為視為對局中。
        if obs.get("in_match") is False:
            # Step 21 S4: 僅首次退出記錄時刻/快照，後續非對局
            # tick 不延長寬限（否則選單停留多久都算寬限內）。
            was_active = getattr(self, "_match_active", False) \
                or self.phase not in (MatchPhase.IDLE,)
            if was_active and getattr(self, "_exited_at", None) is None:
                self._exited_at = self._obs_now(obs)
                self._exit_snapshot = getattr(
                    self, "_last_match_snapshot", None)
            self.phase = MatchPhase.IDLE
            self._match_active = False
            self.last_hand_count = None
            self._prev_hand_counter = None
            # Step 25A: 等待對局不累積計數器，亦不重置——誤退出
            # 寬限續接保留累積；真正新對局由 reset_match 清除。
            # 場上差分基準保留，重入可計缺席期間進場。
            return
        # 對局中 tick 更新最近快照（欄位齊全才覆寫，避免
        # 部分 OCR 失敗把完整快照洗成殘缺）。
        snap = self._obs_snapshot(obs)
        if len(snap) == 3:
            self._last_match_snapshot = snap
        entered_match = False
        if obs.get("in_match") is True and not getattr(
                self, "_match_active", False) \
                and not obs.get("is_mulligan"):
            # Step 21 S4: 誤退出寬限——距退出 <10 秒且血量/PP
            # 連續視為同一局續接，不重置 belief/seen/match_id；
            # 手牌基準已於退出時清除，重入首 tick 僅重建基準，
            # 不會把手牌差分誤記 seen。否則自選單/結算進入
            # 新對局：正確重置，不殘留上一局狀態。
            exited_at = getattr(self, "_exited_at", None)
            elapsed = (self._obs_now(obs) - exited_at
                       if exited_at is not None else None)
            if match_resume_continuous(
                    getattr(self, "_exit_snapshot", None), snap,
                    elapsed):
                self._match_active = True
                self._exited_at = None
                self._exit_snapshot = None
                print(f"[FSM] 誤退出寬限續接對局 #{self.match_id}"
                      f"（退出 {elapsed:.1f}s，血量/PP 連續），"
                      "不重置 belief/seen")
            else:
                self.reset_match("進入對局畫面")
            entered_match = True
        if obs.get("is_gameover"):
            self.phase = MatchPhase.GAME_OVER
            return

        cur_max_pp = obs.get("my_max_pp", 0)
        # Step 27: 畫面多訊號偵測（mulligan_screen）認定換牌
        # 時不要求血量 HUD——換牌畫面未必顯示雙方血量，舊
        # 條件（血量相等 20-30）會把已偵測的換牌擋在 FSM 外。
        # legacy 路徑維持血量條件防誤判。
        if obs.get("is_mulligan") and (
                obs.get("mulligan_screen")
                or (obs.get("my_hp") == obs.get("opp_hp")
                    and isinstance(obs.get("my_hp"), (int, float))
                    and 20 <= obs["my_hp"] <= MAX_LEADER_HP)):
            if self.phase != MatchPhase.MULLIGAN:
                self.reset_match("開局換牌介面")
                self.phase = MatchPhase.MULLIGAN
            # Step 28B: 先後手僅由行動順序面板明確值傳入
            # （起手皆 4 張，不以張數推斷）；計數器維持 0
            # （回合尚未開始，證據基線不啟動）。
            self._infer_first_player(obs, entered=True)
            return

        if entered_match:
            pass  # 本 tick 已重置，避免 match_id 重複 +1
        elif self.last_max_pp >= 2 and cur_max_pp in (0, 1):
            self.reset_match(f"最大 PP 不可逆回退 ({self.last_max_pp}->{cur_max_pp})")
        elif self.phase in (MatchPhase.IDLE, MatchPhase.GAME_OVER) and cur_max_pp in (0, 1):
            self.reset_match("進入 Turn 1")

        self.last_max_pp = max(self.last_max_pp, cur_max_pp)
        # Step 7: 以 max_pp 校正回合數，避免漏接回合切換邊緣時
        # turn 永久落後（實機 Turn 2 / PP 0/6）。只升不降。
        self.turn = estimate_turn(self.turn, cur_max_pp)
        new_phase = MatchPhase.MY_TURN if obs.get("is_my_turn") else MatchPhase.OPP_TURN
        self._ensure_counters()
        if self.phase == MatchPhase.OPP_TURN and new_phase == MatchPhase.MY_TURN:
            self.turn += 1
            # 新的我方回合：combo 強制歸零，手牌基準重置待重新觀測
            self.combo_count = 0
            self.last_hand_count = None
            # Step 25A: 對手回合結束，本回合連携歸零（與 sim 一致）
            # Step183：雙方一併歸零，敵方回合中我方進場不外洩
            # 到我方下一回合（與 sim 回合切換重置一致）。
            self.rally_this_turn = [0, 0]
            self.evolved_this_turn = [False, False]
        elif self.phase == MatchPhase.MY_TURN \
                and new_phase == MatchPhase.OPP_TURN:
            # Step 25A: 我方回合結束，結算離手從者 pending 連携
            # 後本回合連携歸零；場上舊基準標 stale 防重複計。
            if self._pending_rally[0]:
                self.rally_count[0] = clamp_int(
                    self.rally_count[0] + self._pending_rally[0],
                    0, MAX_RALLY)
                self._counter_event(
                    "rally", 0, self._pending_rally[0],
                    "hand_left_flush")
                self._pending_rally[0] = 0
                if self._prev_board_counter[0] is not None \
                        or self._prev_board_count[0] is not None:
                    self._board_baseline_stale[0] = True
            # Step183：雙方一併歸零（見上方）
            self.rally_this_turn = [0, 0]
            self.evolved_this_turn = [False, False]
        self.phase = new_phase
        if new_phase == MatchPhase.MY_TURN:
            self._had_my_turn = True
        else:
            self._had_opp_turn = True
        if isinstance(cur_max_pp, (int, float)) and cur_max_pp >= 1:
            self._last_max_pp_obs = int(cur_max_pp)
        # Step 25A: 先後手推斷 + 證據基線刷新（回合推導只升不降，
        # 漏接切換邊緣亦可由 turn/max_pp 校正，不永久落後）。
        self._infer_first_player(obs, entered=entered_match)
        self.refresh_evidence()
        for key in ("hand_cards", "my_board_cards", "opp_board_cards"):
            if obs.get(key):
                self.register_cards(obs[key])

        self.update_resources(obs)
        if obs.get("hand_ids") is not None:
            # Step 2: 以 id 差分同時更新 combo 與 seen_self_cards
            self.observe_hand_cards(
                obs["hand_ids"],
                is_my_turn=(new_phase == MatchPhase.MY_TURN))
        elif obs.get("hand_count") is not None:
            self.observe_hand_count(obs["hand_count"],
                                    is_my_turn=(new_phase == MatchPhase.MY_TURN))

        # Step 24: 徽章辨識職業同步 belief（舊版僅存 FSM，
        # belief 永遠 unknown 停留在跨職業 prior）。
        opp_class = obs.get("opp_class_id")
        if opp_class and opp_class != "unknown":
            setter = getattr(self.belief, "set_opp_class", None)
            if callable(setter):
                setter(str(opp_class), source="icon")
        # Step 2: 對手場上卡以差分去重記錄，避免每 tick 灌水。
        # obs 未含 opp_board_ids 代表未觀測，不呼叫（勿與空場混淆）。
        opp_newly_exposed = None
        if "opp_board_ids" in obs and obs["opp_board_ids"] is not None:
            observe = getattr(self.belief, "observe_opponent_board", None)
            if observe is not None:
                opp_newly_exposed = observe(obs["opp_board_ids"])
            else:
                for cid in obs["opp_board_ids"]:
                    self.belief.record_opponent_card(cid)
        # Step 25A: 場上進場差分對帳連携 + 新曝光融合/證據。
        # obs 未含場上欄位代表未觀測，不呼叫（pending 保留待
        # 下次觀測或回合結束結算，resource_state 有效值含之）。
        if any(obs.get(k) is not None for k in (
                "my_board_count", "opp_board_count",
                "my_board_ids", "opp_board_ids")):
            self.observe_board_state(
                my_count=obs.get("my_board_count"),
                opp_count=obs.get("opp_board_count"),
                my_ids=obs.get("my_board_ids"),
                opp_ids=obs.get("opp_board_ids"),
                opp_newly_exposed=opp_newly_exposed)
        # Step 24: 曝光推斷職業回同步 FSM 供狀態/diag 顯示
        inferred = getattr(self.belief, "active_class_id", None)
        if inferred and inferred != "unknown":
            self.opp_class_id = str(inferred)


class ScreenPerception:
    def __init__(self, db: CardDatabase, deck_mgr: PlayerDeckManager, belief: OpponentBeliefTracker):
        self.db = db
        self.deck_mgr = deck_mgr
        self.belief = belief
        self.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
        self.fsm = MatchLifecycleTracker(belief)
        # Step 1: OCR/圓球讀取失敗時回退的 last-known 值與最近一次快照診斷
        self.last_known = {
            "my_hp": 20, "opp_hp": 20, "ep": MAX_EP, "sep": MAX_SEP,
            "opp_ep": MAX_EP, "opp_sep": MAX_SEP,
            "my_graveyard": 0, "opp_graveyard": 0,
        }
        self.last_snapshot_meta: dict = {}
        # Step 2: 最近一次觀測到的我方手牌 id（供記牌器面板扣除手牌）
        self.last_hand_ids: list[str] = []
        # 最近一次偵測到的雙方場上格子（置中排版，供 overlay 對位）
        self.last_board_boxes: dict = {"my": [], "opp": []}
        # Step 9: 最近一次手牌張數三策略原始結果（diag 定版用）
        self.last_hand_count_strategies: dict = {}
        # Step 15: 對手職業徽章模板（data/class_icons/，無模板維持 unknown）
        self._class_icon_templates = None
        # Step 17: 辨識信心統計（對局紀錄用）、最近手牌完整資料
        # （換牌建議用）、最近血量觀測（結果判定用）
        self.recognition_stats = {"high": 0, "medium": 0,
                                  "low": 0, "unknown": 0}
        self._stats_match_id = 0
        self.last_hand_cards: list[dict] = []
        self.last_hp = {"my_hp": 20, "opp_hp": 20,
                        "my_hp_ok": False, "opp_hp_ok": False}
        # Step 20: 對局畫面偵測去抖與手牌是否已觀測
        self._in_match_debouncer = InMatchDebouncer()
        self.in_match = False
        self.last_in_match_detail = {"in_match": False, "score": 0,
                                     "signals": {}}
        self.hand_observed = False
        # Step 24: 牌庫張數 OCR（確認後供特殊模式標示）與
        # 特殊模式狀態；last_known 另存 PP 供快照 OCR 失敗回退
        self.last_deck_counts = {"my": None, "opp": None,
                                 "my_ok": False, "opp_ok": False}
        self._deck_count_candidate = None
        self._deck_confirmed_value = None
        self._deck_confirmed_age = 0
        self._special_mode_latch = None
        self._special_hp_streak = {"my": 0, "opp": 0}
        self.last_special_mode = detect_special_mode({})
        # Step 27: 換牌畫面偵測/格位辨識快取。建議僅在偵測
        # 到換牌畫面且 8 格辨識完整時產生；離開換牌/非對局
        # 時清除，overlay 不殘留。先後手以行動順序面板 OCR
        # 多 tick 投票（單 tick 誤讀先攻/後攻不直接定案）。
        self.last_mulligan_detail: dict = {}
        self.last_mulligan_slots: list = []
        self.last_mulligan_advice: dict | None = None
        self.last_mulligan_withheld: str | None = None
        self._mulligan_miss_streak = 0
        self._mulligan_slot_pattern = None
        self._mulligan_order_votes = {True: 0, False: 0}
        self._mulligan_static_ticks = 0
        self._mulligan_probe_age = 0
        self.last_opp_class_crop = None
        self.last_my_class_crop = None
        self._lock = threading.RLock()
        self.ocr = RapidOCR()
        self.camera = None
        try:
            import dxcam
            self.camera = dxcam.create(output_color="BGR")
        except Exception as e:
            print(f"[Perception] dxcam 初始化警告: {e}")

    def _crop(self, frame: np.ndarray, norm_box: tuple) -> np.ndarray:
        h, w, _ = frame.shape
        return frame[int(norm_box[1]*h):int(norm_box[3]*h), int(norm_box[0]*w):int(norm_box[2]*w)]

    def _ocr_text(self, img: np.ndarray) -> str | None:
        """前處理後執行 OCR 並合併多段文字；例外/空結果回 None。"""
        if img is None or getattr(img, "size", 0) == 0:
            return None
        try:
            res, _ = self.ocr(prepare_ocr_image(img))
        except Exception:
            return None
        return join_ocr_segments(res)

    def _read_int_safe(self, img: np.ndarray, key: str, default: int,
                       lo: int, hi: int) -> tuple[int, bool]:
        """讀取整數並 clamp；失敗回 (last-known 或 default, False) 標記低信心。"""
        fallback = self.last_known.get(key, default)
        value, ok = parse_ocr_int(self._ocr_text(img), fallback, lo, hi)
        if ok:
            self.last_known[key] = value
        return value, ok

    def _read_int(self, img: np.ndarray, default: int = 0) -> int:
        value, _ = parse_ocr_int(self._ocr_text(img), default, 0, 999)
        return value

    def _read_orb_count(self, frame: np.ndarray, roi_key: str,
                        hsv_range: tuple, key: str,
                        max_orbs: int = 2) -> tuple[int, bool]:
        """以菱形中心取樣分類 EP/SEP，回傳剩餘點數（lit+locked）。

        ROI 為主戰者下方金/紫徽章底部的兩顆菱形。整格色彩比例會被
        徽章光暈灌水（第二輪實機：對手 EP 一亮一暗整格皆 >0.30），
        故只取每格中心 40%x40% 區域分類：亮色=lit、深暗=spent、
        灰色=locked（未解鎖但點數仍在，與模擬器 ep/sep 語意一致，
        可用時機由 legal mask 的回合門檻把關）。
        """
        fallback = clamp_int(self.last_known.get(key, max_orbs), 0, max_orbs)
        box = ROI_MAP.get(roi_key)
        if not box:
            return fallback, False
        img = self._crop(frame, box)
        if img is None or img.size == 0 or img.shape[1] < max_orbs:
            return fallback, False
        cell_w = img.shape[1] // max_orbs
        states = []
        for i in range(max_orbs):
            cell = img[:, i * cell_w:(i + 1) * cell_w]
            h, w = cell.shape[:2]
            center = cell[int(h * 0.3):int(h * 0.7),
                          int(w * 0.3):int(w * 0.7)]
            if center.size == 0:
                return fallback, False
            ratio = self._color_ratio(center, hsv_range)
            hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
            mean_v = float(hsv[:, :, 2].mean())
            states.append(classify_orb_cell(ratio, mean_v))
        count = clamp_int(
            sum(1 for s in states if s in ("lit", "locked")), 0, max_orbs)
        self.last_known[key] = count
        return count, True

    def _extract_class_icon(self, frame: np.ndarray,
                            roi_key: str = "opp_class_icon") -> dict:
        """職業圓形圖示模板比對（Step 15 框架，Step 24 校準 ROI）。

        ROI 中心依單人 BOSS 戰截圖：對手 (1295,95)、我方
        (330,910)。模板來自 data/class_icons/<class_id>.png；
        無模板、信心或 margin 不足維持 "unknown"，不臆測
        （此時 belief 改依曝光卡職業推斷）。回傳含 roi、
        center_px、crop_path（diag 存檔路徑）供實機校準。
        """
        box = ROI_MAP.get(roi_key)
        crop_name = f"{roi_key}_crop.png"
        result = {"opp_class_id": "unknown", "icon_shape": None,
                  "roi": box, "crop_path": f"data/{crop_name}",
                  "templates": 0}
        if not box:
            return result
        img = self._crop(frame, box)
        shape = tuple(img.shape) if img is not None and img.size else None
        if roi_key == "opp_class_icon":
            self.last_opp_class_crop = img if shape else None
        elif roi_key == "my_class_icon":
            self.last_my_class_crop = img if shape else None
        h, w = frame.shape[:2]
        result.update({
            "icon_shape": shape,
            "center_px": (round((box[0] + box[2]) / 2 * w),
                          round((box[1] + box[3]) / 2 * h)),
            "box_px": (round(box[0] * w), round(box[1] * h),
                       round(box[2] * w), round(box[3] * h)),
        })
        if getattr(self, "_class_icon_templates", None) is None:
            try:
                from class_icon import load_class_icon_templates
                self._class_icon_templates = load_class_icon_templates()
            except Exception:
                self._class_icon_templates = {}
        result["templates"] = len(self._class_icon_templates)
        if shape and self._class_icon_templates:
            try:
                from class_icon import match_class_icon
                matched = match_class_icon(img, self._class_icon_templates)
                result.update(matched)
            except Exception:
                pass
        return result

    def _extract_opp_class_icon(self, frame: np.ndarray) -> dict:
        return self._extract_class_icon(frame, "opp_class_icon")

    def _read_deck_count(self, frame: np.ndarray,
                         roi_key: str) -> tuple[int | None, bool]:
        """讀牌庫張數數字（Step 24，ROI 待 diag 校準）。"""
        box = ROI_MAP.get(roi_key)
        if not box:
            return None, False
        return parse_deck_count_text(
            self._ocr_text(self._crop(frame, box)))

    def _confirm_deck_count(self, value, ok: bool):
        """牌庫數確認（Step 24/25C）：連續兩 tick 讀值相差 <=1
        才確認供特殊模式標示，避免單 tick OCR 誤讀（如把
        其他數字讀成 45）誤標；對局訊號加權可用未確認值，
        因仍須血量核心訊號把關。回傳確認值或 None。

        Step 25C（補充 A）：OCR 失敗清除 candidate——「45、
        失敗、44」不再被當連續兩 tick 確認；確認值有齡期，
        連續 DECK_CONFIRMED_MAX_AGE tick 未再確認後過期回
        None，顯示 note 不再長期用陳舊張數（latch 本身不受
        過期影響，見 _update_special_mode）。
        """
        confirmed = getattr(self, "_deck_confirmed_value", None)
        age = getattr(self, "_deck_confirmed_age", 0)
        if not ok or value is None:
            self._deck_count_candidate = None
            age += 1
            if age > DECK_CONFIRMED_MAX_AGE:
                confirmed = None
            self._deck_confirmed_value = confirmed
            self._deck_confirmed_age = age
            return confirmed
        candidate = getattr(self, "_deck_count_candidate", None)
        self._deck_count_candidate = value
        if candidate is not None and abs(value - candidate) <= 1:
            self._deck_confirmed_value = value
            self._deck_confirmed_age = 0
            return value
        # 未確認的新讀值：舊確認值齡期推進，過期即清除
        age += 1
        if age > DECK_CONFIRMED_MAX_AGE:
            confirmed = None
        self._deck_confirmed_value = confirmed
        self._deck_confirmed_age = age
        return confirmed

    def _reset_special_mode_state(self):
        """離開對局/新局重置（Step 25C）：清 latch、血量確認
        streak 與牌庫 candidate/確認值，上一局特殊模式不
        殘留至選單或下一局。"""
        self._special_mode_latch = None
        self._special_hp_streak = {"my": 0, "opp": 0}
        self._deck_count_candidate = None
        self._deck_confirmed_value = None
        self._deck_confirmed_age = 0
        self.last_special_mode = detect_special_mode({})

    def _update_special_mode(self, my_hp, my_hp_ok, opp_hp,
                             opp_hp_ok, deck_confirmed) -> dict:
        """特殊模式確認+latch（Step 25C，僅確認對局中呼叫）。

        觸發只接受確認訊號：任一血量 >20（且 <=30、ok）連續
        SPECIAL_HP_CONFIRM_TICKS tick，或牌庫兩 tick 確認值
        >40（deck_confirmed 來自 _confirm_deck_count）。
        一旦確認 latch 至離開對局（_reset_special_mode_state）：
        之後血量/牌庫降回門檻、OCR 失敗或確認值過期皆不消失；
        note 僅在當下確認牌庫 >40 時顯示張數，否則用通用
        note，不顯示陳舊張數。回傳並更新 last_special_mode。
        """
        streak = getattr(self, "_special_hp_streak", None)
        if not isinstance(streak, dict):
            streak = self._special_hp_streak = {"my": 0, "opp": 0}
        for key, hp, ok in (("my", my_hp, my_hp_ok),
                            ("opp", opp_hp, opp_hp_ok)):
            if (ok and isinstance(hp, (int, float))
                    and 20 < hp <= MAX_LEADER_HP):
                streak[key] = streak.get(key, 0) + 1
            else:
                streak[key] = 0
        obs = {
            "my_hp": my_hp, "opp_hp": opp_hp,
            "my_hp_ok": streak["my"] >= SPECIAL_HP_CONFIRM_TICKS,
            "opp_hp_ok": streak["opp"] >= SPECIAL_HP_CONFIRM_TICKS,
            "my_deck_count": deck_confirmed,
            "my_deck_count_ok": deck_confirmed is not None,
        }
        instant = detect_special_mode(obs)
        latch = getattr(self, "_special_mode_latch", None)
        if instant["special"] and latch is None:
            latch = self._special_mode_latch = dict(instant)
        if latch is not None:
            result = dict(latch)
            result["special"] = True
            result["latched"] = True
            result["label"] = "單人/特殊模式"
            # 當下觀測欄位用最新確認值，不沿用 latch 時陳舊值
            result["my_hp"] = my_hp if my_hp_ok else None
            result["opp_hp"] = opp_hp if opp_hp_ok else None
            result["my_deck_count"] = deck_confirmed
            if (deck_confirmed is not None
                    and 40 < deck_confirmed <= DECK_COUNT_MAX):
                result["note"] = (
                    f"牌庫顯示{int(deck_confirmed)}，記牌以40張"
                    "牌組計（單人/特殊模式，不誤扣）")
            else:
                result["note"] = ("單人/特殊模式：記牌以40張牌組"
                                  "計，不誤扣")
            self.last_special_mode = result
            return result
        self.last_special_mode = instant
        return instant

    def special_mode_snapshot(self) -> dict:
        """特殊模式狀態複本（記牌器標示用，Step 24）。"""
        with self._perception_lock():
            return dict(getattr(self, "last_special_mode", None)
                        or detect_special_mode({}))

    def counter_state_snapshot(self) -> dict:
        """計數器狀態複本（Step 25A，狀態列/diag 用）。"""
        with self._perception_lock():
            return self.fsm.counter_state()

    def _color_ratio(self, img: np.ndarray, hsv_range: tuple) -> float:
        if img.size == 0:
            return 0.0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(hsv_range[0]), np.array(hsv_range[1]))
        return float(np.count_nonzero(mask)) / mask.size

    def _board_slot_score(self, frame: np.ndarray, box: tuple) -> float:
        """單一從者格子的佔據分數：攻擊徽章藍色比例 x2 + 肖像邊緣密度。

        實機量測：有從者藍徽章比例 0.24-0.34、邊緣密度 0.16-0.25；
        空位藍比例約 0、邊緣密度 0.02-0.07。護符無攻擊徽章，
        靠邊緣密度（約 0.20）補足。邊緣以 numpy 梯度計算，不依賴
        cv2.Canny，stub 環境亦可跑。
        """
        img = self._crop(frame, box)
        if img is None or img.size == 0:
            return 0.0
        h, w = img.shape[:2]
        atk_zone = img[int(h * 0.62):, :int(w * 0.42)]
        blue = self._color_ratio(atk_zone, HSV_ATK_BADGE_BLUE)
        upper = img[:int(h * 0.6), :]
        gray = upper.mean(axis=2) if upper.ndim == 3 else upper
        grad = np.zeros_like(gray, dtype=float)
        grad[:, :-1] += np.abs(np.diff(gray.astype(float), axis=1))
        grad[:-1, :] += np.abs(np.diff(gray.astype(float), axis=0))
        edge = float((grad > 40).mean())
        return 2.0 * blue + edge

    def detect_board_boxes(self, frame: np.ndarray,
                           side: str) -> list[tuple]:
        """偵測某方場上數量並回傳置中排版的格子 ROI 清單。

        場上從者依數量置中（第二輪實機確認），故逐一評估 0-5 隻
        假設的佔據分數總和（每格扣 0.10 懲罰避免高估），取最佳者。
        兩張實機圖驗證：我方 1/3 隻、對手 0/4 隻皆正確。
        """
        scores = {}
        for count in range(1, 6):
            boxes = board_slot_boxes(count, side)
            scores[count] = sum(
                self._board_slot_score(frame, b) for b in boxes
            ) - 0.10 * count
        count = choose_board_count(scores)
        return board_slot_boxes(count, side)


    # 卡名橫幅在手牌框內的相對位置（Step 8 量測）：框 y 825-1080，
    # 橫幅文字約 y 845-885、x 自費用圓圈右側起。裁切避開費用圓圈
    # （框左約 0-18%）；右界依張數調整（Step 10）：9 張壓縮時
    # 鄰卡圓圈進入框內約 67% 處，固定 0.99 會混入鄰卡卡名。
    HAND_NAME_BANNER = (0.16, 0.03, 0.99, 0.26)

    def _ocr_hand_name(self, slot_img: np.ndarray,
                       hand_count: int | None = None) -> str | None:
        if slot_img is None or getattr(slot_img, "size", 0) == 0:
            return None
        h, w = slot_img.shape[:2]
        fx1, fy1, fx2, fy2 = self.HAND_NAME_BANNER
        if hand_count:
            fx2 = hand_banner_x2(hand_count)
        banner = slot_img[int(h * fy1):int(h * fy2),
                          int(w * fx1):int(w * fx2)]
        if banner.size == 0:
            return None
        try:
            banner = cv2.resize(banner, (banner.shape[1] * 3,
                                         banner.shape[0] * 3),
                                interpolation=cv2.INTER_CUBIC)
        except Exception:
            pass
        try:
            res, _ = self.ocr(banner)
        except Exception:
            return None
        return join_ocr_segments(res)

    # 費用圓圈在手牌框內的相對位置（Step 10 量測）：圓圈中心
    # x=卡中心-77（框寬 190，中心 95）→ 框內約 9.5%；
    # y 約 865（框 y 825-1080）→ 約 16%。裁切取左上區域，
    # 避開卡名橫幅文字（x>=16%）與鄰卡圓圈（右側）。
    HAND_COST_ORB = (0.0, 0.0, 0.26, 0.32)

    def _ocr_hand_cost(self, slot_img: np.ndarray) -> int | None:
        """OCR 手牌費用圓圈數字（Step 11 消歧用），失敗回 None。"""
        if slot_img is None or getattr(slot_img, "size", 0) == 0:
            return None
        h, w = slot_img.shape[:2]
        fx1, fy1, fx2, fy2 = self.HAND_COST_ORB
        orb = slot_img[int(h * fy1):int(h * fy2),
                       int(w * fx1):int(w * fx2)]
        if orb.size == 0:
            return None
        for variant in hand_count_ocr_variants(orb):
            try:
                res, _ = self.ocr(variant)
                cost = parse_hand_cost_text(join_ocr_segments(res))
            except Exception:
                cost = None
            if cost is not None:
                return cost
        return None

    def identify_hand_slot(self, slot_img: np.ndarray,
                           hand_count: int | None = None) -> dict:
        """單張手牌辨識（Step 8 卡名優先 + Step 9 雙證據）。

        回傳 {"card"(dict|None), "method", "confidence",
        "ocr_name", "name_match", "phash", "phash_best"}。
        裁決順序：
        1. 雙證據：卡名候選（candidates，含同分歧義）與 pHash
           候選 1 指向同一張卡（id 相同或卡名相同）時接受，
           即使 pHash 距離 14、margin 2（單 pHash 門檻外）；
           信心 medium（兩證據皆強時 high）。實機 diag 正是
           此情境：OCR「神域1」、pHash 候選 1 為神域的物證
           距離 14，舊版兩邊皆未達門檻而未辨識。
        2. 卡名比對明確（margin 足夠）採卡名；與嚴格 pHash
           衝突時信心 low。
        3. 卡名未達門檻但清理後文字與 pHash 候選 1 卡名
           相似度 >=0.5 且距離 <=20，視為弱雙證據接受 medium。
        4. 單 pHash 維持嚴格門檻（距離<=10、margin>=3）。
        皆失敗 card=None（unknown 佔位，不亂猜）。
        """
        ocr_name = self._ocr_hand_name(slot_img, hand_count)
        ocr_cost = self._ocr_hand_cost(slot_img)
        name_match = (self.db.match_card_name(ocr_name,
                                              ocr_cost=ocr_cost)
                      if ocr_name else None)
        phash = self.db.identify_crop_detailed(slot_img)
        ranked = self.db.rank_crop_candidates(slot_img, top_n=3)
        phash_best = ranked[0] if ranked else None
        phash_margin = (ranked[1]["dist"] - ranked[0]["dist"]
                        if len(ranked) >= 2 else 64)

        def _result(card_info, method, confidence, conflict=False):
            card = dict(card_info)
            card["id_confidence"] = confidence
            card["id_method"] = method
            return {"card": card, "method": method,
                    "confidence": confidence, "ocr_name": ocr_name,
                    "ocr_cost": ocr_cost,
                    "name_match": name_match, "phash": phash,
                    "phash_best": phash_best, "conflict": conflict}

        if name_match and phash_best:
            agree = next(
                (c for c in name_match.get("candidates", [name_match])
                 if str(c["id"]) == str(phash_best["id"])
                 or clean_ocr_card_name(c["name"])
                 == clean_ocr_card_name(phash_best["name"])), None)
            if agree is not None:
                strong = (agree["score"] >= 0.8
                          and name_match["margin"] >= 0.1
                          and phash_best["dist"] <= 10
                          and phash_margin >= 3)
                return _result(agree["card"], "name_ocr+phash",
                               "high" if strong else "medium")
        if name_match:
            conflict = bool(phash and str(phash["card"].get("id"))
                            != name_match["id"])
            confidence = ("low" if conflict else
                          "high" if name_match["score"] >= 0.8
                          and name_match["margin"] >= 0.1 else "medium")
            return _result(name_match["card"], "name_ocr",
                           confidence, conflict)
        if phash_best and ocr_name:
            sim = card_name_similarity(ocr_name, phash_best["name"])
            if sim >= 0.5 and phash_best["dist"] <= 20:
                return _result(phash_best["card"], "name_ocr+phash",
                               "medium")
        if phash:
            return _result(phash["card"], "phash", "medium")
        return {"card": None, "method": "unknown",
                "confidence": "low", "ocr_name": ocr_name,
                "ocr_cost": ocr_cost,
                "name_match": None, "phash": phash,
                "phash_best": phash_best, "conflict": False}

    def _count_cost_anchors(self, frame: np.ndarray) -> int:
        """以費用圓圈錨點估計手牌張數（手牌數 OCR 失敗時備援）。

        只看橫幅帶 y 820-920 的綠/紅圓圈輪廓，寬 30-60px，
        x 間距 <80px 的重複輪廓合併。卡圖綠色干擾可能高估，
        故僅作 OCR 失敗時的備援，不取代資訊列張數。
        """
        h, w = frame.shape[:2]
        band = frame[int(h * 820 / 1080):int(h * 920 / 1080),
                     int(w * 0.14):int(w * 0.86)]
        if band.size == 0:
            return 0
        try:
            return self._count_cost_anchors_inner(band)
        except Exception:
            return 0

    def _count_cost_anchors_inner(self, band: np.ndarray) -> int:
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array(HSV_GREEN_GLOW[0]),
                        np.array(HSV_GREEN_GLOW[1])),
            cv2.inRange(hsv, np.array(HSV_RED_COST[0]),
                        np.array(HSV_RED_COST[1])))
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if 30 <= cw <= 60 and 30 <= ch <= 60:
                centers.append(x + cw / 2)
        centers.sort()
        deduped = []
        for cx in centers:
            if not deduped or cx - deduped[-1] >= 80:
                deduped.append(cx)
        return min(9, len(deduped))

    def _count_name_banners(self, frame: np.ndarray) -> int:
        """以卡名橫幅帶的白色文字群集估計手牌張數（Step 9）。

        取橫幅帶 y 838-892、x 14%-86%，逐欄計算白色像素
        （亮且低飽和，卡名文字/費用數字）比例，交
        count_banner_clusters 數群集。與費用錨點（綠光干擾
        易高估）互相獨立，作為投票第三策略。
        """
        try:
            h, w = frame.shape[:2]
            band = frame[int(h * 838 / 1080):int(h * 892 / 1080),
                         int(w * 0.14):int(w * 0.86)]
            if band.size == 0 or band.ndim != 3:
                return 0
            arr = band.astype(int)
            bright = arr.min(axis=2) > 170
            low_sat = (arr.max(axis=2) - arr.min(axis=2)) < 60
            column_scores = (bright & low_sat).mean(axis=0)
            return count_banner_clusters(column_scores)
        except Exception:
            return 0

    def hand_count_strategies(self, frame: np.ndarray) -> dict:
        """手牌張數三策略原始結果 + 投票結論（Step 9，diag 用）。

        回傳 {"ocr_texts": {策略名: 原始文字}, "ocr_votes": [int],
        "anchors": int, "banner": int, "count": int, "ok": bool,
        "source": str}。diag 開頭印出此 dict 供定版：實機 6 張
        卻判 9 格時，可分辨是 OCR 誤讀 9、OCR 漏讀退錨點
        高估，還是橫幅群集誤判。
        """
        crop = self._crop(frame, ROI_MAP["my_hand_count"])
        ocr_texts, ocr_votes = {}, []
        for name, variant in hand_count_ocr_variants(crop):
            try:
                res, _ = self.ocr(variant)
                text = join_ocr_segments(res)
            except Exception:
                text = None
            ocr_texts[name] = text
            value, ok = parse_ocr_int(text, 0, 0, 9)
            # 兩位數（如誤讀「30」牌庫數）不可能是手牌張數，
            # 視為該策略失敗而非 clamp 成 9。
            digits = "".join(c for c in str(text or "") if c.isdigit())
            if ok and len(digits) == 1:
                ocr_votes.append(value)
        anchors = self._count_cost_anchors(frame)
        banner = self._count_name_banners(frame)
        count, ok, source = choose_hand_count(ocr_votes, anchors,
                                              banner)
        strategies = {"ocr_texts": ocr_texts, "ocr_votes": ocr_votes,
                      "anchors": anchors, "banner": banner,
                      "count": count, "ok": ok, "source": source}
        self.last_hand_count_strategies = strategies
        return strategies

    def _hand_count(self, frame: np.ndarray) -> tuple[int, bool, str]:
        """手牌張數：OCR 多前處理 + 錨點 + 橫幅群集投票（Step 9）。

        回傳 (count, ok, source)。Step 8 實機仍判 9 格（實際
        6 張）：單一 OCR 前處理漏讀/誤讀即退回易高估的費用
        錨點。多策略投票後，單一策略出錯不再決定格位；
        張數完全不明回 (0, False, "none")，不假設滿額。
        """
        s = self.hand_count_strategies(frame)
        return s["count"], s["ok"], s["source"]

    def identify_board_slot(self, slot_img: np.ndarray) -> tuple:
        """場上格子辨識（Step 18）：攻防徽章 OCR + 場上專用 pHash。

        回傳 (card_or_None, atk, hp)。攻防徽章位於框內下半部
        左右兩側（第二輪校準）；hp 讀不到（0）視為無攻防證據，
        不以 0/0 誤導消歧。舊 db 物件無 identify_board_crop
        時退回 identify_crop。
        """
        if slot_img is None or getattr(slot_img, "size", 0) == 0:
            return None, 0, 0
        h, w = slot_img.shape[:2]
        atk = self._read_int(slot_img[int(h * 0.62):, :int(w * 0.42)], 0)
        hp = self._read_int(slot_img[int(h * 0.62):, int(w * 0.58):], 0)
        ocr_atk = atk if hp > 0 else None
        ocr_hp = hp if hp > 0 else None
        identify = getattr(self.db, "identify_board_crop", None)
        card = identify(slot_img, ocr_atk=ocr_atk, ocr_hp=ocr_hp) \
            if callable(identify) else None
        if card is None:
            # 退回舊 identify_crop（門檻更嚴格，不增加誤判面；
            # 亦相容只 mock identify_crop 的舊測試/物件）
            card = self.db.identify_crop(slot_img)
        return card, atk, hp

    def extract_all_hand_cards(self, frame: np.ndarray, cur_pp: int,
                               hand_count_info=None) -> tuple[list[dict], list[tuple]]:
        h, w, _ = frame.shape
        # 手牌張數（資訊列 OCR，失敗以費用錨點備援）：張數已知時
        # 一律走依張數置中的槽位 + 卡名 OCR 辨識（Step 8），
        # 不對空格子辨識；張數完全不明才退回錨點裁切路徑。
        # Step36：hand_count_info=(count, ok, source) 由 tick 傳入
        # 已算結果，避免同 tick 重跑 3 次 OCR+錨點+橫幅投票。
        if hand_count_info is not None:
            hand_count, _hc_ok, _src = hand_count_info
        else:
            hand_count, _hc_ok, _src = self._hand_count(frame)
        if hand_count > 0:
            cards, boxes = [], []
            for box in hand_slot_boxes(hand_count):
                slot_img = self._crop(frame, box)
                result = self.identify_hand_slot(slot_img, hand_count)
                info = result["card"] or {
                    "id": "unknown_hand", "name": "未辨識手牌",
                    "cost": min(cur_pp, 2), "atk": 2, "hp": 2,
                    "type": "follower", "target": "none",
                    "keywords": [], "effects": {},
                    "id_confidence": "low", "id_method": "unknown",
                }
                cards.append(info)
                boxes.append(box)
            self._record_recognition(cards)
            return cards, boxes
        if hand_count == 0 and _src == "ocr":
            return [], []

        # 張數完全不明才退回費用錨點裁切路徑
        y0, x0 = int(h * 0.80), int(w * 0.14)
        band = frame[y0:h, x0:int(w * 0.86)]
        try:
            hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
            mask_g = cv2.inRange(hsv, np.array(HSV_GREEN_GLOW[0]), np.array(HSV_GREEN_GLOW[1]))
            mask_r = cv2.inRange(hsv, np.array(HSV_RED_COST[0]), np.array(HSV_RED_COST[1]))
            cost_mask = cv2.bitwise_or(mask_g, mask_r)
            contours, _ = cv2.findContours(cost_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            anchors = sorted(
                [cv2.boundingRect(c) for c in contours if 16 <= cv2.boundingRect(c)[2] <= 46],
                key=lambda b: b[0]
            )
        except Exception:
            anchors = []
        if not anchors:
            return [], []

        cards, boxes = [], []
        total = len(anchors)
        for idx, (cx, cy, _, _) in enumerate(anchors[:9]):
            angle = -12.0 + (24.0 * idx / max(1, total - 1)) if total > 1 else 0.0
            ry1, ry2 = max(0, cy - 8), min(band.shape[0], cy + 175)
            rx1, rx2 = max(0, cx - 8), min(band.shape[1], cx + 125)
            crop = band[ry1:ry2, rx1:rx2]
            if crop.size == 0:
                continue

            M = cv2.getRotationMatrix2D((crop.shape[1] / 2, crop.shape[0] / 2), angle, 1.0)
            upright = cv2.warpAffine(crop, M, (crop.shape[1], crop.shape[0]))
            info = self.db.identify_crop(upright)
            if not info:
                playable = self._color_ratio(crop, HSV_GREEN_GLOW) > 0.05
                info = {
                    "id": "unknown_hand", "name": "可出牌卡片" if playable else "高費保留牌",
                    "cost": min(cur_pp, 2) if playable else cur_pp + 2,
                    "atk": 2, "hp": 2, "type": "follower", "target": "none", "keywords": [], "effects": {}
                }
            cards.append(info)
            boxes.append(((x0 + rx1) / w, (y0 + ry1) / h, (x0 + rx2) / w, (y0 + ry2) / h))

        self._record_recognition(cards)
        return cards, boxes

    def _record_recognition(self, cards: list):
        """累積手牌辨識信心統計（Step 17 對局紀錄用）。

        新對局（match_id 變化）時自動歸零；舊測試以 __new__
        建構的物件缺欄位時以 getattr 防禦初始化。
        """
        stats = getattr(self, "recognition_stats", None)
        if stats is None:
            stats = self.recognition_stats = {
                "high": 0, "medium": 0, "low": 0, "unknown": 0}
            self._stats_match_id = 0
        match_id = getattr(getattr(self, "fsm", None), "match_id", 0)
        if match_id != getattr(self, "_stats_match_id", 0):
            self._stats_match_id = match_id
            for key in stats:
                stats[key] = 0
        for card in cards or []:
            conf = card.get("id_confidence") or "unknown"
            stats[conf if conf in stats else "unknown"] += 1

    def diagnose_hand_cards(self, frame: np.ndarray,
                            top_n: int = 3) -> list:
        """手牌辨識診斷（Step 7）：逐張回傳裁切與 pHash 候選排名。

        回傳 [{"index", "box"(正規化), "box_px", "crop"(BGR ndarray),
        "candidates": db.rank_crop_candidates 結果,
        "identified": identify_crop_detailed 結果或 None}]。
        格子依資訊列手牌張數置中槽位（與 extract_all_hand_cards
        的校驗路徑一致）；張數 OCR 失敗時退回滿額模板並由呼叫端
        提示。供 calibrator --mode identify 存 hand_crop_<i>.png
        與印出最佳/次佳距離、margin。
        """
        h, w, _ = frame.shape
        hand_count, hc_ok, source = self._hand_count(frame)
        # 只對實際張數的格子診斷，不辨識空格子（Step 8 前退回
        # 9 張模板，空格子也被辨識且格位全偏移）。
        boxes = hand_slot_boxes(hand_count)
        entries = []
        for idx, box in enumerate(boxes):
            crop = self._crop(frame, box)
            candidates = self.db.rank_crop_candidates(crop, top_n=top_n)
            result = self.identify_hand_slot(crop, hand_count)
            entries.append({
                "index": idx,
                "box": box,
                "box_px": (int(box[0] * w), int(box[1] * h),
                           int(box[2] * w), int(box[3] * h)),
                "crop": crop,
                "candidates": candidates,
                "identified": result["phash"],
                "ocr_name": result["ocr_name"],
                "ocr_cost": result.get("ocr_cost"),
                "name_match": result["name_match"],
                "method": result["method"],
                "confidence": result["confidence"],
                "conflict": result["conflict"],
                "card": result["card"],
                "hand_count": hand_count,
                "hand_count_source": source,
                "hand_count_ok": bool(hc_ok and hand_count > 0),
                "hand_count_strategies":
                    getattr(self, "last_hand_count_strategies", {}),
            })
        return entries

    def _background_tick_locked(self) -> str:
        if self.camera is None:
            return "未偵測到顯示擷取介面"
        raw = self.camera.grab()
        if raw is None:
            return ("等待對局（等待畫面更新）"
                    if not getattr(self, "in_match", False)
                    else f"對局 #{self.fsm.match_id} | 等待畫面更新")

        frame, change_ratio = self.ring_buffer.push(raw)

        # Step 20: 每 tick 先做輕量對局畫面偵測（血量/PP OCR、
        # 結束回合鈕顏色、手牌張數策略），即使畫面靜止也執行，
        # 否則切回選單後 change_ratio 歸零、永遠無法退出對局狀態
        # （實機：單人選單仍顯示上一局 Turn/對手推斷）。
        my_cur_pp, my_max_pp, pp_ok = parse_pp_text(
            self._ocr_text(self._crop(frame, ROI_MAP["my_pp"])))
        end_turn_blue_ratio = self._color_ratio(
            self._crop(frame, ROI_MAP["end_turn_btn"]),
            HSV_END_TURN_BLUE)
        is_my_turn = end_turn_blue_ratio > 0.04
        # Step 24: 血量 clamp 放寬至 30（單人模式 25 曾被夾
        # 成 20，換牌/特殊模式判定與快照血量皆失真）
        my_hp, my_hp_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["my_hp"]), "my_hp", 20,
            0, MAX_LEADER_HP)
        opp_hp, opp_hp_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["opp_hp"]), "opp_hp", 20,
            0, MAX_LEADER_HP)
        self.last_hp = {"my_hp": my_hp, "opp_hp": opp_hp,
                        "my_hp_ok": my_hp_ok, "opp_hp_ok": opp_hp_ok}
        if pp_ok:
            self.last_known["my_cur_pp"] = my_cur_pp
            self.last_known["my_max_pp"] = my_max_pp
        # Step 24: 牌庫張數 OCR（訊號加權用原始值、特殊模式
        # 標示用兩 tick 確認值，見 _confirm_deck_count）
        try:
            deck_raw, deck_raw_ok = self._read_deck_count(
                frame, "my_deck_count")
        except Exception:
            deck_raw, deck_raw_ok = None, False
        deck_confirmed = self._confirm_deck_count(
            deck_raw, deck_raw_ok)
        self.last_deck_counts = {
            "my": deck_confirmed, "opp": None,
            "my_ok": deck_confirmed is not None, "opp_ok": False,
            "my_raw": deck_raw, "my_raw_ok": deck_raw_ok}
        # Step 25C: 特殊模式改於確認 in_match 後以確認訊號
        # 更新 latch（見下方 _update_special_mode），選單/
        # 未確認 tick 不觸發、不殘留。
        try:
            hc = self.hand_count_strategies(frame)
            hand_count = hc.get("count")
            hand_count_ok = bool(hc.get("ok"))
        except Exception:
            hand_count, hand_count_ok = None, False

        phase_obs = {
            "my_hp": my_hp, "opp_hp": opp_hp,
            "my_hp_ok": my_hp_ok, "opp_hp_ok": opp_hp_ok,
            "my_max_pp": my_max_pp, "is_my_turn": is_my_turn,
            "hand_count": hand_count,
            "opp_board_count": None,
            "my_board_count": None,
            "mulligan_btn_text": None,
        }
        opp_board_boxes = None
        # 僅在可能為換牌階段時才做場地偵測與按鈕 OCR
        if (my_hp_ok and opp_hp_ok and my_hp == opp_hp
                and 20 <= my_hp <= MAX_LEADER_HP
                and my_max_pp <= 1 and not is_my_turn
                and hand_count == 4):
            opp_board_boxes = self.detect_board_boxes(frame, "opp")
            phase_obs["opp_board_count"] = len(opp_board_boxes)
            if not opp_board_boxes:
                phase_obs["my_board_count"] = len(
                    self.detect_board_boxes(frame, "my"))
                if not phase_obs["my_board_count"]:
                    phase_obs["mulligan_btn_text"] = self._ocr_text(
                        self._crop(frame, ROI_MAP["mulligan_btn"]))
        is_mulligan = detect_mulligan_phase(phase_obs)

        # Step 27: 換牌畫面多訊號偵測（標題/提示/決定鈕/
        # 行動順序，見 probe_mulligan_screen）。探測門檻：
        # 已在換牌階段、非對局（選單->換牌入口）、legacy
        # 前置條件成立（Turn1 備援）或 legacy 已認定；先以
        # 決定鈕藍色比例作便宜預門檻，藍色不足不做 OCR。
        # 靜止畫面重用上次探測結果省 OCR（畫面未變，結論
        # 不變）；決定鈕藍色由無到有（gated->blue）時重探。
        mulligan_detail = None
        mulligan_screen = False
        in_mulligan_phase = self.fsm.phase == MatchPhase.MULLIGAN
        legacy_possible = (
            my_hp_ok and opp_hp_ok and my_hp == opp_hp
            and 20 <= my_hp <= MAX_LEADER_HP
            and my_max_pp <= 1 and hand_count == 4)
        probe_gate = (in_mulligan_phase
                      or not getattr(self, "in_match", False)
                      or legacy_possible or is_mulligan)
        if probe_gate:
            try:
                decide_blue = self._color_ratio(
                    self._crop(frame, ROI_MAP["mulligan_btn"]),
                    HSV_MULLIGAN_BLUE)
            except Exception:
                decide_blue = 0.0
            last_detail = getattr(self, "last_mulligan_detail",
                                  None) or {}
            static = change_ratio < 0.012
            reuse = static and bool(last_detail) and (
                (in_mulligan_phase
                 and last_detail.get("is_mulligan"))
                or (not in_mulligan_phase
                    and not last_detail.get("is_mulligan")
                    and (not last_detail.get("gated")
                         or decide_blue < 0.10)))
            # 換牌中靜止重用至多 4 tick 強制重探：行動順序
            # 首次誤讀（先攻/後攻）時，靜止重用會鎖死錯誤
            # 先後手投票、建議永久扣留。
            if reuse and in_mulligan_phase:
                age = getattr(self, "_mulligan_probe_age", 0) + 1
                self._mulligan_probe_age = age
                if age >= 4:
                    reuse = False
                    self._mulligan_probe_age = 0
            if reuse:
                mulligan_detail = dict(last_detail, reused=True)
            elif decide_blue >= 0.10 or in_mulligan_phase \
                    or is_mulligan:
                try:
                    mulligan_detail = self.probe_mulligan_screen(
                        frame, blue_ratio=decide_blue)
                except Exception:
                    mulligan_detail = None
            else:
                mulligan_detail = {
                    "is_mulligan": False, "score": 0.0,
                    "signals": {}, "is_second": None,
                    "blue_ratio": decide_blue, "gated": True,
                    "texts": {}}
            if mulligan_detail is not None:
                self.last_mulligan_detail = mulligan_detail
                mulligan_screen = bool(
                    mulligan_detail.get("is_mulligan"))
                is_mulligan = is_mulligan or mulligan_screen
        # Step 27: 離開換牌去抖——單 tick OCR 閃爍不清除
        # 建議、不讓 FSM 誤轉回合後又重入重置 match_id；
        # 連續 2 tick 未偵測才認定離開並清快取。
        mulligan_held = False
        if in_mulligan_phase and not is_mulligan:
            streak = getattr(self, "_mulligan_miss_streak", 0) + 1
            self._mulligan_miss_streak = streak
            if streak < 2:
                is_mulligan = True
                mulligan_screen = True
                mulligan_held = True
            else:
                self._clear_mulligan_state()
        else:
            self._mulligan_miss_streak = 0

        detail = detect_in_match({
            "my_hp": my_hp, "opp_hp": opp_hp,
            "my_hp_ok": my_hp_ok, "opp_hp_ok": opp_hp_ok,
            "my_cur_pp": my_cur_pp, "my_max_pp": my_max_pp,
            "pp_ok": pp_ok,
            "end_turn_blue_ratio": end_turn_blue_ratio,
            "hand_count": hand_count,
            "hand_count_ok": hand_count_ok,
            "my_deck_count": deck_raw,
            "my_deck_count_ok": deck_raw_ok,
            "is_mulligan": is_mulligan,
        })
        debouncer = getattr(self, "_in_match_debouncer", None)
        if debouncer is None:
            debouncer = self._in_match_debouncer = InMatchDebouncer()
        was_in_match = getattr(self, "in_match", False)
        self.in_match = debouncer.update(
            detail["in_match"], strong=detail.get("strong", False))
        if not self.in_match:
            # 非對局：FSM 回 IDLE、不更新 belief/seen/記牌，
            # 清除手牌觀測，overlay 顯示等待對局。Step 25C：
            # 一併清特殊模式 latch/確認狀態（新局重置）。
            self._reset_special_mode_state()
            # Step 27: 非對局清除換牌快取，建議不殘留選單
            self._clear_mulligan_state()
            detail["special_mode"] = dict(self.last_special_mode)
            self.last_in_match_detail = detail
            self.hand_observed = False
            self.last_hand_ids = []
            self.last_hand_cards = []
            self.fsm.update({"in_match": False})
            return "等待對局（進入對局後自動開始記牌與推斷）"
        if not was_in_match:
            self.hand_observed = False
        # Step 25C: 確認對局中才以確認訊號更新特殊模式
        # latch；detail 的 special_mode 改為確認/latch 值，
        # 不暴露 detect_in_match 的 raw 未確認判定。
        self.last_special_mode = self._update_special_mode(
            my_hp, my_hp_ok, opp_hp, opp_hp_ok, deck_confirmed)
        detail["special_mode"] = dict(self.last_special_mode)
        self.last_in_match_detail = detail

        # Step 27: 換牌階段專屬處理（8 格辨識+建議），不走
        # 一般手牌/場上觀測——CHANGE 區卡片會被場上偵測
        # 誤認為從者、KEEP 區與底部手牌槽位不對齊。
        if is_mulligan:
            return self._mulligan_tick(
                frame, change_ratio, mulligan_detail, phase_obs,
                held=mulligan_held)

        # Step 27: 剛離開換牌（phase 仍 MULLIGAN）時即使畫面
        # 靜止也須走完整觀測讓 FSM 轉入回合，否則 phase 卡在
        # MULLIGAN、legacy 建議路徑可能以殘留手牌顯示。
        _poor = getattr(self,'_obs_quality_poor',False)
        _retry_tick = getattr(self,'_static_retry_tick',0)+1
        self._static_retry_tick=_retry_tick
        if change_ratio < 0.012 and was_in_match \
                and self.fsm.phase != MatchPhase.MULLIGAN \
                and not (_poor and _retry_tick % 8 == 0):
            return (f"對局 #{self.fsm.match_id} | Turn {self.fsm.turn} "
                    f"| {format_counter_state(self.fsm.counter_state())} "
                    f"| 對手: {self.belief.get_top_prediction_label()}")

        # 對局中且畫面有變化：完整觀測（手牌/場上/資源）
        hand_ids = None
        hand_cards = []
        try:
            # 簽名預檢相容舊 mock/子類（不以 TypeError 降級，
            # 避免內部 TypeError 被誤判重跑）
            import inspect as _inspect
            _kw = {}
            if hand_count is not None and "hand_count_info" in \
                    _inspect.signature(
                        self.extract_all_hand_cards).parameters:
                _kw["hand_count_info"] = (
                    hand_count, hand_count_ok,
                    hc.get("source", "none")
                    if isinstance(hc, dict) else "none")
            hand_cards, _ = self.extract_all_hand_cards(
                frame, my_cur_pp, **_kw)
            hand_ids = [c["id"] for c in hand_cards]
            self.last_hand_ids = list(hand_ids)
            self.last_hand_cards = list(hand_cards)
            self.hand_observed = True
        except Exception:
            hand_ids = None
        if opp_board_boxes is None:
            opp_board_boxes = self.detect_board_boxes(frame, "opp")
        opp_board_ids = []
        opp_board_cards = []
        for box in opp_board_boxes:
            card, _atk, _hp = self.identify_board_slot(
                self._crop(frame, box))
            if card:
                opp_board_ids.append(card["id"])
                opp_board_cards.append(card)
        # Step30: 未辨識格顯性化與品質旗標（靜止重試）；
        # Step31 #2：opp_unidentified_count 已正式初始化並
        # 跨局歸零（module_3），此處每次完整觀測覆寫。
        opp_unidentified = max(
            0, len(opp_board_boxes) - len(opp_board_ids))
        try:
            self.belief.opp_unidentified_count = opp_unidentified
        except Exception:
            pass
        unknown_hand = sum(
            1 for c in hand_ids or [] if str(c) == "unknown_hand")
        hand_poor = bool(
            hand_ids and unknown_hand > len(hand_ids) / 2)
        self._obs_quality_poor = bool(opp_unidentified or hand_poor)
        self.hand_observed = bool(hand_ids) and not hand_poor
        # Step 25A: 我方場上辨識供連携差分（須辨識卡型排除
        # 護符進場誤計連携；未辨識格不計 id 差分，離手 pending
        # 可補打出從者）。
        my_board_ids = []
        my_board_cards = []
        try:
            my_board_boxes = self.detect_board_boxes(frame, "my")
            my_board_count = len(my_board_boxes)
            for box in my_board_boxes:
                card, _atk, _hp = self.identify_board_slot(
                    self._crop(frame, box))
                if card:
                    my_board_ids.append(card["id"])
                    my_board_cards.append(card)
        except Exception:
            my_board_count = None
            my_board_ids = None

        ep, ep_ok = self._read_orb_count(frame, "ep_orbs", HSV_EP_ORB, "ep")
        sep, sep_ok = self._read_orb_count(frame, "sep_orbs", HSV_SEP_ORB, "sep")
        opp_ep, opp_ep_ok = self._read_orb_count(
            frame, "opp_ep_orbs", HSV_EP_ORB, "opp_ep")
        opp_sep, opp_sep_ok = self._read_orb_count(
            frame, "opp_sep_orbs", HSV_SEP_ORB, "opp_sep")
        my_gy, my_gy_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["my_graveyard"]),
            "my_graveyard", 0, 0, MAX_GRAVEYARD)
        opp_gy, opp_gy_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["opp_graveyard"]),
            "opp_graveyard", 0, 0, MAX_GRAVEYARD)

        # Step 24: 職業徽章辨識（有模板時）；結果經 FSM 同步
        # belief。無模板維持 unknown，belief 依曝光卡推斷。
        opp_class_id = None
        if getattr(self.belief, "active_class_id", "unknown") \
                == "unknown":
            try:
                icon = self._extract_opp_class_icon(frame)
                if icon.get("opp_class_id") not in (None, "unknown"):
                    opp_class_id = icon["opp_class_id"]
            except Exception:
                opp_class_id = None
        self.fsm.update({
            "in_match": True,
            "opp_class_id": opp_class_id,
            "my_hp": my_hp,
            "opp_hp": opp_hp,
            "is_mulligan": is_mulligan,
            "is_gameover": detect_gameover(phase_obs),
            "my_max_pp": my_max_pp,
            "is_my_turn": is_my_turn,
            "hand_ids": hand_ids,
            "hand_count": hand_count,
            "hand_cards": hand_cards,
            "opp_board_ids": opp_board_ids,
            "opp_board_cards": opp_board_cards,
            "opp_board_count": len(opp_board_boxes),
            "my_board_count": my_board_count,
            "my_board_ids": my_board_ids,
            "my_board_cards": my_board_cards,
            "my_deck_count": deck_confirmed,
            "my_deck_count_ok": deck_confirmed is not None,
            "ep": ep if ep_ok else self.fsm.ep, "ep_ok": ep_ok,
            "sep": sep if sep_ok else self.fsm.sep, "sep_ok": sep_ok,
            "opp_ep": opp_ep if opp_ep_ok else self.fsm.opp_ep,
            "opp_ep_ok": opp_ep_ok,
            "opp_sep": opp_sep if opp_sep_ok else self.fsm.opp_sep,
            "opp_sep_ok": opp_sep_ok,
            "graveyard": my_gy, "graveyard_ok": my_gy_ok,
            "opp_graveyard": opp_gy, "opp_graveyard_ok": opp_gy_ok,
        })
        mode_suffix = (" | 單人/特殊模式"
                       if self.last_special_mode.get("special")
                       else "")
        return f"對局 #{self.fsm.match_id} | Turn {self.fsm.turn} | {format_counter_state(self.fsm.counter_state())} | 牌組: {self.deck_mgr.active_deck_name or '自動'} | 對手: {self.belief.get_top_prediction_label()}{mode_suffix}"

    def _capture_full_snapshot_locked(self) -> tuple[SVHeadlessEnv | None, list[tuple]]:
        """按下 Alt+S 時執行完整盤面解析並組裝可推演的 SVHeadlessEnv。

        Step 1: ep/sep（雙方圓球色彩計數）、combo_count（FSM 手牌數推估）、
        earth_sigils（掃描我方場地護符）、graveyard（雙方 OCR）、
        has_super_evolved（FSM 記錄 + 場上紫框偵測）皆填入 env，
        不再使用預設值；讀不到的欄位回退 last-known 並記入
        self.last_snapshot_meta 標記低信心。ROI 已依 2026-12-12 實機截圖校準（SEP 語意仍待確認）。
        """
        if self.camera is None:
            return None, []
        raw = self.camera.grab()
        if raw is None:
            return None, []
        frame, _ = self.ring_buffer.push(raw)
        meta: dict = {"low_confidence": [], "fallbacks": {}}

        def note(key: str, ok: bool, value):
            if not ok:
                meta["low_confidence"].append(key)
                meta["fallbacks"][key] = value

        env = SVHeadlessEnv()
        env.turn = max(1, self.fsm.turn)
        env.active = 0
        # 第一層 Batch A：先攻座位解耦。我方恆 seat0；我方
        # 後攻時 first_player=1，sim 的 +PP 合法/g_vec[11]/
        # turn 遞增改依此判讀，不再把對手當後攻。先後手未知
        # （fsm.is_first_player=None）保守維持舊行為 0 並標
        # 低信心，不以手牌/牌庫張數推斷。
        _is_first = getattr(self.fsm, "is_first_player", None)
        if isinstance(_is_first, bool):
            env.first_player = 0 if _is_first else 1
        else:
            env.first_player = 0
            note("first_player", False, env.first_player)
        meta["first_player"] = {
            "seat": env.first_player,
            "is_first_player": _is_first,
            "source": getattr(
                self.fsm, "first_player_source", None)}
        # extra_pp_used 現行感知/FSM 無記錄來源（Bonus PP
        # 使用與否未被追蹤），維持預設 [False, False] 並標
        # 低信心，不以 cur_pp>max_pp 等訊號猜測（PP 回復
        # 效果同樣可造成）。後攻方段別已用狀態待感知補源。
        note("extra_pp_used", False, list(env.extra_pp_used))
        # Step 24: 血量上限 30（單人 25 不再夾成 20），
        # max_hp_leader 同步供回復上限/條件判定。
        env.hp[1], opp_hp_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["opp_hp"]), "opp_hp", 20,
            0, MAX_LEADER_HP)
        note("opp_hp", opp_hp_ok, env.hp[1])
        env.hp[0], my_hp_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["my_hp"]), "my_hp", 20,
            0, MAX_LEADER_HP)
        note("my_hp", my_hp_ok, env.hp[0])
        env.max_hp_leader = [max(20, env.hp[0]), max(20, env.hp[1])]

        cur_pp, max_pp, pp_ok = parse_pp_text(
            self._ocr_text(self._crop(frame, ROI_MAP["my_pp"])))
        if pp_ok:
            env.cur_pp[0], env.max_pp[0] = cur_pp, max_pp
            self.last_known["my_cur_pp"] = cur_pp
            self.last_known["my_max_pp"] = max_pp
            # Step 7: snapshot 時同步以 max_pp 校正回合數
            self.fsm.turn = estimate_turn(self.fsm.turn, max_pp)
            env.turn = max(1, self.fsm.turn)
        else:
            # Step 24: PP OCR 失敗回退背景 tick last-known，
            # 不再用 env 預設 1/1（PP 2/2 實機若 OCR 閃爍，
            # 搜尋會以錯誤 PP 組裝、合法出牌被誤擋）。
            env.cur_pp[0] = clamp_int(
                self.last_known.get("my_cur_pp", env.cur_pp[0]),
                0, 10, env.cur_pp[0])
            env.max_pp[0] = clamp_int(
                self.last_known.get("my_max_pp", env.max_pp[0]),
                0, 10, env.max_pp[0])
            if env.cur_pp[0] > env.max_pp[0]:
                env.cur_pp[0] = env.max_pp[0]
        note("my_pp", pp_ok, (env.cur_pp[0], env.max_pp[0]))
        meta["pp"] = {"cur": env.cur_pp[0], "max": env.max_pp[0],
                      "ok": pp_ok}
        # 線BD255：對手 PP（opp_pp ROI 原未讀，快照恆 0/0，
        # ISMCTS 結束回合後對手 max_pp 由 0+1 起算全錯）。
        # OCR 失敗以先後手推導 max（我先攻對手少1、後攻
        # 相同；增幅會使推導低估，故標低信心），cur 以
        # max 佔位（對手回合開始 sim 會回滿重算）。
        opp_cur_pp, opp_max_pp, opp_pp_ok = parse_pp_text(
            self._ocr_text(self._crop(frame, ROI_MAP["opp_pp"])))
        if opp_pp_ok:
            env.cur_pp[1], env.max_pp[1] = opp_cur_pp, opp_max_pp
            self.last_known["opp_cur_pp"] = opp_cur_pp
            self.last_known["opp_max_pp"] = opp_max_pp
        elif "opp_max_pp" in self.last_known:
            env.max_pp[1] = clamp_int(
                self.last_known["opp_max_pp"], 0, 10, 0)
            env.cur_pp[1] = clamp_int(
                self.last_known.get("opp_cur_pp", env.max_pp[1]),
                0, env.max_pp[1], env.max_pp[1])
        else:
            _first = getattr(self.fsm, "is_first_player", None)
            env.max_pp[1] = clamp_int(
                env.max_pp[0] - 1 if _first else env.max_pp[0],
                0, 10, 0)
            env.cur_pp[1] = env.max_pp[1]
        note("opp_pp", opp_pp_ok, (env.cur_pp[1], env.max_pp[1]))
        meta["opp_pp"] = {"cur": env.cur_pp[1],
                          "max": env.max_pp[1], "ok": opp_pp_ok}

        hand_cards, hand_boxes = self.extract_all_hand_cards(frame, env.cur_pp[0])
        # Step30: 快照辨識失敗格以背景 tick 已辨識同位手牌補齊，
        # 避免記牌器有卡名但 Alt+S 建議「未辨識手牌」。
        _prev=list(getattr(self,'last_hand_cards',[]) or [])
        if len(_prev)==len(hand_cards):
            hand_cards=[(prev if (c.get('id')=='unknown_hand' and prev.get('id') not in (None,'unknown_hand')) else c) for c,prev in zip(hand_cards,_prev)]
        env.hands[0] = hand_cards
        # Step 2: 以手牌 id 差分推估 combo 並填入 seen_self_cards
        self.last_hand_ids = [c["id"] for c in hand_cards]
        self.hand_observed = True
        # Step 25A: 登記手牌卡型供離手連携/融合推估查表
        self.fsm.register_cards(hand_cards)
        self.fsm.observe_hand_cards(self.last_hand_ids, is_my_turn=True)

        my_board_cards: list[dict] = []
        opp_board_cards: list[dict] = []
        # 場上依數量置中排版：先偵測雙方數量取得實際格子，
        # 偵測到的每格皆為佔據狀態，不再以 hp OCR >0 作為存在門檻
        # （護符無攻擊徽章、部分血量徽章 OCR 會漏讀，如實機圖2
        # 我方第三格 hp=1 未讀到）；hp 漏讀時以 1 佔位。
        self.last_board_boxes = {
            "my": self.detect_board_boxes(frame, "my"),
            "opp": self.detect_board_boxes(frame, "opp"),
        }
        meta["board_counts"] = {
            side: len(boxes) for side, boxes in self.last_board_boxes.items()
        }
        for side_idx, side in enumerate(["my", "opp"]):
            for box in self.last_board_boxes[side]:
                slot_img = self._crop(frame, box)
                # Step 18: 攻防徽章 OCR（下半部左右，第二輪校準）
                # 同時供場上辨識消歧；辨識改場上專用多假設裁切
                identified, atk, hp = self.identify_board_slot(slot_img)
                c_info = identified or {"id": "unit", "name": "場上從者", "keywords": []}
                # 線BD255：辨識為護符者登記 amulet_entities，
                # 不再建成可攻擊/可被攻擊的 1/1 從者（策動/
                # 倒數/證據土印合併皆讀實體）。倒數僅取卡面
                # 已知值，未知 None 不捏造。
                if str(c_info.get("type", "")).lower() in (
                        "amulet", "countdown_amulet", "3"):
                    _cd = c_info.get("countdown")
                    if not isinstance(_cd, int):
                        _cd = (c_info.get("effects_v2") or {}).get(
                            "countdown")
                    env.amulet_entities[side_idx].append({
                        "card": dict(c_info),
                        "countdown": _cd if isinstance(_cd, int)
                        else None})
                    env.amulet_count[side_idx] += 1
                    (my_board_cards if side_idx == 0
                     else opp_board_cards).append(c_info)
                    continue
                f = Follower({**c_info, "atk": atk, "hp": hp if hp > 0 else 1},
                             summon_sick=False)
                if self._color_ratio(slot_img, HSV_PURPLE_SEVO) > 0.05:
                    # Step75：超進化無敵只在控制者回合；快照
                    # 為我方回合，對手超進化者不免傷（原雙方
                    # 一律 immune，Alt+S 誤判打不動對手）
                    f.immune_turn = side_idx == 0
                    f.evolved = True
                    f.super_evolved = True
                    # 場上出現超進化無敵外框 -> 記錄該方已超進化
                    self.fsm.record_super_evolve(side_idx)
                if side_idx == 0:
                    f.can_attack = self._color_ratio(slot_img, HSV_GREEN_GLOW) > 0.04
                    f.can_face = f.can_attack
                    my_board_cards.append(c_info)
                else:
                    opp_board_cards.append(c_info)
                env.boards[side_idx].append(f)

        # Step 25A: 快照場上差分對帳連携（與離手 pending 取 max
        # 不重複計）、證據基線以當下 max_pp 刷新，計數器經
        # resource_state -> apply_snapshot_state 寫入 env 供搜尋。
        # 對手曝光融合不在快照重複計（belief 未於此更新，背景
        # tick 去重後計入），避免 Alt+S 連按灌水。
        self.fsm.register_cards(my_board_cards + opp_board_cards)
        self.fsm.observe_board_state(
            my_count=len(self.last_board_boxes["my"]),
            opp_count=len(self.last_board_boxes["opp"]),
            my_ids=[c.get("id") for c in my_board_cards],
            opp_ids=[c.get("id") for c in opp_board_cards])
        self.fsm.refresh_evidence(
            is_my_turn=True, turn_hint=env.max_pp[0] or None)

        # 土印：場地掃描為主；辨識失敗時 FSM 保存值可能較可信，取較大者
        scanned_sigils = count_earth_sigils(my_board_cards)
        earth_sigils = max(scanned_sigils, self.fsm.earth_sigils)
        self.fsm.set_earth_sigils(earth_sigils)

        ep, ep_ok = self._read_orb_count(frame, "ep_orbs", HSV_EP_ORB, "ep")
        sep, sep_ok = self._read_orb_count(frame, "sep_orbs", HSV_SEP_ORB, "sep")
        opp_ep, opp_ep_ok = self._read_orb_count(
            frame, "opp_ep_orbs", HSV_EP_ORB, "opp_ep")
        opp_sep, opp_sep_ok = self._read_orb_count(
            frame, "opp_sep_orbs", HSV_SEP_ORB, "opp_sep")
        # 圓球全暗（讀 0 且低信心）可能為未解鎖/座標未對準，回退 FSM 值
        if not ep_ok:
            ep = self.fsm.ep
        if not sep_ok:
            sep = self.fsm.sep
        if not opp_ep_ok:
            opp_ep = self.fsm.opp_ep
        if not opp_sep_ok:
            opp_sep = self.fsm.opp_sep
        note("ep", ep_ok, ep)
        note("sep", sep_ok, sep)
        note("opp_ep", opp_ep_ok, opp_ep)
        note("opp_sep", opp_sep_ok, opp_sep)

        my_gy, my_gy_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["my_graveyard"]),
            "my_graveyard", self.fsm.graveyard, 0, MAX_GRAVEYARD)
        opp_gy, opp_gy_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["opp_graveyard"]),
            "opp_graveyard", self.fsm.opp_graveyard, 0, MAX_GRAVEYARD)
        note("graveyard", my_gy_ok, my_gy)
        note("opp_graveyard", opp_gy_ok, opp_gy)

        self.fsm.update_resources({
            "ep": ep, "ep_ok": ep_ok, "sep": sep, "sep_ok": sep_ok,
            "opp_ep": opp_ep, "opp_ep_ok": opp_ep_ok,
            "opp_sep": opp_sep, "opp_sep_ok": opp_sep_ok,
            "graveyard": my_gy, "graveyard_ok": my_gy_ok,
            "opp_graveyard": opp_gy, "opp_graveyard_ok": opp_gy_ok,
        })
        apply_snapshot_state(env, self.fsm.resource_state())
        # 線BD255：護符實體攜帶數與計數器同步（證據/土印
        # 合併與策動讀實體欄位，計數器為 FSM 推估真相；
        # 場上有實體時至少 1）。
        for _side in (0, 1):
            for _ent in env.amulet_entities[_side]:
                _card = _ent.get("card") or {}
                if env._is_evidence_card(_card):
                    _ent["evidence"] = max(
                        1, env.evidence_count[_side])
                if env._is_earth_sigil_card(_card):
                    _ent["earth_sigils"] = max(
                        1, env.earth_sigils[_side])

        # Step 15/24: 對手職業徽章模板比對；達門檻餵入 FSM
        # 並同步 belief（舊版僅 FSM，belief 停留 prior）。
        # 無模板/信心不足維持 unknown，belief 依曝光卡推斷。
        meta["opp_class"] = self._extract_opp_class_icon(frame)
        meta["my_class_icon"] = self._extract_class_icon(
            frame, "my_class_icon")
        if meta["opp_class"].get("opp_class_id") not in (None, "unknown"):
            self.fsm.update_resources(
                {"opp_class_id": meta["opp_class"]["opp_class_id"]})
            setter = getattr(self.belief, "set_opp_class", None)
            if callable(setter):
                setter(meta["opp_class"]["opp_class_id"],
                       source="icon")
        # Step 24: 牌庫張數/特殊模式/手牌與合法出牌診斷 meta，
        # 供 Alt+S 異常（只建議結束回合）事後追查組裝路徑。
        my_deck, my_deck_ok = self._read_deck_count(
            frame, "my_deck_count")
        opp_deck, opp_deck_ok = self._read_deck_count(
            frame, "opp_deck_count")
        meta["deck_counts"] = {
            "my": my_deck, "my_ok": my_deck_ok,
            "opp": opp_deck, "opp_ok": opp_deck_ok}
        # Step 25C（Gemini 審查採納 10）：快照不得以 raw OCR
        # 繞過兩 tick 確認覆寫特殊模式——meta 用背景 tick 的
        # 確認/latch 現值；raw 判定（傳 hp_ok，OCR 失敗的
        # last-known 血量不採信）僅作診斷，不觸發 latch。
        meta["special_mode_raw"] = detect_special_mode({
            "my_hp": env.hp[0], "opp_hp": env.hp[1],
            "my_hp_ok": my_hp_ok, "opp_hp_ok": opp_hp_ok,
            "my_deck_count": my_deck,
            "my_deck_count_ok": my_deck_ok,
            "opp_deck_count": opp_deck,
            "opp_deck_count_ok": opp_deck_ok})
        meta["special_mode"] = dict(
            getattr(self, "last_special_mode", None)
            or detect_special_mode({}))
        meta["special_mode_source"] = "confirmed_latch"
        meta["hand"] = [
            {"id": c.get("id"), "name": c.get("name"),
             "cost": c.get("cost"),
             "id_confidence": c.get("id_confidence")}
            for c in hand_cards]
        # Step36：mask 只算一次（舊版 range(117) 每個 a 重算
        # 整份 mask 共 117 次）。117 為打出手牌動作子集
        # （0-116），meta 診斷用途，非契約 ACTION_SIZE=160。
        _legal_mask = env.get_legal_mask()
        meta["legal_play_actions"] = [
            int(a) for a in range(117) if _legal_mask[a] > 0]
        meta["state"] = self.fsm.resource_state()
        meta["counters"] = self.fsm.counter_state()
        self.last_snapshot_meta = meta
        if meta["low_confidence"]:
            print(f"[Perception] 快照低信心欄位（已回退 last-known）: "
                  f"{meta['low_confidence']}")

        hand_ids = [c["id"] for c in hand_cards]
        env.decks[0] = self.deck_mgr.get_remaining_self_deck(hand_ids, self.fsm.seen_self_cards)
        # 線BD255：對手手牌數（opp_hand_count ROI 原未讀，
        # 抽樣手牌恆 5 張，opp_hand_count 條件/metric 全錯）。
        # OCR 失敗回退 5 並標低信心，不以 0 猜測。
        opp_hand_n, opp_hand_ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["opp_hand_count"]),
            "opp_hand_count", 5, 0, 9)
        if not opp_hand_ok:
            opp_hand_n = 5
        note("opp_hand_count", opp_hand_ok, opp_hand_n)
        meta["opp_hand_count"] = {"count": opp_hand_n,
                                  "ok": opp_hand_ok}
        self.last_snapshot_meta = meta
        opp_pool = self.belief.sample_hidden_pool()
        env.hands[1] = opp_pool[:opp_hand_n]
        env.decks[1] = opp_pool[opp_hand_n:]
        # Step340 職業身分 live 接線：自己職業由剩餘牌庫＋
        # 手牌多數非中立 class_id 推斷；對手職業只認圖示/
        # belief 已確認值，未知維持 0（encode 走 unknown 維，
        # 不臆測）。identity 未啟用時 encode 全零、無副作用。
        def _majority_class(cards):
            counts = {}
            for _c in cards or []:
                try:
                    _cid = int((_c or {}).get("class_id") or 0)
                except (TypeError, ValueError, AttributeError):
                    continue
                if 1 <= _cid <= 7:
                    counts[_cid] = counts.get(_cid, 0) + 1
            return max(counts, key=counts.get) if counts else 0
        _opp_c = 0
        for _src in (getattr(self, "opp_class_id", None),
                     getattr(getattr(self, "belief", None),
                             "active_class_id", None)):
            try:
                _v = int(_src)
            except (TypeError, ValueError):
                continue
            if 1 <= _v <= 7:
                _opp_c = _v
                break
        env.player_class = [
            _majority_class(list(env.decks[0])
                            + list(env.hands[0])), _opp_c]
        env.class_masked = [False, False]
        meta["player_class"] = list(env.player_class)
        return env, hand_boxes

    # Step 14: camera/OCR/FSM/last_* 共享狀態加鎖；背景 tick 與
    # Alt+S 快照互斥，讀取端拿複本避免競態讀到半更新狀態。
    def _perception_lock(self):
        lock = getattr(self, "_lock", None)
        if lock is None:
            try:
                lock = threading.RLock()
                self._lock = lock
            except Exception:
                return nullcontext()
        return lock

    def background_tick(self) -> str:
        with self._perception_lock():
            return self._background_tick_locked()

    def capture_full_snapshot(self):
        with self._perception_lock():
            env, hand_boxes = self._capture_full_snapshot_locked()
            return env, list(hand_boxes or [])

    def board_boxes_snapshot(self) -> dict:
        with self._perception_lock():
            return {k: list(v) for k, v in
                    (getattr(self, "last_board_boxes", {}) or {}).items()}

    def in_match_snapshot(self) -> bool:
        with self._perception_lock():
            return bool(getattr(self, "in_match", False))

    def hand_observed_snapshot(self) -> bool:
        with self._perception_lock():
            return bool(getattr(self, "hand_observed", False))

    def hand_ids_snapshot(self) -> list:
        with self._perception_lock():
            return list(getattr(self, "last_hand_ids", []) or [])

    def seen_self_cards_snapshot(self) -> list:
        with self._perception_lock():
            return list(getattr(self.fsm, "seen_self_cards", []) or [])

    def match_log_snapshot(self) -> dict:
        """對局紀錄快照（Step 17）：match_id/階段/回合/血量/信心統計。"""
        with self._perception_lock():
            hp = getattr(self, "last_hp", {}) or {}
            return {
                "match_id": self.fsm.match_id,
                "phase": self.fsm.phase.name,
                "turn": self.fsm.turn,
                "my_hp": hp.get("my_hp"),
                "opp_hp": hp.get("opp_hp"),
                "recognition": dict(
                    getattr(self, "recognition_stats", {}) or {}),
            }

    # --- Step 27 換牌畫面偵測/格位辨識/建議 ---
    def _clear_mulligan_state(self):
        """清除換牌快取（離開換牌/非對局時，建議不殘留）。"""
        self.last_mulligan_slots = []
        self.last_mulligan_advice = None
        self.last_mulligan_withheld = None
        self._mulligan_slot_pattern = None
        self._mulligan_order_votes = {True: 0, False: 0}
        self._mulligan_static_ticks = 0
        self._mulligan_probe_age = 0
        # last_mulligan_detail 保留供 diag/靜止重用判斷，
        # 但標記已離開，避免靜止重用誤認仍在換牌。
        detail = getattr(self, "last_mulligan_detail", None)
        if detail:
            self.last_mulligan_detail = dict(
                detail, is_mulligan=False, cleared=True)

    def _ocr_text_raw(self, img: np.ndarray) -> str | None:
        """不放大直接 OCR（寬帶標題/提示區用；_ocr_text 的
        3 倍放大對 1100px 寬裁切過慢且無必要）。"""
        if img is None or getattr(img, "size", 0) == 0:
            return None
        try:
            res, _ = self.ocr(img)
        except Exception:
            return None
        return join_ocr_segments(res)

    def probe_mulligan_screen(self, frame: np.ndarray,
                              blue_ratio: float = None) -> dict:
        """探測換牌畫面多訊號（Step 27）：各 ROI OCR + 決定
        鈕藍色比例，交 score_mulligan_signals 計分。

        KEEP 標題與中央提示同在兩區之間的橫帶，合併一次
        OCR（union 區）再以關鍵字區分，省一次 OCR。回傳
        計分 dict 另含 texts/blue_ratio 供 diag 印出。
        """
        middle_box = (300 / 1920, 480 / 1080,
                      1450 / 1920, 590 / 1080)
        middle_text = self._ocr_text_raw(
            self._crop(frame, middle_box))
        texts = {
            "change_title_text": self._ocr_text_raw(
                self._crop(frame, ROI_MAP["mulligan_change_title"])),
            "keep_title_text": middle_text,
            "prompt_text": middle_text,
            "decide_text": self._ocr_text_raw(
                self._crop(frame, ROI_MAP["mulligan_btn"])),
            "order_text": self._ocr_text_raw(
                self._crop(frame, ROI_MAP["mulligan_order_panel"])),
        }
        if blue_ratio is None:
            try:
                blue_ratio = self._color_ratio(
                    self._crop(frame, ROI_MAP["mulligan_btn"]),
                    HSV_MULLIGAN_BLUE)
            except Exception:
                blue_ratio = 0.0
        detail = detect_mulligan_screen(
            dict(texts, decide_blue_ratio=blue_ratio))
        detail["texts"] = texts
        detail["blue_ratio"] = blue_ratio
        detail["gated"] = False
        detail["reused"] = False
        return detail

    @staticmethod
    def _slot_image_stats(img: np.ndarray) -> dict:
        """格位影像統計（numpy，不依賴 cv2）：內部區域
        （避開格框邊緣）灰階 std/邊緣密度/色彩飽和代理值，
        供空位分類與 diag 校準。"""
        if img is None or getattr(img, "size", 0) == 0:
            return {}
        h, w = img.shape[:2]
        inner = img[int(h * 0.06):int(h * 0.94) or h,
                    int(w * 0.08):int(w * 0.92) or w]
        if inner.size == 0:
            return {}
        arr = inner.astype(float)
        gray = arr.mean(axis=2) if arr.ndim == 3 else arr
        grad = np.zeros_like(gray)
        grad[:, :-1] += np.abs(np.diff(gray, axis=1))
        grad[:-1, :] += np.abs(np.diff(gray, axis=0))
        sat = float((arr.max(axis=2) - arr.min(axis=2)).mean()) \
            if arr.ndim == 3 else 0.0
        return {"std": round(float(gray.std()), 2),
                "edge_density": round(float((grad > 40).mean()), 4),
                "sat_mean": round(sat, 2),
                "mean": round(float(gray.mean()), 2)}

    def _mulligan_occupancy_pattern(self, frame: np.ndarray):
        """8 格佔據分類 tuple（便宜統計，不做 OCR），供
        判斷格位是否變化、需否重新辨識。順序 keep->change
        與 identify_mulligan_slots 一致。"""
        from mulligan import classify_slot_occupancy
        boxes = mulligan_slot_boxes()
        return tuple(
            classify_slot_occupancy(self._slot_image_stats(
                self._crop(frame, box)))
            for zone in ("keep", "change") for box in boxes[zone])

    def identify_mulligan_slots(self, frame: np.ndarray) -> list:
        """辨識換牌 8 格（Step 27 校準；先攻/後攻起手皆 4 張，
        8 格可見 4 張即完整，不存在第 5 格）。

        KEEP 區先、CHANGE 區後（同名重複時 KEEP 區那張先佔
        保留名額，標記與使用者目前擺放一致）。每格以卡名
        橫幅 OCR 為主（比照手牌 identify_hand_slot：橫幅約
        格頂 y+10~60、費用圓圈消歧、pHash 輔助）；格高超過
        卡片比例（KEEP 區 390px）時取頂部 300/210 比例裁切
        對齊橫幅相對位置。

        空位判定：卡名命中即有卡；統計明確空位且無卡名
        命中為空（純 pHash 命中不推翻空位統計）；其餘
        （高變化無卡名）視為有卡未辨識（部分建議標不確定）。
        回傳每格 dict（zone/index/box/box_px/banner_px/stats/
        occupancy/occupied/card/ocr_name/ocr_cost/method/
        confidence/name_match/phash_best）。
        """
        from mulligan import classify_slot_occupancy
        h_frame, w_frame = frame.shape[:2]
        boxes = mulligan_slot_boxes()
        slots = []
        for zone in ("keep", "change"):
            for idx, box in enumerate(boxes[zone]):
                img = self._crop(frame, box)
                stats = self._slot_image_stats(img)
                occupancy = classify_slot_occupancy(stats)
                card_img = img
                if img is not None and img.size:
                    card_h = int(img.shape[1] * 300 / 210)
                    if img.shape[0] > card_h:
                        card_img = img[:card_h]
                # Step36：統計明確空位不跑辨識（省每格卡名/費用
                # OCR+pHash 掃描；空位本來就不採信 pHash 命中，
                # 行為等價）。occupancy 非 empty 才辨識。
                if occupancy == "empty":
                    result = {"card": None, "name_match": False,
                              "ocr_name": None, "ocr_cost": None,
                              "method": "empty_stats",
                              "confidence": None, "phash_best": None}
                else:
                    result = self.identify_hand_slot(card_img)
                card = result.get("card")
                name_hit = bool(result.get("name_match"))
                if card and (name_hit or occupancy != "empty"):
                    occupied = True
                elif occupancy == "empty":
                    occupied, card = False, None
                else:
                    occupied, card = True, None
                x1, y1 = int(box[0] * w_frame), int(box[1] * h_frame)
                x2, y2 = int(box[2] * w_frame), int(box[3] * h_frame)
                slots.append({
                    "zone": zone, "index": idx, "box": box,
                    "box_px": (x1, y1, x2, y2),
                    # 卡名橫幅約格頂 y+10~60、費用圓圈右側起
                    "banner_px": (x1 + 34, y1 + 10, x2 - 2, y1 + 60),
                    "stats": stats, "occupancy": occupancy,
                    "occupied": occupied,
                    "card": card if occupied else None,
                    "ocr_name": result.get("ocr_name"),
                    "ocr_cost": result.get("ocr_cost"),
                    "method": result.get("method"),
                    "confidence": result.get("confidence"),
                    "name_match": result.get("name_match"),
                    "phash_best": result.get("phash_best"),
                })
        return slots

    def _mulligan_deck_cards(self) -> list:
        deck_ids = getattr(self.deck_mgr, "active_deck_ids", [])
        cards = getattr(self.db, "cards", {}) or {}
        return [cards[cid] for cid in deck_ids if cid in cards]

    def _build_mulligan_advice(self, slots: list, is_second,
                               is_second_source: str = None):
        """由格位辨識組換牌建議；回 (advice, 扣留理由)。

        Step 28B 更正+容錯：先攻/後攻起手皆 4 張（後攻補償
        Bonus PP），先後手只能由行動順序面板判定（is_second
        傳入），不可由張數推斷。辨識滿 4 張且皆已辨識時給
        完整建議（後攻亦然，不扣留）；辨識張數 != 4、有卡
        未辨識或低信心、先後手未知時，仍對已辨識卡給部分
        建議，摘要明示缺/多張與不確定；低信心/未辨識卡標
        不確定、不給確定標記。僅完全無已辨識卡或未匯入
        使用中牌組時扣留，並明示理由。建議含 marks。
        """
        from mulligan import (advise_mulligan,
                              advise_mulligan_partial,
                              build_mulligan_marks,
                              expected_mulligan_count)
        slots = list(slots or [])
        occupied = [s for s in slots if s.get("occupied")]
        deck_cards = self._mulligan_deck_cards()
        if len(deck_cards) < 20:
            return None, "未匯入使用中牌組，不顯示換牌建議"
        if not occupied:
            return None, ("未辨識到任何換牌卡片，"
                          "不顯示建議")
        entries = []
        for slot in occupied:
            card = slot.get("card")
            low = slot.get("confidence") in ("low", "unknown")
            if card and card.get("id") not in (None,
                                               "unknown_hand") \
                    and not low:
                entries.append({"card": card, "uncertain": False})
            elif card and card.get("id") not in (None,
                                                 "unknown_hand"):
                entries.append({
                    "card": card, "uncertain": True,
                    "display_name": f"疑似{card.get('name', '?')}",
                    "display_cost": card.get("cost"),
                    "uncertain_reason": (
                        "低信心辨識，不給確定標記"),
                })
            else:
                entries.append({
                    "card": None, "uncertain": True,
                    "display_name": "未辨識",
                    "display_cost": slot.get("ocr_cost"),
                    "uncertain_reason": (
                        "有卡未辨識，不給確定標記"),
                })
        if not any(not e["uncertain"] for e in entries):
            return None, (f"已佔據 {len(occupied)} 張皆未辨識或"
                          "低信心，無已辨識卡可建議，不顯示建議")
        expected = expected_mulligan_count(is_second)
        perfect = (is_second is not None
                   and len(occupied) == expected
                   and not any(e["uncertain"] for e in entries))
        if perfect:
            advice = advise_mulligan(
                [e["card"] for e in entries], deck_cards,
                is_second=is_second)
        else:
            advice = advise_mulligan_partial(
                entries, deck_cards, is_second=is_second,
                expected_count=expected)
        if advice is None:
            return None, "手牌/牌組條件不足，不顯示換牌建議"
        advice["marks"] = build_mulligan_marks(advice, occupied)
        advice["occupied_count"] = len(occupied)
        advice["is_second_source"] = (
            is_second_source
            or ("order_panel" if is_second is not None
                else "unknown"))
        return advice, None

    def diagnose_mulligan(self, frame: np.ndarray) -> dict:
        """換牌 diag（Step 27/28B）：強制探測（不受藍色預
        門檻限制）+ 8 格辨識 + 完整/部分建議或扣留理由，
        供 calibrator 印出分數與存裁切圖校準。advice 僅在
        偵測達門檻時給出；advice_preview 為未達門檻時的
        預覽（不顯示於 overlay），方便校準時對照。"""
        from mulligan import expected_mulligan_count
        screen = self.probe_mulligan_screen(frame)
        slots = self.identify_mulligan_slots(frame)
        advice, withheld = self._build_mulligan_advice(
            slots, screen.get("is_second"))
        preview = advice
        if not screen.get("is_mulligan"):
            withheld = (f"換牌偵測分數 {screen.get('score')}/"
                        f"{screen.get('max_score')} 未達門檻 "
                        f"{screen.get('threshold')}"
                        + (f"；{withheld}" if withheld else ""))
            advice = None
        shown = advice or preview
        return {
            "screen": screen, "slots": slots,
            "occupied_count": sum(1 for s in slots
                                  if s["occupied"]),
            "identified_count": (shown or {}).get(
                "identified_count"),
            "expected_count": expected_mulligan_count(
                screen.get("is_second")),
            "partial": bool((shown or {}).get("partial")),
            "uncertain": bool((shown or {}).get("uncertain")),
            "advice": advice, "advice_preview": preview,
            "withheld_reason": withheld,
        }

    def _mulligan_order_vote(self, is_second):
        """行動順序多 tick 投票：回傳多數決 is_second，
        無票/平票回 None（不臆測）。"""
        votes = getattr(self, "_mulligan_order_votes", None)
        if votes is None:
            votes = self._mulligan_order_votes = {True: 0,
                                                  False: 0}
        if isinstance(is_second, bool):
            votes[is_second] += 1
        if votes[True] == votes[False]:
            return None
        return votes[True] > votes[False]

    def _mulligan_tick(self, frame, change_ratio, detail,
                       phase_obs, held: bool = False) -> str:
        """換牌階段 tick：格位辨識（變化時才重辨識）+ 建議
        快取 + FSM 更新，回傳狀態列文字。"""
        detail = detail or {}
        # 靜止重用的探測結果不重複投票（同一 OCR 結果灌票
        # 會鎖死誤讀）；僅新鮮 probe 計票。
        is_second = self._mulligan_order_vote(
            None if (held or detail.get("reused"))
            else detail.get("is_second"))
        pattern = self._mulligan_occupancy_pattern(frame)
        cached_slots = getattr(self, "last_mulligan_slots", [])
        pattern_changed = pattern != getattr(
            self, "_mulligan_slot_pattern", None)
        static_ticks = getattr(self, "_mulligan_static_ticks", 0)
        # 重辨識條件：首次/格位佔據型態變化/畫面明顯變化；
        # 建議被扣留或僅部分建議（Step 28B 缺張/低信心）時
        # 靜止畫面每 4 tick 重試（拖曳動畫中辨識失敗後，落定
        # 靜止仍能自行恢復完整建議，不必等畫面再變）
        last_advice = getattr(self, "last_mulligan_advice", None)
        needs_retry = last_advice is None or bool(
            last_advice.get("partial")
            or last_advice.get("uncertain_count"))
        reidentify = (
            not cached_slots or pattern_changed
            or change_ratio >= 0.012
            or (needs_retry and static_ticks >= 4))
        if held and cached_slots:
            reidentify = False
        if reidentify:
            slots = self.identify_mulligan_slots(frame)
            self.last_mulligan_slots = slots
            self._mulligan_slot_pattern = pattern
            self._mulligan_static_ticks = 0
            occupied_cards = [s["card"] for s in slots
                              if s["occupied"] and s["card"]]
            if occupied_cards:
                self._record_recognition(occupied_cards)
        else:
            slots = cached_slots
            self._mulligan_static_ticks = static_ticks + 1
        advice, withheld = self._build_mulligan_advice(
            slots, is_second,
            is_second_source="order_panel" if is_second is not None
            else None)
        self.last_mulligan_advice = advice
        self.last_mulligan_withheld = withheld
        occupied = [s for s in slots if s["occupied"]]
        hand_cards = [
            s["card"] or {"id": "unknown_hand", "name": "未辨識手牌",
                          "cost": 0, "id_confidence": "low",
                          "id_method": "unknown"}
            for s in occupied]
        self.last_hand_cards = hand_cards
        self.last_hand_ids = [c["id"] for c in hand_cards]
        self.hand_observed = bool(occupied)
        # Step 28B 更正：起手皆 4 張，張數不可推斷先後手；
        # 不餵 hand_count 給 FSM，先後手僅以行動順序面板
        # 投票的明確值傳入（下方 is_first_player）。
        fsm_obs = {
            "in_match": True, "is_mulligan": True,
            "mulligan_screen": True,
            "my_hp": phase_obs.get("my_hp"),
            "opp_hp": phase_obs.get("opp_hp"),
            "my_max_pp": phase_obs.get("my_max_pp"),
            "is_my_turn": False,
            "hand_count": None,
            "hand_cards": hand_cards,
        }
        if is_second is not None \
                and getattr(self.fsm, "is_first_player", None) is None:
            fsm_obs["is_first_player"] = not is_second
        self.fsm.update(fsm_obs)
        if is_second is True:
            side = "後攻"
        elif is_second is False:
            side = "先攻"
        else:
            side = "先後手未知"
        summary = advice["summary"] if advice else withheld
        return (f"對局 #{self.fsm.match_id} | 換牌階段（{side}）"
                f" | {summary}")

    def mulligan_advice(self) -> dict | None:
        """換牌建議（Step 17/27/28B）：僅 FSM 確認換牌階段時回傳。

        快取路徑：換牌畫面 8 格辨識組成的完整或部分建議
        （含 marks 卡位標記；部分建議摘要明示不確定）。
        無快取時退回 legacy 手牌嚴格路徑（先後手取 FSM 已知
        值，源自行動順序面板；未知以先攻規則估計並註明）。
        回 None（overlay 不顯示）：非 MULLIGAN 階段、格位路徑
        已扣留（完全無已辨識卡/未匯入牌組），或 legacy 手牌
        非 4 張/含低信心卡/未匯入牌組。
        """
        with self._perception_lock():
            if self.fsm.phase != MatchPhase.MULLIGAN:
                return None
            cached = getattr(self, "last_mulligan_advice", None)
            if cached:
                return dict(cached)
            if getattr(self, "last_mulligan_slots", None):
                # 已走格位辨識但建議被扣留（完全無已辨識卡/
                # 未匯入牌組）：不退回 legacy 另給建議。
                return None
            hand = list(getattr(self, "last_hand_cards", []) or [])
            if len(hand) != 4:
                return None
            if any(c.get("id") in (None, "unknown_hand")
                   or c.get("id_confidence") in ("low", "unknown")
                   for c in hand):
                return None
            deck_cards = self._mulligan_deck_cards()
            if len(deck_cards) < 20:
                return None
            from mulligan import advise_mulligan
            is_first = getattr(self.fsm, "is_first_player", None)
            return advise_mulligan(
                hand, deck_cards,
                is_second=(not is_first
                           if isinstance(is_first, bool)
                           else None))
