from enum import Enum, auto
import re
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from config import (
    ROI_MAP, HSV_GREEN_GLOW, HSV_RED_COST, HSV_PURPLE_SEVO,
    HSV_EP_ORB, HSV_SEP_ORB, HSV_END_TURN_BLUE,
)
from module_1_database import CardDatabase
from module_2_simulator import SVHeadlessEnv, Follower
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker

# Step 1 計數器合理上限（防 OCR 雜訊塞入巨量值污染張量）
MAX_EP = 2
MAX_SEP = 2
MAX_COMBO = 9
MAX_EARTH_SIGILS = 5
MAX_GRAVEYARD = 40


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
    except (AttributeError, TypeError):
        return cv2.resize(img, (w * scale, h * scale))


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


def parse_pp_text(text) -> tuple[int, int, bool]:
    """解析 PP OCR 文字為 (cur_pp, max_pp, ok)。

    容忍斜線被誤讀為其他字元（如「0D/1」）：取文字中前兩個整數。
    無法取得兩個整數時回 (0, 0, False)。
    """
    nums = [int(n) for n in re.findall(r"\d+", str(text or ""))]
    if len(nums) < 2:
        return 0, 0, False
    cur = clamp_int(nums[0], 0, 10)
    max_pp = clamp_int(nums[1], 0, 10)
    return cur, max_pp, True


def count_lit_orbs(color_ratios: list[float], threshold: float = 0.08) -> int:
    """依每個圓球格子的亮色比例計算亮起的圓球數（純函式，可測試）。"""
    return sum(1 for r in color_ratios if r is not None and r > threshold)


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


def apply_snapshot_state(env: SVHeadlessEnv, state: dict) -> SVHeadlessEnv:
    """把感知到的職業資源/進化點狀態填入 env（純函式，可測試）。

    state 可含 ep/sep/opp_ep/opp_sep/combo_count/earth_sigils/
    graveyard/opp_graveyard/has_super_evolved/opp_has_super_evolved，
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
    return env


class MatchPhase(Enum):
    IDLE = auto()
    MULLIGAN = auto()
    MY_TURN = auto()
    OPP_TURN = auto()
    GAME_OVER = auto()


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

    def reset_match(self, reason: str):
        self.match_id += 1
        self.turn = 1
        self.last_max_pp = 0
        self.seen_self_cards.clear()
        self._reset_resource_state()
        # 維持既有行為：belief 仍以預設職業 "2" 重置，待 opp_class_icon
        # 分類器完成後再改以辨識結果切換（見 STEP1_REPORT 已知缺口）。
        self.belief.reset_for_new_match("2")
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
        回傳本次新加入 seen 的 id 清單。
        """
        from collections import Counter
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
            left = self.last_hand_count - sum(current.values())
            if is_my_turn and left > 0:
                self.record_card_played(left)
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
            for cid, prev_qty in self._prev_hand_counter.items():
                left = prev_qty - current.get(cid, 0)
                for _ in range(max(0, left)):
                    left_total += 1
                    if self.seen_self_cards.count(cid) < 3:
                        self.seen_self_cards.append(cid)
                        newly_seen.append(cid)
            if is_my_turn and left_total:
                self.record_card_played(left_total)
        self._prev_hand_counter = current
        self.last_hand_count = sum(current.values())
        return newly_seen

    def record_super_evolve(self, side: int = 0) -> None:
        """記錄某方已發動超進化（side 0=我方、1=對手）。"""
        # 僅在 False->True 轉換時扣 SEP，避免重複快照重複扣除
        if side == 0:
            if not self.has_super_evolved:
                self.sep = clamp_int(self.sep - 1, 0, MAX_SEP)
            self.has_super_evolved = True
        else:
            if not self.opp_has_super_evolved:
                self.opp_sep = clamp_int(self.opp_sep - 1, 0, MAX_SEP)
            self.opp_has_super_evolved = True

    def set_earth_sigils(self, count: int) -> int:
        self.earth_sigils = clamp_int(count, 0, MAX_EARTH_SIGILS)
        return self.earth_sigils

    def update_resources(self, obs: dict) -> None:
        """以觀測值更新資源狀態；obs 中 <欄位>_ok 為 False 時標記低信心，
        且不覆寫 last-known 值（由呼叫端保證傳入的是 fallback 值）。"""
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
                setattr(self, name, clamp_int(obs[name], lo, hi, getattr(self, name)))
                if obs.get(f"{name}_ok", True):
                    self.low_confidence_fields.discard(name)
                else:
                    self.low_confidence_fields.add(name)
        if obs.get("has_super_evolved"):
            self.has_super_evolved = True
        if obs.get("opp_has_super_evolved"):
            self.opp_has_super_evolved = True
        # 對手職業：僅在呼叫端提供明確辨識結果時才接受，否則保留 unknown
        opp_class = obs.get("opp_class_id")
        if opp_class and opp_class != "unknown":
            self.opp_class_id = str(opp_class)

    def resource_state(self) -> dict:
        """回傳可直接餵給 apply_snapshot_state 的狀態 dict。"""
        return {
            "ep": self.ep, "sep": self.sep,
            "opp_ep": self.opp_ep, "opp_sep": self.opp_sep,
            "combo_count": self.combo_count,
            "earth_sigils": self.earth_sigils,
            "graveyard": self.graveyard,
            "opp_graveyard": self.opp_graveyard,
            "has_super_evolved": self.has_super_evolved,
            "opp_has_super_evolved": self.opp_has_super_evolved,
        }

    def update(self, obs: dict):
        if obs.get("is_gameover"):
            self.phase = MatchPhase.GAME_OVER
            return

        cur_max_pp = obs.get("my_max_pp", 0)
        if obs.get("is_mulligan") and obs.get("my_hp") == 20 and obs.get("opp_hp") == 20:
            if self.phase != MatchPhase.MULLIGAN:
                self.reset_match("開局換牌介面")
                self.phase = MatchPhase.MULLIGAN
            return

        if self.last_max_pp >= 2 and cur_max_pp in (0, 1):
            self.reset_match(f"最大 PP 不可逆回退 ({self.last_max_pp}->{cur_max_pp})")
        elif self.phase in (MatchPhase.IDLE, MatchPhase.GAME_OVER) and cur_max_pp in (0, 1):
            self.reset_match("進入 Turn 1")

        self.last_max_pp = max(self.last_max_pp, cur_max_pp)
        new_phase = MatchPhase.MY_TURN if obs.get("is_my_turn") else MatchPhase.OPP_TURN
        if self.phase == MatchPhase.OPP_TURN and new_phase == MatchPhase.MY_TURN:
            self.turn += 1
            # 新的我方回合：combo 強制歸零，手牌基準重置待重新觀測
            self.combo_count = 0
            self.last_hand_count = None
        self.phase = new_phase

        self.update_resources(obs)
        if obs.get("hand_ids") is not None:
            # Step 2: 以 id 差分同時更新 combo 與 seen_self_cards
            self.observe_hand_cards(
                obs["hand_ids"],
                is_my_turn=(new_phase == MatchPhase.MY_TURN))
        elif obs.get("hand_count") is not None:
            self.observe_hand_count(obs["hand_count"],
                                    is_my_turn=(new_phase == MatchPhase.MY_TURN))

        # Step 2: 對手場上卡以差分去重記錄，避免每 tick 灌水。
        # obs 未含 opp_board_ids 代表未觀測，不呼叫（勿與空場混淆）。
        if "opp_board_ids" in obs and obs["opp_board_ids"] is not None:
            observe = getattr(self.belief, "observe_opponent_board", None)
            if observe is not None:
                observe(obs["opp_board_ids"])
            else:
                for cid in obs["opp_board_ids"]:
                    self.belief.record_opponent_card(cid)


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
        """以色彩比例計算 ROI 內亮起的 EP/SEP 菱形點數。

        ROI 為主戰者下方金/紫徽章底部的兩顆菱形（2026-12-12 校準）；
        SEP 未解鎖時菱形呈灰色，亮起數 0 標低信心並回退 last-known。
        """
        fallback = clamp_int(self.last_known.get(key, max_orbs), 0, max_orbs)
        box = ROI_MAP.get(roi_key)
        if not box:
            return fallback, False
        img = self._crop(frame, box)
        if img is None or img.size == 0 or img.shape[1] < max_orbs:
            return fallback, False
        cell_w = img.shape[1] // max_orbs
        ratios = [
            self._color_ratio(img[:, i * cell_w:(i + 1) * cell_w], hsv_range)
            for i in range(max_orbs)
        ]
        count = clamp_int(count_lit_orbs(ratios), 0, max_orbs)
        # 全暗可能是尚未解鎖/座標未對準而非真的 0 點：保留讀值但標低信心，
        # 由呼叫端決定是否採用（capture 時與 FSM last-known 取較可信者）。
        ok = count > 0
        if ok:
            self.last_known[key] = count
        return count, ok

    def _extract_opp_class_icon(self, frame: np.ndarray) -> dict:
        """擷取對手職業徽章區域並保留介面；尚未分類，一律回 unknown。"""
        box = ROI_MAP.get("opp_class_icon")
        if not box:
            return {"opp_class_id": "unknown", "icon_shape": None}
        img = self._crop(frame, box)
        shape = tuple(img.shape) if img is not None and img.size else None
        # 座標已校準至對手頭像；職業模板/pHash 分類未實作前不臆測。
        return {"opp_class_id": "unknown", "icon_shape": shape}

    def _color_ratio(self, img: np.ndarray, hsv_range: tuple) -> float:
        if img.size == 0:
            return 0.0
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(hsv_range[0]), np.array(hsv_range[1]))
        return float(np.count_nonzero(mask)) / mask.size

    def extract_all_hand_cards(self, frame: np.ndarray, cur_pp: int) -> tuple[list[dict], list[tuple]]:
        h, w, _ = frame.shape
        y0, x0 = int(h * 0.80), int(w * 0.14)
        band = frame[y0:h, x0:int(w * 0.86)]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)

        mask_g = cv2.inRange(hsv, np.array(HSV_GREEN_GLOW[0]), np.array(HSV_GREEN_GLOW[1]))
        mask_r = cv2.inRange(hsv, np.array(HSV_RED_COST[0]), np.array(HSV_RED_COST[1]))
        cost_mask = cv2.bitwise_or(mask_g, mask_r)

        contours, _ = cv2.findContours(cost_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        anchors = sorted(
            [cv2.boundingRect(c) for c in contours if 16 <= cv2.boundingRect(c)[2] <= 46],
            key=lambda b: b[0]
        )

        if not anchors:
            cards, boxes = [], []
            for box in ROI_MAP["my_hand_slots"]:
                slot_img = self._crop(frame, box)
                info = self.db.identify_crop(slot_img)
                if info:
                    cards.append(info)
                    boxes.append(box)
            return cards, boxes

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

        return cards, boxes

    def background_tick(self) -> str:
        if self.camera is None:
            return "未偵測到顯示擷取介面"
        raw = self.camera.grab()
        if raw is None:
            return f"對局 #{self.fsm.match_id} | 等待畫面更新"

        frame, change_ratio = self.ring_buffer.push(raw)
        if change_ratio < 0.012:
            return f"對局 #{self.fsm.match_id} | Turn {self.fsm.turn} | 對手: {self.belief.get_top_prediction_label()}"

        my_cur_pp, my_max_pp, _pp_ok = parse_pp_text(
            self._ocr_text(self._crop(frame, ROI_MAP["my_pp"])))

        # 回合結束鈕在我方回合為藍色圓鈕（實機校準），非綠色
        is_my_turn = self._color_ratio(
            self._crop(frame, ROI_MAP["end_turn_btn"]),
            HSV_END_TURN_BLUE) > 0.04

        # Step 2: 觀測手牌 id 供 seen_self_cards 差分與記牌器面板；
        # 擷取失敗時 hand_ids=None（未觀測），不以空清單誤判全手離手。
        hand_ids = None
        try:
            hand_cards, _ = self.extract_all_hand_cards(frame, my_cur_pp)
            hand_ids = [c["id"] for c in hand_cards]
            self.last_hand_ids = list(hand_ids)
        except Exception:
            hand_ids = None
        opp_board_ids = []
        for box in ROI_MAP["opp_board_slots"]:
            card = self.db.identify_crop(self._crop(frame, box))
            if card:
                opp_board_ids.append(card["id"])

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

        self.fsm.update({
            "my_hp": self._read_int(self._crop(frame, ROI_MAP["my_hp"]), 20),
            "opp_hp": self._read_int(self._crop(frame, ROI_MAP["opp_hp"]), 20),
            "my_max_pp": my_max_pp,
            "is_my_turn": is_my_turn,
            "hand_ids": hand_ids,
            "opp_board_ids": opp_board_ids,
            "ep": ep if ep_ok else self.fsm.ep, "ep_ok": ep_ok,
            "sep": sep if sep_ok else self.fsm.sep, "sep_ok": sep_ok,
            "opp_ep": opp_ep if opp_ep_ok else self.fsm.opp_ep,
            "opp_ep_ok": opp_ep_ok,
            "opp_sep": opp_sep if opp_sep_ok else self.fsm.opp_sep,
            "opp_sep_ok": opp_sep_ok,
            "graveyard": my_gy, "graveyard_ok": my_gy_ok,
            "opp_graveyard": opp_gy, "opp_graveyard_ok": opp_gy_ok,
        })
        return f"對局 #{self.fsm.match_id} | Turn {self.fsm.turn} | 牌組: {self.deck_mgr.active_deck_name or '自動'} | 對手: {self.belief.get_top_prediction_label()}"

    def capture_full_snapshot(self) -> tuple[SVHeadlessEnv | None, list[tuple]]:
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
        env.hp[1], ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["opp_hp"]), "opp_hp", 20, 0, 20)
        note("opp_hp", ok, env.hp[1])
        env.hp[0], ok = self._read_int_safe(
            self._crop(frame, ROI_MAP["my_hp"]), "my_hp", 20, 0, 20)
        note("my_hp", ok, env.hp[0])

        cur_pp, max_pp, pp_ok = parse_pp_text(
            self._ocr_text(self._crop(frame, ROI_MAP["my_pp"])))
        if pp_ok:
            env.cur_pp[0], env.max_pp[0] = cur_pp, max_pp
        note("my_pp", pp_ok, (env.cur_pp[0], env.max_pp[0]))

        hand_cards, hand_boxes = self.extract_all_hand_cards(frame, env.cur_pp[0])
        env.hands[0] = hand_cards
        # Step 2: 以手牌 id 差分推估 combo 並填入 seen_self_cards
        self.last_hand_ids = [c["id"] for c in hand_cards]
        self.fsm.observe_hand_cards(self.last_hand_ids, is_my_turn=True)

        my_board_cards: list[dict] = []
        for side_idx, key in enumerate(["my_board_slots", "opp_board_slots"]):
            for box in ROI_MAP[key]:
                slot_img = self._crop(frame, box)
                h, w, _ = slot_img.shape
                atk = self._read_int(slot_img[int(h*0.65):, :int(w*0.45)], 0)
                hp = self._read_int(slot_img[int(h*0.65):, int(w*0.55):], 0)
                if hp > 0:
                    c_info = self.db.identify_crop(slot_img) or {"id": "unit", "name": "場上從者", "keywords": []}
                    f = Follower({**c_info, "atk": atk, "hp": hp}, summon_sick=False)
                    if self._color_ratio(slot_img, HSV_PURPLE_SEVO) > 0.05:
                        f.immune_turn = True
                        # 場上出現超進化無敵外框 -> 記錄該方已超進化
                        self.fsm.record_super_evolve(side_idx)
                    if side_idx == 0:
                        f.can_attack = self._color_ratio(slot_img, HSV_GREEN_GLOW) > 0.04
                        f.can_face = f.can_attack
                        my_board_cards.append(c_info)
                    env.boards[side_idx].append(f)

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

        # 對手職業徽章僅擷取保留，分類未完成前維持 unknown，不臆測
        meta["opp_class"] = self._extract_opp_class_icon(frame)
        meta["state"] = self.fsm.resource_state()
        self.last_snapshot_meta = meta
        if meta["low_confidence"]:
            print(f"[Perception] 快照低信心欄位（已回退 last-known）: "
                  f"{meta['low_confidence']}")

        hand_ids = [c["id"] for c in hand_cards]
        env.decks[0] = self.deck_mgr.get_remaining_self_deck(hand_ids, self.fsm.seen_self_cards)
        opp_pool = self.belief.sample_hidden_pool()
        env.hands[1] = opp_pool[:5]
        env.decks[1] = opp_pool[5:]
        return env, hand_boxes
