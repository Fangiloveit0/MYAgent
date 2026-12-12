from enum import Enum, auto
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from config import ROI_MAP, HSV_GREEN_GLOW, HSV_RED_COST, HSV_PURPLE_SEVO
from module_1_database import CardDatabase
from module_2_simulator import SVHeadlessEnv, Follower
from module_3_belief_tracker import PlayerDeckManager, OpponentBeliefTracker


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
    """對局生命週期有限狀態機與真實回合數追蹤器"""
    def __init__(self, belief: OpponentBeliefTracker):
        self.belief = belief
        self.phase = MatchPhase.IDLE
        self.turn = 1
        self.last_max_pp = 0
        self.match_id = 0
        self.seen_self_cards: list[str] = []

    def reset_match(self, reason: str):
        self.match_id += 1
        self.turn = 1
        self.last_max_pp = 0
        self.seen_self_cards.clear()
        self.belief.reset_for_new_match("2")
        print(f"[FSM] 新對局 #{self.match_id} 重置完成 ({reason})")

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
        self.phase = new_phase

        for cid in obs.get("opp_board_ids", []):
            self.belief.record_opponent_card(cid)


class ScreenPerception:
    def __init__(self, db: CardDatabase, deck_mgr: PlayerDeckManager, belief: OpponentBeliefTracker):
        self.db = db
        self.deck_mgr = deck_mgr
        self.belief = belief
        self.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
        self.fsm = MatchLifecycleTracker(belief)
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

    def _read_int(self, img: np.ndarray, default: int = 0) -> int:
        if img.size == 0:
            return default
        res, _ = self.ocr(img)
        if not res:
            return default
        digits = "".join(c for c in res[0][1] if c.isdigit())
        return int(digits) if digits else default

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

        pp_res, _ = self.ocr(self._crop(frame, ROI_MAP["my_pp"]))
        my_max_pp = 0
        if pp_res and "/" in pp_res[0][1]:
            parts = pp_res[0][1].split("/")
            my_max_pp = int("".join(c for c in parts[1] if c.isdigit()) or 0)

        is_my_turn = self._color_ratio(self._crop(frame, ROI_MAP["end_turn_btn"]), HSV_GREEN_GLOW) > 0.04
        opp_board_ids = []
        for box in ROI_MAP["opp_board_slots"]:
            card = self.db.identify_crop(self._crop(frame, box))
            if card:
                opp_board_ids.append(card["id"])

        self.fsm.update({
            "my_hp": self._read_int(self._crop(frame, ROI_MAP["my_hp"]), 20),
            "opp_hp": self._read_int(self._crop(frame, ROI_MAP["opp_hp"]), 20),
            "my_max_pp": my_max_pp,
            "is_my_turn": is_my_turn,
            "opp_board_ids": opp_board_ids,
        })
        return f"對局 #{self.fsm.match_id} | Turn {self.fsm.turn} | 牌組: {self.deck_mgr.active_deck_name or '自動'} | 對手: {self.belief.get_top_prediction_label()}"

    def capture_full_snapshot(self) -> tuple[SVHeadlessEnv | None, list[tuple]]:
        """按下 Alt+S 時執行完整盤面解析並組裝可推演的 SVHeadlessEnv"""
        if self.camera is None:
            return None, []
        raw = self.camera.grab()
        if raw is None:
            return None, []
        frame, _ = self.ring_buffer.push(raw)

        env = SVHeadlessEnv()
        env.turn = max(1, self.fsm.turn)
        env.active = 0
        env.hp[1] = self._read_int(self._crop(frame, ROI_MAP["opp_hp"]), 20)
        env.hp[0] = self._read_int(self._crop(frame, ROI_MAP["my_hp"]), 20)

        pp_res, _ = self.ocr(self._crop(frame, ROI_MAP["my_pp"]))
        if pp_res and "/" in pp_res[0][1]:
            parts = pp_res[0][1].split("/")
            env.cur_pp[0] = int("".join(c for c in parts[0] if c.isdigit()) or 0)
            env.max_pp[0] = int("".join(c for c in parts[1] if c.isdigit()) or env.cur_pp[0])

        hand_cards, hand_boxes = self.extract_all_hand_cards(frame, env.cur_pp[0])
        env.hands[0] = hand_cards

        # TODO (Step 2): 從畫面與 FSM 同步 ep, sep, combo_count, earth_sigils, graveyard, has_super_evolved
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
                    if side_idx == 0:
                        f.can_attack = self._color_ratio(slot_img, HSV_GREEN_GLOW) > 0.04
                        f.can_face = f.can_attack
                    env.boards[side_idx].append(f)

        hand_ids = [c["id"] for c in hand_cards]
        env.decks[0] = self.deck_mgr.get_remaining_self_deck(hand_ids, self.fsm.seen_self_cards)
        opp_pool = self.belief.sample_hidden_pool()
        env.hands[1] = opp_pool[:5]
        env.decks[1] = opp_pool[5:]
        return env, hand_boxes
