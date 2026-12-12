import random
import numpy as np
from config import (ACTION_SIZE, ITEM_DIM, GLOBAL_DIM, MAX_HAND, MAX_BOARD,
                    ROI_MAP, board_slot_boxes)
from module_1_database import CardDatabase

# Step 17：咒術增幅機制判定快取。_effective_cost 在 legal mask /
# encode 熱路徑反覆呼叫，原本每次掃 effects_v2 branches。
# 以 id(card) 為鍵並保存 card 參照防 id 重用誤判；卡片
# effects_v2 視為靜態（compile 重跑會產生新 dict 物件）。
_SPELLBOOST_MECHANIC_CACHE: dict = {}


class Follower:
    """場上從者實體：保存即時攻防、關鍵字狀態與卡片完整規則參照"""
    __slots__ = (
        "card_id", "name", "atk", "hp", "max_hp",
        "can_attack", "can_face", "ward", "bane", "drain",
        "immune_turn", "sevo_face", "card_data"
    )

    def __init__(self, card: dict, summon_sick: bool = True):
        self.card_id = card.get("id", "0")
        self.name = card.get("name", "從者")
        self.atk = int(card.get("atk", 1))
        self.hp = int(card.get("hp", 1))
        self.max_hp = self.hp
        self.card_data = card

        kw = card.get("keywords", [])
        self.ward = "ward" in kw
        self.bane = "bane" in kw
        self.drain = "drain" in kw
        self.sevo_face = int(card.get("effects", {}).get("sevo_face", 0))
        self.immune_turn = False

        if "storm" in kw:
            self.can_attack, self.can_face = True, True
        elif "rush" in kw:
            self.can_attack, self.can_face = True, False
        else:
            self.can_attack = not summon_sick
            self.can_face = not summon_sick

    def apply_keyword(self, kw: str):
        if kw == "storm":
            self.can_attack = True
            self.can_face = True
        elif kw == "rush":
            self.can_attack = True
        elif kw == "ward":
            self.ward = True
        elif kw == "bane":
            self.bane = True
        elif kw == "drain":
            self.drain = True

    def clone(self) -> "Follower":
        f = Follower.__new__(Follower)
        f.card_id, f.name = self.card_id, self.name
        f.atk, f.hp, f.max_hp = self.atk, self.hp, self.max_hp
        f.can_attack, f.can_face = self.can_attack, self.can_face
        f.ward, f.bane, f.drain = self.ward, self.bane, self.drain
        f.immune_turn, f.sevo_face = self.immune_turn, self.sevo_face
        f.card_data = self.card_data
        return f

    def write_feature_vector(self, vec: np.ndarray) -> None:
        """把特徵直接寫入既有列（Step 17：encode 熱路徑免配置）。

        vec 須為長度 ITEM_DIM 的零列（encode 的矩陣列），
        只寫非零維度，語意與 to_feature_vector 相同。
        """
        vec[1] = self.atk / 12.0
        vec[2] = self.hp / 12.0
        vec[3] = 1.0
        vec[4] = float(self.can_face)
        vec[5] = float(self.can_attack)
        vec[6] = float(self.ward)
        vec[7] = float(self.bane)
        vec[8] = float(self.drain)
        vec[14] = float(self.immune_turn)
        vec[15] = self.sevo_face / 5.0

    def to_feature_vector(self) -> np.ndarray:
        vec = np.zeros(ITEM_DIM, dtype=np.float32)
        self.write_feature_vector(vec)
        return vec


class SVHeadlessEnv:
    """無 UI 極速對戰模擬器：支援連擊、土印、葬送、死靈術、增幅與超進化分支"""
    __slots__ = (
        "turn", "active", "hp", "max_pp", "cur_pp", "ep", "sep", "extra_pp_used",
        "combo_count", "earth_sigils", "graveyard", "has_super_evolved",
        "hands", "decks", "boards", "done", "winner",
        "last_illegal_action", "illegal_count"
    )

    def __init__(self, deck0: list = None, deck1: list = None):
        self.turn = 1
        self.active = 0
        self.hp = [20, 20]
        self.max_pp = [1, 0]
        self.cur_pp = [1, 0]
        self.ep = [2, 2]
        self.sep = [2, 2]
        self.extra_pp_used = [False, False]

        self.combo_count = [0, 0]
        self.earth_sigils = [0, 0]
        self.graveyard = [0, 0]
        self.has_super_evolved = [False, False]

        self.decks = [list(deck0 or []), list(deck1 or [])]
        random.shuffle(self.decks[0])
        random.shuffle(self.decks[1])
        self.hands = [
            [self.decks[0].pop() for _ in range(min(4, len(self.decks[0])))],
            [self.decks[1].pop() for _ in range(min(4, len(self.decks[1])))],
        ]
        self.boards: list[list[Follower]] = [[], []]
        self.done = False
        self.winner = -1
        self.last_illegal_action = None
        self.illegal_count = 0

    def clone(self) -> "SVHeadlessEnv":
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        env.turn, env.active = self.turn, self.active
        env.hp = [self.hp[0], self.hp[1]]
        env.max_pp, env.cur_pp = [self.max_pp[0], self.max_pp[1]], [self.cur_pp[0], self.cur_pp[1]]
        env.ep, env.sep = [self.ep[0], self.ep[1]], [self.sep[0], self.sep[1]]
        env.extra_pp_used = [self.extra_pp_used[0], self.extra_pp_used[1]]

        env.combo_count = [self.combo_count[0], self.combo_count[1]]
        env.earth_sigils = [self.earth_sigils[0], self.earth_sigils[1]]
        env.graveyard = [self.graveyard[0], self.graveyard[1]]
        env.has_super_evolved = [self.has_super_evolved[0], self.has_super_evolved[1]]

        env.decks = [list(self.decks[0]), list(self.decks[1])]
        env.hands = [list(self.hands[0]), list(self.hands[1])]
        env.boards = [[f.clone() for f in self.boards[0]], [f.clone() for f in self.boards[1]]]
        env.done, env.winner = self.done, self.winner
        env.last_illegal_action = getattr(self, "last_illegal_action", None)
        env.illegal_count = getattr(self, "illegal_count", 0)
        return env

    def _effective_cost(self, card: dict) -> int:
        base_cost = int(card.get("cost", 0))
        sb_count = int(card.get("spellboost_count", 0))
        if sb_count > 0 and self._has_spellboost_mechanic(card):
            return max(0, base_cost - sb_count)
        return base_cost

    def _has_spellboost_mechanic(self, card: dict) -> bool:
        hit = _SPELLBOOST_MECHANIC_CACHE.get(id(card))
        if hit is not None and hit[0] is card:
            return hit[1]
        v2 = card.get("effects_v2")
        result = bool(v2) and any(
            br.get("condition_type") == "spellboost"
            for br in v2.get("branches", []))
        if len(_SPELLBOOST_MECHANIC_CACHE) >= 8192:
            _SPELLBOOST_MECHANIC_CACHE.clear()
        _SPELLBOOST_MECHANIC_CACHE[id(card)] = (card, result)
        return result

    def get_legal_mask(self) -> np.ndarray:
        mask = np.zeros(ACTION_SIZE, dtype=np.float32)
        if self.done:
            return mask
        p, opp = self.active, 1 - self.active
        hand, board, opp_board = self.hands[p], self.boards[p], self.boards[opp]

        for i, card in enumerate(hand[:MAX_HAND]):
            if self._effective_cost(card) > self.cur_pp[p]:
                continue
            if card.get("type") == "follower" and len(board) >= MAX_BOARD:
                continue
            tgt_mode = card.get("target", "none")
            if tgt_mode == "none":
                mask[i * 13 + 0] = 1.0
            elif tgt_mode == "opp_follower":
                if opp_board:
                    for j in range(len(opp_board)):
                        mask[i * 13 + (2 + j)] = 1.0
                elif card.get("type") == "follower":
                    mask[i * 13 + 0] = 1.0
            elif tgt_mode == "my_follower":
                if board:
                    for j in range(len(board)):
                        mask[i * 13 + (8 + j)] = 1.0
                elif card.get("type") == "follower":
                    mask[i * 13 + 0] = 1.0

        can_evo = (p == 0 and self.turn >= 5) or (p == 1 and self.turn >= 4)
        can_sevo = (p == 0 and self.turn >= 7) or (p == 1 and self.turn >= 6)
        for i in range(len(board)):
            if can_evo and self.ep[p] > 0:
                mask[117 + i] = 1.0
            if can_sevo and self.sep[p] > 0 and not board[i].immune_turn:
                mask[122 + i] = 1.0

        has_ward = any(f.ward for f in opp_board)
        for i, f in enumerate(board):
            if not f.can_attack or f.atk <= 0:
                continue
            if not has_ward and f.can_face:
                mask[127 + i * 6 + 0] = 1.0
            for j, target in enumerate(opp_board):
                if has_ward and not target.ward:
                    continue
                mask[127 + i * 6 + (j + 1)] = 1.0

        if p == 1 and ((self.turn <= 5 and not self.extra_pp_used[0]) or (self.turn >= 6 and not self.extra_pp_used[1])):
            mask[157] = 1.0

        mask[158] = 1.0
        return mask

    def will_action_draw(self, action: int) -> bool:
        if action < 117:
            c_idx = action // 13
            if c_idx < len(self.hands[self.active]):
                card = self.hands[self.active][c_idx]
                v2 = card.get("effects_v2")
                if v2:
                    for br in v2.get("branches", []):
                        if br.get("trigger") == "fanfare":
                            if any(a.get("action_type") == "draw" and a.get("value", 0) > 0 for a in br.get("actions", [])):
                                return True
                return card.get("effects", {}).get("draw", 0) > 0
        return False

    def _cleanup_dead_followers(self, side: int):
        alive = []
        dead = []
        for f in self.boards[side]:
            if f.hp > 0:
                alive.append(f)
            else:
                dead.append(f)
        self.boards[side] = alive
        for f in dead:
            self.graveyard[side] += 1
            self.execute_compiled_branches(f.card_data, trigger="last_words", owner=side)

    def _apply_spellboost_to_hand(self, player: int, amount: int = 1):
        if amount <= 0:
            return
        new_hand = []
        for c in self.hands[player]:
            updated = dict(c)
            updated["spellboost_count"] = int(updated.get("spellboost_count", 0)) + amount
            new_hand.append(updated)
        self.hands[player] = new_hand

    def execute_compiled_branches(
        self,
        card: dict,
        trigger: str,
        t_idx: int = 0,
        owner: int | None = None,
        self_follower: Follower | None = None,
    ):
        p = self.active if owner is None else owner
        opp = 1 - p
        v2 = card.get("effects_v2")
        if not v2:
            return

        if trigger == "fanfare" and v2.get("is_earth_sigil"):
            self.earth_sigils[p] += 1

        for br in v2.get("branches", []):
            if br.get("trigger") != trigger:
                continue

            ctype = br.get("condition_type", "none")
            thresh = int(br.get("condition_threshold", 0))

            if ctype == "combo" and self.combo_count[p] < thresh:
                continue
            if ctype == "overflow" and self.max_pp[p] < max(7, thresh):
                continue
            if ctype == "super_evolved_state" and not self.has_super_evolved[p]:
                continue
            if ctype == "spellboost" and int(card.get("spellboost_count", 0)) < thresh:
                continue
            if ctype == "earth_rite":
                if self.earth_sigils[p] < thresh:
                    continue
                self.earth_sigils[p] -= thresh
            if ctype == "necromancy":
                if self.graveyard[p] < thresh:
                    continue
                self.graveyard[p] -= thresh
            if ctype == "burial_rite":
                fodder_indices = [i for i, c in enumerate(self.hands[p]) if c.get("type") == "follower"]
                if len(fodder_indices) < max(1, thresh):
                    continue
                fodder_indices.sort(key=lambda idx: self._effective_cost(self.hands[p][idx]))
                for idx in sorted(fodder_indices[:max(1, thresh)], reverse=True):
                    self.hands[p].pop(idx)
                    self.graveyard[p] += 1

            for act in br.get("actions", []):
                atype = act.get("action_type", "")
                val = int(act.get("value", 0))
                sec = int(act.get("secondary_value", 0))
                kw = act.get("keyword", "")

                if atype == "draw":
                    for _ in range(val):
                        if self.decks[p] and len(self.hands[p]) < MAX_HAND:
                            self.hands[p].append(self.decks[p].pop())
                elif atype == "dmg_face":
                    self.hp[opp] -= val
                elif atype == "dmg_follower":
                    if 2 <= t_idx <= 6 and (t_idx - 2) < len(self.boards[opp]):
                        self.boards[opp][t_idx - 2].hp -= val
                        self._cleanup_dead_followers(opp)
                elif atype == "dmg_all_opp":
                    for f in self.boards[opp]:
                        f.hp -= val
                    self._cleanup_dead_followers(opp)
                elif atype == "heal":
                    self.hp[p] = min(20, self.hp[p] + val)
                elif atype == "ramp" and self.max_pp[p] < 10:
                    self.max_pp[p] = min(10, self.max_pp[p] + val)
                elif atype == "buff_self" and self_follower is not None:
                    self_follower.atk += val
                    self_follower.hp += sec
                    self_follower.max_hp += sec
                elif atype == "buff_ally":
                    if 8 <= t_idx <= 12 and (t_idx - 8) < len(self.boards[p]):
                        ally = self.boards[p][t_idx - 8]
                        ally.atk += val
                        ally.hp += sec
                        ally.max_hp += sec
                elif atype == "buff_all_ally":
                    # Step 16：全體增益套用我方場上所有從者（含自身，
                    # 若已進場），不再以單體 buff_ally 近似低估。
                    for ally in self.boards[p]:
                        ally.atk += val
                        ally.hp += sec
                        ally.max_hp += sec
                elif atype == "destroy_opp_follower":
                    if 2 <= t_idx <= 6 and (t_idx - 2) < len(self.boards[opp]):
                        self.boards[opp][t_idx - 2].hp = 0
                        self._cleanup_dead_followers(opp)
                elif atype == "summon_follower":
                    count = max(1, sec)
                    token_tpl = {"id": "token", "name": "衍生物", "atk": max(1, val), "hp": max(1, val), "keywords": [kw] if kw else []}
                    for _ in range(count):
                        if len(self.boards[p]) < MAX_BOARD:
                            self.boards[p].append(Follower(token_tpl, summon_sick=True))
                elif atype == "gain_keyword" and kw:
                    if 8 <= t_idx <= 12 and (t_idx - 8) < len(self.boards[p]):
                        self.boards[p][t_idx - 8].apply_keyword(kw)
                    elif self_follower is not None:
                        self_follower.apply_keyword(kw)
                elif atype == "add_earth_sigil":
                    self.earth_sigils[p] += val
                elif atype == "spellboost_hand":
                    self._apply_spellboost_to_hand(p, val)

    def _execute_legacy_effects(self, card: dict, t_idx: int):
        p, opp = self.active, 1 - self.active
        eff = card.get("effects", {})
        for _ in range(eff.get("draw", 0)):
            if self.decks[p] and len(self.hands[p]) < MAX_HAND:
                self.hands[p].append(self.decks[p].pop())
        self.hp[opp] -= eff.get("dmg_face", 0)
        self.hp[p] = min(20, self.hp[p] + eff.get("heal", 0))
        if eff.get("ramp", 0) and self.max_pp[p] < 10:
            self.max_pp[p] += 1
        dmg_f = eff.get("dmg_follower", 0)
        if dmg_f > 0:
            if 2 <= t_idx <= 6 and (t_idx - 2) < len(self.boards[opp]):
                self.boards[opp][t_idx - 2].hp -= dmg_f
            elif card.get("target") == "none":
                for f in self.boards[opp]:
                    f.hp -= dmg_f
            self._cleanup_dead_followers(opp)
        if 8 <= t_idx <= 12 and (t_idx - 8) < len(self.boards[p]):
            ally = self.boards[p][t_idx - 8]
            ally.atk += eff.get("buff_atk", 0)
            ally.hp += eff.get("buff_hp", 0)
            ally.max_hp += eff.get("buff_hp", 0)

    def validate_action(self, action) -> tuple:
        """合法性檢查（Step 14）：(ok, reason)，不改狀態。

        以 get_legal_mask 為單一真相來源（費用/目標/攻擊/進化
        門檻/守護限制皆含），另擋型別錯誤、越界與保留動作 159。
        """
        if isinstance(action, bool) or not isinstance(
                action, (int, np.integer)):
            return False, f"動作型別錯誤: {type(action).__name__}"
        action = int(action)
        if self.done:
            return False, "對局已結束"
        if not 0 <= action < ACTION_SIZE:
            return False, f"動作越界: {action}"
        if action == 159:
            return False, "159 為保留動作"
        if self.get_legal_mask()[action] <= 0:
            return False, f"非法動作: {action}（費用/目標/攻擊限制不符）"
        return True, ""

    def step(self, action: int, skip_validation: bool = False) -> bool:
        """執行一步；非法動作安全 no-op 回 False，不崩潰不改狀態。

        skip_validation=True 僅供內部搜尋熱路徑（Step 16，Gemini
        審查）：動作已由 legal mask 產生時跳過重複 get_legal_mask，
        外部/根節點動作仍走完整驗證。呼叫端須保證動作合法。
        """
        if skip_validation:
            ok, reason = True, ""
        else:
            ok, reason = self.validate_action(action)
        if not ok:
            self.last_illegal_action = (action, reason)
            self.illegal_count = getattr(self, "illegal_count", 0) + 1
            return False
        action = int(action)
        p, opp = self.active, 1 - self.active

        if action < 117:
            c_idx, t_idx = action // 13, action % 13
            card = self.hands[p].pop(c_idx)
            self.cur_pp[p] -= self._effective_cost(card)
            c_type = card.get("type", "follower")

            if c_type == "spell":
                self.graveyard[p] += 1
                self._apply_spellboost_to_hand(p, 1)

            summoned_follower = None
            if c_type == "follower" and len(self.boards[p]) < MAX_BOARD:
                summoned_follower = Follower(card, summon_sick=True)
                self.boards[p].append(summoned_follower)

            if card.get("effects_v2"):
                self.execute_compiled_branches(
                    card, trigger="fanfare", t_idx=t_idx, owner=p, self_follower=summoned_follower
                )
            else:
                self._execute_legacy_effects(card, t_idx)

            self.combo_count[p] += 1

        elif 117 <= action <= 121:
            self.ep[p] -= 1
            f = self.boards[p][action - 117]
            f.atk += 2
            f.hp += 2
            f.max_hp += 2
            f.can_attack = True
            self.execute_compiled_branches(f.card_data, trigger="evolve", owner=p, self_follower=f)

        elif 122 <= action <= 126:
            self.sep[p] -= 1
            self.has_super_evolved[p] = True
            f = self.boards[p][action - 122]
            f.atk += 3
            f.hp += 3
            f.max_hp += 3
            f.can_attack = True
            f.immune_turn = True
            if f.card_data.get("effects_v2"):
                self.execute_compiled_branches(f.card_data, trigger="super_evolve", owner=p, self_follower=f)
            else:
                self.hp[opp] -= f.sevo_face

        elif 127 <= action <= 156:
            rel = action - 127
            atk_idx, tgt_idx = rel // 6, rel % 6
            attacker = self.boards[p][atk_idx]
            attacker.can_attack = False

            self.execute_compiled_branches(attacker.card_data, trigger="strike", t_idx=tgt_idx, owner=p, self_follower=attacker)

            if attacker.drain:
                self.hp[p] = min(20, self.hp[p] + attacker.atk)

            if tgt_idx == 0:
                self.hp[opp] -= attacker.atk
            else:
                defender = self.boards[opp][tgt_idx - 1]
                defender.hp -= attacker.atk
                if not attacker.immune_turn:
                    attacker.hp -= defender.atk
                    if defender.bane:
                        attacker.hp = 0
                if attacker.bane:
                    defender.hp = 0
                if defender.hp <= 0 and attacker.immune_turn:
                    self.hp[opp] -= 1

                self._cleanup_dead_followers(p)
                self._cleanup_dead_followers(opp)

        elif action == 157:
            self.cur_pp[p] += 1
            self.extra_pp_used[0 if self.turn <= 5 else 1] = True

        elif action == 158:
            for f in list(self.boards[p]):
                self.execute_compiled_branches(f.card_data, trigger="end_of_turn", owner=p, self_follower=f)
                f.immune_turn = False

            self.combo_count[p] = 0
            self.active = opp
            if self.active == 0:
                self.turn += 1
            if self.max_pp[self.active] < 10:
                self.max_pp[self.active] += 1
            self.cur_pp[self.active] = self.max_pp[self.active]

            for f in self.boards[self.active]:
                f.can_attack = True
                f.can_face = True

            if self.decks[self.active] and len(self.hands[self.active]) < MAX_HAND:
                self.hands[self.active].append(self.decks[self.active].pop())
            elif not self.decks[self.active]:
                self.hp[self.active] = 0

        if self.hp[0] <= 0 or self.hp[1] <= 0 or self.turn > 25:
            self.done = True
            self.winner = 0 if self.hp[1] <= 0 else 1
        return True

    def encode_structured_state(self, db: CardDatabase) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p, opp = self.active, 1 - self.active
        g_vec = np.array([
            self.turn / 15.0,
            self.hp[p] / 20.0,
            self.hp[opp] / 20.0,
            self.cur_pp[p] / 10.0,
            self.max_pp[p] / 10.0,
            self.ep[p] / 2.0,
            self.sep[p] / 2.0,
            len(self.hands[p]) / 9.0,
            len(self.hands[opp]) / 9.0,
            len(self.decks[p]) / 40.0,
            len(self.decks[opp]) / 40.0,
            float(p == 1),
            self.combo_count[p] / 10.0,
            self.earth_sigils[p] / 5.0,
            self.graveyard[p] / 30.0,
            self.graveyard[opp] / 30.0,
            float(self.has_super_evolved[p]),
            float(self.has_super_evolved[opp]),
        ], dtype=np.float32)

        hand_mat = np.zeros((MAX_HAND, ITEM_DIM), dtype=np.float32)
        for i, c in enumerate(self.hands[p][:MAX_HAND]):
            vec = db.card_to_feature_vector(c)
            vec[0] = self._effective_cost(c) / 10.0
            hand_mat[i] = vec

        my_b_mat = np.zeros((MAX_BOARD, ITEM_DIM), dtype=np.float32)
        for i, f in enumerate(self.boards[p][:MAX_BOARD]):
            f.write_feature_vector(my_b_mat[i])

        opp_b_mat = np.zeros((MAX_BOARD, ITEM_DIM), dtype=np.float32)
        for i, f in enumerate(self.boards[opp][:MAX_BOARD]):
            f.write_feature_vector(opp_b_mat[i])

        return g_vec, hand_mat, my_b_mat, opp_b_mat

    def _board_box(self, side: str, idx: int,
                   dynamic_board_boxes=None) -> tuple:
        """取場上第 idx 格的 overlay 框（Step 3 動態格子串接）。

        優先用感知層當下偵測到的實際格子（last_board_boxes，依數量
        置中排版）；無動態資料或索引超出時，依目前場上數量以
        board_slot_boxes 推算，仍超出才退回滿額模板。舊版一律用
        滿額 5 格模板，場上非 5 隻時框位與實際從者錯位。
        """
        boxes = None
        if isinstance(dynamic_board_boxes, dict):
            boxes = dynamic_board_boxes.get(side)
        elif isinstance(dynamic_board_boxes, (list, tuple)) \
                and len(dynamic_board_boxes) == 2:
            boxes = dynamic_board_boxes[0 if side == "my" else 1]
        if boxes and 0 <= idx < len(boxes):
            return tuple(boxes[idx])
        count = len(self.boards[0 if side == "my" else 1])
        inferred = board_slot_boxes(max(count, idx + 1), side)
        if 0 <= idx < len(inferred):
            return inferred[idx]
        template = ROI_MAP["my_board_slots" if side == "my"
                           else "opp_board_slots"]
        return template[min(idx, len(template) - 1)]

    def describe_action(self, action: int, dynamic_hand_boxes: list[tuple] = None,
                        dynamic_board_boxes=None) -> dict:
        """把動作編碼轉為 overlay 顯示資訊。

        dynamic_board_boxes 為感知層 last_board_boxes
        （{"my": [...], "opp": [...]} 或 (my_boxes, opp_boxes)），
        使進化/攻擊/指定目標的框對準實際從者位置；未提供時依
        目前場上數量推算置中格子。
        """
        p = self.active
        my_side = "my" if p == 0 else "opp"
        opp_side = "opp" if p == 0 else "my"
        hand_boxes = dynamic_hand_boxes if dynamic_hand_boxes else ROI_MAP["my_hand_slots"]

        if action < 117:
            c_idx, t_idx = action // 13, action % 13
            card_name = self.hands[p][c_idx]["name"] if c_idx < len(self.hands[p]) else f"手牌{c_idx+1}"
            src_box = hand_boxes[c_idx] if c_idx < len(hand_boxes) else ROI_MAP["my_hand_slots"][min(c_idx, 8)]
            res = {"type": "play_card", "label": f"打出：{card_name}",
                   "box": src_box, "color": "#00e676",
                   "hand_index": c_idx, "box_stale": False}
            if 2 <= t_idx <= 6:
                res["label"] += f" → 敵第{t_idx-1}格"
                res["target_box"] = self._board_box(
                    opp_side, t_idx - 2, dynamic_board_boxes)
            elif 8 <= t_idx <= 12:
                res["label"] += f" → 我第{t_idx-7}格"
                res["target_box"] = self._board_box(
                    my_side, t_idx - 8, dynamic_board_boxes)
            return res

        if 117 <= action <= 121:
            idx = action - 117
            return {"type": "evolve", "label": f"進化第 {idx+1} 格從者",
                    "box": self._board_box(my_side, idx, dynamic_board_boxes),
                    "color": "#ffab00"}

        if 122 <= action <= 126:
            idx = action - 122
            return {"type": "super_evolve", "label": f"超進化第 {idx+1} 格 (+3/+3)",
                    "box": self._board_box(my_side, idx, dynamic_board_boxes),
                    "color": "#d500f9"}

        if 127 <= action <= 156:
            rel = action - 127
            atk_idx, tgt_idx = rel // 6, rel % 6
            src_box = self._board_box(my_side, atk_idx, dynamic_board_boxes)
            if tgt_idx == 0:
                return {"type": "attack", "label": "攻擊 → 敵方主戰者", "box": src_box, "target_box": ROI_MAP["opp_hp"], "color": "#ff1744"}
            return {"type": "attack", "label": f"攻擊 → 敵第{tgt_idx}格", "box": src_box,
                    "target_box": self._board_box(opp_side, tgt_idx - 1,
                                                  dynamic_board_boxes),
                    "color": "#ff9100"}

        if action == 157:
            return {"type": "extra_pp", "label": "啟動額外 PP (+1)", "box": ROI_MAP["extra_pp_btn"], "color": "#ff9100"}

        return {"type": "end_turn", "label": "結束回合", "box": ROI_MAP["end_turn_btn"], "color": "#38bdf8"}
