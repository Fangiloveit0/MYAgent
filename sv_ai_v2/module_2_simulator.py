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
# Step22：靜態費用修正（cost_reduce_self/set_cost_self）掃描快取，
# 同上以 id(card) 為鍵並保存參照防重用。
_COST_STATIC_CACHE: dict = {}


class Follower:
    """場上從者實體：保存即時攻防、關鍵字狀態與卡片完整規則參照"""
    __slots__ = (
        "card_id", "name", "atk", "hp", "max_hp",
        "can_attack", "can_face", "ward", "bane", "drain",
        "immune_turn", "sevo_face", "card_data",
        # Step22 常駐限制/暫時效果（預設 False/空 = 舊行為）
        "untargetable", "immune_damage", "cannot_attack",
        "double_attack", "extra_attack_used",
        "temp_keywords", "temp_buffs",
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
        v2 = card.get("effects_v2") or {}
        self.untargetable = bool(v2.get("untargetable", card.get("untargetable", False)))
        self.immune_damage = bool(v2.get("immune_damage", card.get("immune_damage", False)))
        self.cannot_attack = bool(v2.get("cannot_attack", card.get("cannot_attack", False)))
        self.double_attack = bool(v2.get("double_attack", card.get("double_attack", False)))
        self.extra_attack_used = False
        self.temp_keywords = []
        self.temp_buffs = []

        if "storm" in kw:
            self.can_attack, self.can_face = True, True
        elif "rush" in kw:
            self.can_attack, self.can_face = True, False
        else:
            self.can_attack = not summon_sick
            self.can_face = not summon_sick

    def apply_keyword(self, kw: str, duration: str = ""):
        if duration == "until_end_of_turn":
            self.temp_keywords.append(kw)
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
        f.untargetable = getattr(self, "untargetable", False)
        f.immune_damage = getattr(self, "immune_damage", False)
        f.cannot_attack = getattr(self, "cannot_attack", False)
        f.double_attack = getattr(self, "double_attack", False)
        f.extra_attack_used = getattr(self, "extra_attack_used", False)
        f.temp_keywords = list(getattr(self, "temp_keywords", []))
        f.temp_buffs = list(getattr(self, "temp_buffs", []))
        return f

    def remove_temp_effects(self):
        """回合結束移除 until_end_of_turn 增益/關鍵字（Step22）。

        近似：暫時關鍵字移除時直接關閉對應旗標，即使原本常駐
        亦然（罕見且影響小）；暫時增益反向扣除，HP 可因此歸零
        由呼叫端 cleanup。
        """
        for atk, hp in getattr(self, "temp_buffs", []):
            self.atk = max(0, self.atk - atk)
            self.hp -= hp
            self.max_hp = max(1, self.max_hp - hp)
        self.temp_buffs = []
        for kw in getattr(self, "temp_keywords", []):
            if kw == "ward":
                self.ward = False
            elif kw == "bane":
                self.bane = False
            elif kw == "drain":
                self.drain = False
        self.temp_keywords = []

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
        "last_illegal_action", "illegal_count",
        # Step22: rng（隨機目標/棄牌，determinized 語意：clone 複製
        # rng 狀態，同一搜尋分支的隨機結果一致）、WB 計數器與
        # 策動待觸發佇列、主戰者生命上限。預設值皆為舊行為。
        "rng", "max_hp_leader", "evidence_count", "rally_count",
        "fusion_count", "pending_act", "_trigger_depth",
        "pp_lock_next", "rally_this_turn",
    )

    def __init__(self, deck0: list = None, deck1: list = None,
                 seed: int = None):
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

        # seed=None 時由全域 random 播種：random.seed() 後建立的
        # env 隨機效果可重現（相容既有測試/訓練播種方式）。
        self.rng = random.Random(
            seed if seed is not None else random.getrandbits(64))
        self.max_hp_leader = [20, 20]
        # Step23: 先手開局即計證據 1，後手於其第一回合開始 +1，
        # 雙方依自己回合數對稱累積（原版後手永遠早一回合達成）。
        self.evidence_count = [1, 0]
        self.rally_count = [0, 0]
        self.rally_this_turn = [0, 0]
        self.fusion_count = [0, 0]
        self.pp_lock_next = [0, 0]
        self.pending_act = [[], []]
        self._trigger_depth = 0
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
        # Step22 狀態（getattr 容錯手刻 env，如 bench/舊測試）
        env.rng = random.Random()
        src_rng = getattr(self, "rng", None)
        if src_rng is not None:
            env.rng.setstate(src_rng.getstate())
        env.max_hp_leader = list(getattr(self, "max_hp_leader", [20, 20]))
        env.evidence_count = list(getattr(self, "evidence_count", [0, 0]))
        env.rally_count = list(getattr(self, "rally_count", [0, 0]))
        env.fusion_count = list(getattr(self, "fusion_count", [0, 0]))
        env.pending_act = [list(x) for x in
                           getattr(self, "pending_act", [[], []])]
        env._trigger_depth = getattr(self, "_trigger_depth", 0)
        env.pp_lock_next = list(getattr(self, "pp_lock_next", [0, 0]))
        env.rally_this_turn = list(getattr(self, "rally_this_turn", [0, 0]))
        return env

    def _ensure_state(self):
        """手刻 env（__new__ 後逐欄位賦值）補 Step22 欄位預設。"""
        if getattr(self, "rng", None) is None:
            self.rng = random.Random(random.getrandbits(64))
            self.max_hp_leader = [20, 20]
            self.evidence_count = [0, 0]
            self.rally_count = [0, 0]
            self.fusion_count = [0, 0]
            self.pending_act = [[], []]
            self._trigger_depth = 0
            self.pp_lock_next = [0, 0]
            self.rally_this_turn = [0, 0]

    def _metric(self, name: str, p: int, card: dict = None) -> int:
        """通用門檻/變量數值的量測值（Step22）。未知名稱回 0。"""
        self._ensure_state()
        opp = 1 - p
        table = {
            "my_hp": self.hp[p], "opp_hp": self.hp[opp],
            "my_hand": len(self.hands[p]), "opp_hand": len(self.hands[opp]),
            "my_board": len(self.boards[p]), "opp_board": len(self.boards[opp]),
            "my_board_count": len(self.boards[p]),
            "opp_board_count": len(self.boards[opp]),
            "all_board_count": len(self.boards[p]) + len(self.boards[opp]),
            "my_hand_count": len(self.hands[p]),
            "opp_hand_count": len(self.hands[opp]),
            "my_graveyard": self.graveyard[p],
            "opp_graveyard": self.graveyard[opp],
            "earth_sigils": self.earth_sigils[p],
            "combo_count": self.combo_count[p],
            "evidence_count": self.evidence_count[p],
            "rally_count": self.rally_count[p],
            "rally_this_turn": getattr(self, "rally_this_turn", [0,0])[p],
            "fusion_count": self.fusion_count[p],
            "max_pp": self.max_pp[p], "turn": self.turn,
            "opp_ward": int(any(f.ward for f in self.boards[opp])),
            "my_ward": int(any(f.ward for f in self.boards[p])),
            "hp_missing": max(0, self.max_hp_leader[p] - self.hp[p]),
        }
        return int(table.get(name, 0))

    def _condition_met(self, br: dict, p: int, card: dict) -> bool:
        """非消耗型條件檢查（消耗型 earth/necromancy/burial 在
        execute 內處理；此處僅作存在性檢查供費用靜態修正用）。"""
        ctype = br.get("condition_type", "none")
        thresh = int(br.get("condition_threshold", 0))
        if ctype == "none":
            return True
        if ctype == "combo":
            return self.combo_count[p] >= thresh
        if ctype == "overflow":
            return self.max_pp[p] >= max(7, thresh)
        if ctype == "super_evolved_state":
            return bool(self.has_super_evolved[p])
        if ctype == "spellboost":
            return int(card.get("spellboost_count", 0)) >= thresh
        if ctype == "earth_rite":
            return self.earth_sigils[p] >= thresh
        if ctype == "necromancy":
            return self.graveyard[p] >= thresh
        if ctype == "burial_rite":
            return any(c.get("type") == "follower" for c in self.hands[p])
        if ctype == "rally_this_turn":
            return getattr(self, "rally_this_turn", [0, 0])[p] >= max(1, thresh)
        if ctype in ("evidence", "rally", "fusion"):
            # WB 計數器近似：證據每回合開始 +1（另可 gain_evidence）、
            # 連携=累計進場從者數、融合=fuse 消耗素材數；皆不消耗。
            return self._metric(ctype + "_count", p, card) >= thresh
        if ctype == "threshold":
            val = self._metric(br.get("condition_metric", ""), p, card)
            op = br.get("condition_op", ">=")
            return {">=": val >= thresh, "<=": val <= thresh,
                    ">": val > thresh, "<": val < thresh,
                    "==": val == thresh}.get(op, val >= thresh)
        # Step23: 未知條件不臆測發動（原回 True 系統性高估）
        return False

    def _cost_static_actions(self, card: dict) -> list:
        hit = _COST_STATIC_CACHE.get(id(card))
        if hit is not None and hit[0] is card:
            return hit[1]
        v2 = card.get("effects_v2") or {}
        result = [(br, act) for br in v2.get("branches", [])
                  for act in br.get("actions", [])
                  if act.get("action_type") in ("cost_reduce_self",
                                                "set_cost_self")]
        if len(_COST_STATIC_CACHE) >= 8192:
            _COST_STATIC_CACHE.clear()
        _COST_STATIC_CACHE[id(card)] = (card, result)
        return result

    def _effective_cost(self, card: dict) -> int:
        """費用：魔力增幅/手牌減費/靜態減費（Step22）。

        靜態條件以 active 玩家狀態評估（mask/encode 只查 active
        手牌）；舊卡無新欄位時與 Step21 完全相同。
        """
        cost = int(card.get("cost", 0))
        # Step23: set_cost 先行，再扣增幅/減費（原覆寫使減費失效）
        for br, act in self._cost_static_actions(card):
            if act["action_type"] == "set_cost_self" and \
                    self._condition_met(br, self.active, card):
                cost = int(act.get("value", 0))
        sb_count = int(card.get("spellboost_count", 0))
        if sb_count > 0 and self._has_spellboost_mechanic(card):
            cost -= sb_count
        cost -= int(card.get("cost_reduction", 0))
        for br, act in self._cost_static_actions(card):
            if act["action_type"] != "set_cost_self" and \
                    self._condition_met(br, self.active, card):
                cost -= int(act.get("value", 0))
        return max(0, cost)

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
        self._ensure_state()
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
                # Step22: 不能被指定者排除於指定目標外（隨機/全體不受影響）
                targetable = [j for j, f in enumerate(opp_board)
                              if not getattr(f, "untargetable", False)]
                if targetable:
                    for j in targetable:
                        mask[i * 13 + (2 + j)] = 1.0
                elif card.get("type") == "follower":
                    mask[i * 13 + 0] = 1.0
            elif tgt_mode == "my_follower":
                targetable = [j for j, f in enumerate(board)
                              if not getattr(f, "untargetable", False)]
                if targetable:
                    for j in targetable:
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
            if not f.can_attack or f.atk <= 0 or \
                    getattr(f, "cannot_attack", False):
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
                            if any(a.get("action_type") in ("draw", "draw_until") and a.get("value", 0) > 0 for a in br.get("actions", [])):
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
        # Step22: 我方從者被破壞觸發（倖存者，含謝幕曲新召喚者）；
        # depth 守衛防連鎖觸發無限遞迴。
        if dead and self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                for _ in dead:
                    for f in list(self.boards[side]):
                        if f.hp > 0:
                            self.execute_compiled_branches(
                                f.card_data,
                                trigger="ally_follower_destroyed",
                                owner=side, self_follower=f)
            finally:
                self._trigger_depth -= 1

    def _apply_spellboost_to_hand(self, player: int, amount: int = 1):
        if amount <= 0:
            return
        new_hand = []
        for c in self.hands[player]:
            updated = dict(c)
            updated["spellboost_count"] = int(updated.get("spellboost_count", 0)) + amount
            new_hand.append(updated)
        self.hands[player] = new_hand

    def _resolve_targets(self, act, p, t_idx, chosen_opp, chosen_my,
                         self_follower, context_follower, default_target):
        """action target → [(side, Follower)]（Step22）。

        target 空字串 = 舊 cards.json：嚴格依出牌 t_idx（無指定即
        no-op，Step21 行為不變）。明確 chosen_* 而無指定索引時
        （進化/攻擊/回合觸發）以最佳目標近似玩家選擇；random_*
        用 env.rng 不放回抽選（determinized）；all_* 全體。
        filter_cost_max 過濾指定目標（mask 不過濾，見報告）。
        """
        opp = 1 - p
        target = act.get("target", "") or default_target
        strict = not act.get("target", "")
        count = max(1, int(act.get("target_count", 1)))
        cost_max = int(act.get("filter_cost_max", -1))

        def eligible(f):
            return cost_max < 0 or int(f.card_data.get("cost", 0)) <= cost_max

        def best(board, side):
            cand = [(i, f) for i, f in enumerate(board)
                    if eligible(f) and not getattr(f, "untargetable", False)]
            if not cand:
                return []
            return [(side, max(cand, key=lambda x: x[1].atk + x[1].hp)[1])]

        if target == "self":
            return [(p, self_follower)] if self_follower is not None else []
        if target == "attacker":
            return [(opp, context_follower)] if context_follower is not None else []
        if target == "chosen_opp_follower":
            idx = chosen_opp
            if idx is None or idx < 0:
                idx = t_idx - 2 if 2 <= t_idx <= 6 else -1
            if 0 <= idx < len(self.boards[opp]):
                f = self.boards[opp][idx]
                ok = eligible(f) and not getattr(f, "untargetable", False)
                return [(opp, f)] if ok else []
            return [] if strict else best(self.boards[opp], opp)
        if target == "chosen_my_follower":
            idx = chosen_my
            if idx is None or idx < 0:
                idx = t_idx - 8 if 8 <= t_idx <= 12 else -1
            if 0 <= idx < len(self.boards[p]):
                f = self.boards[p][idx]
                if getattr(f, "untargetable", False):
                    return []
                return [(p, f)]
            return [] if strict else best(self.boards[p], p)
        if target == "chosen_any_follower":
            # 無動作編碼可指定任一從者：最佳敵方、次弱我方近似
            got = best(self.boards[opp], opp)
            if got:
                return got
            cand = [f for f in self.boards[p]
                    if not getattr(f, "untargetable", False)]
            if cand:
                return [(p, min(cand, key=lambda f: f.atk + f.hp))]
            return []
        if target in ("random_opp_follower", "random_my_follower",
                      "random_follower"):
            if target == "random_opp_follower":
                pool = [(opp, f) for f in self.boards[opp] if eligible(f)]
            elif target == "random_my_follower":
                pool = [(p, f) for f in self.boards[p] if eligible(f)]
            else:
                pool = ([(p, f) for f in self.boards[p]]
                        + [(opp, f) for f in self.boards[opp]])
                pool = [x for x in pool if eligible(x[1])]
            if not pool:
                return []
            return self.rng.sample(pool, min(count, len(pool)))
        if target == "all_opp_followers":
            return [(opp, f) for f in self.boards[opp]]
        if target == "all_my_followers":
            return [(p, f) for f in self.boards[p]]
        if target == "all_followers":
            return ([(p, f) for f in self.boards[p]]
                    + [(opp, f) for f in self.boards[opp]])
        return []

    def _draw_cards(self, player: int, n: int):
        for _ in range(max(0, n)):
            if self.decks[player] and len(self.hands[player]) < MAX_HAND:
                self.hands[player].append(self.decks[player].pop())

    def _generated_card(self, act) -> dict:
        """生成卡近似（Step22）：身分僅有名稱/類型/費用資訊時，
        以 1 費 1/1 從者（或指定費用法術/護符）佔位，見報告。"""
        ftype = act.get("filter_type") or "follower"
        cost = int(act.get("filter_cost", -1))
        return {"id": "generated", "name": act.get("token_name") or "生成卡",
                "type": ftype, "cost": cost if cost >= 0 else 1,
                "atk": 1, "hp": 1, "target": "none", "keywords": [],
                "effects": {}, "effects_v2": {"target_mode": "none",
                "keywords": [], "is_earth_sigil": False, "branches": []}}

    def execute_compiled_branches(
        self,
        card: dict,
        trigger: str,
        t_idx: int = 0,
        owner: int | None = None,
        self_follower: Follower | None = None,
        chosen_opp: int = -1,
        chosen_my: int = -1,
        context_follower: Follower | None = None,
    ):
        """執行 effects_v2 branches（Step22 擴充，舊資料行為不變）。

        近似語意（報告詳列）：choose-one 只執行第一選項；策動由
        step() 於下回合開始一次性觸發；證據/連携/融合為計數器；
        非 fanfare 的 chosen_* 以最佳目標近似；生成卡 1/1 佔位。
        """
        self._ensure_state()
        p = self.active if owner is None else owner
        opp = 1 - p
        v2 = card.get("effects_v2")
        if not v2:
            return

        if trigger == "fanfare" and v2.get("is_earth_sigil"):
            self.earth_sigils[p] += 1

        executed_choose_groups = set()
        for br in v2.get("branches", []):
            if br.get("trigger") != trigger:
                continue
            group = int(br.get("choose_group", 0))
            if group > 0 and group in executed_choose_groups:
                continue  # choose-one：第一選項近似

            ctype = br.get("condition_type", "none")
            thresh = int(br.get("condition_threshold", 0))
            if ctype in ("earth_rite", "necromancy", "burial_rite"):
                if not self._condition_met(br, p, card):
                    continue
                if ctype == "earth_rite":
                    self.earth_sigils[p] -= thresh
                elif ctype == "necromancy":
                    self.graveyard[p] -= thresh
                else:
                    fodder = [i for i, c in enumerate(self.hands[p])
                              if c.get("type") == "follower"]
                    fodder.sort(key=lambda i: self._effective_cost(self.hands[p][i]))
                    for idx in sorted(fodder[:max(1, thresh)], reverse=True):
                        self.hands[p].pop(idx)
                        self.graveyard[p] += 1
            elif not self._condition_met(br, p, card):
                continue

            # 融合近似：素材不足整段不執行（避免無素材白拿增益）
            fuse_acts = [a for a in br.get("actions", [])
                         if a.get("action_type") == "fuse"]
            if fuse_acts:
                need = sum(int(a.get("value", 1)) for a in fuse_acts)
                have = sum(1 for c in self.hands[p]
                           if c.get("type") == "follower")
                if have < need:
                    continue

            if group > 0:
                executed_choose_groups.add(group)

            for act in br.get("actions", []):
                atype = act.get("action_type", "")
                val = int(act.get("value", 0))
                sec = int(act.get("secondary_value", 0))
                kw = act.get("keyword", "")
                target = act.get("target", "")
                if act.get("value_source"):
                    val = self._metric(act["value_source"], p, card) * (val or 1)
                if act.get("secondary_source"):
                    sec = self._metric(act["secondary_source"], p, card) * (sec or 1)

                def targets(default):
                    return self._resolve_targets(
                        act, p, t_idx, chosen_opp, chosen_my,
                        self_follower, context_follower, default)

                if atype == "draw":
                    if target == "both_players":
                        self._draw_cards(p, val)
                        self._draw_cards(opp, val)
                    elif target == "opp_leader":
                        self._draw_cards(opp, val)
                    else:
                        self._draw_cards(p, val)
                elif atype == "draw_until":
                    self._draw_cards(p, max(0, val - len(self.hands[p])))
                elif atype == "discard_hand":
                    # 玩家選擇近似：rng 隨機捨棄
                    for _ in range(min(val, len(self.hands[p]))):
                        idx = self.rng.randrange(len(self.hands[p]))
                        self.hands[p].pop(idx)
                        self.graveyard[p] += 1
                elif atype == "shuffle_hand_to_deck":
                    for _ in range(min(val, len(self.hands[p]))):
                        idx = self.rng.randrange(len(self.hands[p]))
                        self.decks[p].append(self.hands[p].pop(idx))
                    self.rng.shuffle(self.decks[p])
                elif atype == "dmg_face":
                    if target == "my_leader":
                        self.hp[p] -= val
                    elif target == "both_leaders":
                        self.hp[p] -= val
                        self.hp[opp] -= val
                    else:
                        self.hp[opp] -= val
                elif atype in ("dmg_follower", "dmg_all_opp"):
                    default = ("all_opp_followers" if atype == "dmg_all_opp"
                               else "chosen_opp_follower")
                    for _side, f in targets(default):
                        if not getattr(f, "immune_damage", False):
                            f.hp -= val
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype == "heal":
                    if target in ("", "my_leader"):
                        self.hp[p] = min(self.max_hp_leader[p], self.hp[p] + val)
                    elif target == "opp_leader":
                        self.hp[opp] = min(self.max_hp_leader[opp],
                                           self.hp[opp] + val)
                    else:
                        for _side, f in targets("chosen_my_follower"):
                            f.hp = min(f.max_hp, f.hp + val)
                elif atype == "ramp":
                    self.max_pp[p] = min(10, self.max_pp[p] + val)
                elif atype == "restore_pp":
                    self.cur_pp[p] = min(self.max_pp[p], self.cur_pp[p] + val)
                elif atype == "reduce_opp_pp":
                    # Step23: 下回合 PP 鎖定（原永久扣 max_pp 嚴重高估）
                    self._ensure_state()
                    self.pp_lock_next[opp] += val
                elif atype in ("buff_self", "buff_ally", "buff_all_ally",
                               "buff_follower"):
                    default = {"buff_self": "self",
                               "buff_ally": "chosen_my_follower",
                               "buff_all_ally": "all_my_followers",
                               "buff_follower": "chosen_opp_follower"}[atype]
                    for _side, f in targets(default):
                        f.atk = max(0, f.atk + val)
                        f.hp += sec
                        f.max_hp = max(1, f.max_hp + sec)
                        if f.hp > f.max_hp and sec < 0:
                            f.hp = f.max_hp
                        if act.get("duration") == "until_end_of_turn":
                            f.temp_buffs.append((val, sec))
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype in ("destroy_opp_follower", "destroy_follower"):
                    for _side, f in targets("chosen_opp_follower"):
                        f.hp = 0
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype == "banish_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if f in self.boards[side]:
                            self.boards[side].remove(f)
                elif atype == "bounce_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if f not in self.boards[side]:
                            continue
                        self.boards[side].remove(f)
                        if len(self.hands[side]) < MAX_HAND:
                            self.hands[side].append(dict(f.card_data))
                        else:
                            self.graveyard[side] += 1  # 手牌滿近似進墓地
                elif atype == "transform_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if f not in self.boards[side]:
                            continue
                        idx = self.boards[side].index(f)
                        tpl = {"id": "token",
                               "name": act.get("token_name") or "變身衍生物",
                               "atk": max(0, val),
                               "hp": max(1, int(act.get("hp_value", 0)) or val),
                               "keywords": [kw] if kw else []}
                        new_f = Follower(tpl, summon_sick=True)
                        new_f.can_attack, new_f.can_face = f.can_attack, f.can_face
                        self.boards[side][idx] = new_f
                elif atype == "steal_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if side != opp or f not in self.boards[opp]:
                            continue
                        if len(self.boards[p]) < MAX_BOARD:
                            self.boards[opp].remove(f)
                            f.can_attack = f.can_face = False
                            self.boards[p].append(f)
                elif atype == "summon_follower":
                    side = opp if act.get("side") == "opp" else p
                    count = max(1, sec)
                    hp = int(act.get("hp_value", 0)) or val
                    tpl = {"id": "token",
                           "name": act.get("token_name") or "衍生物",
                           "atk": max(1, val), "hp": max(1, hp),
                           "keywords": [kw] if kw else []}
                    for _ in range(count):
                        if len(self.boards[side]) < MAX_BOARD:
                            self.boards[side].append(
                                Follower(tpl, summon_sick=True))
                            self.rally_count[side] += 1
                            self._ensure_state(); self.rally_this_turn[side] += 1
                elif atype == "copy_follower":
                    for _side, f in targets("chosen_my_follower"):
                        for _ in range(max(1, val)):
                            if len(self.boards[p]) >= MAX_BOARD:
                                break
                            clone = f.clone()
                            kws = clone.card_data.get("keywords", [])
                            clone.can_attack = "storm" in kws or "rush" in kws
                            clone.can_face = "storm" in kws
                            clone.extra_attack_used = False
                            self.boards[p].append(clone)
                            self.rally_count[p] += 1
                            self._ensure_state(); self.rally_this_turn[p] += 1
                elif atype == "copy_to_hand":
                    src_card = card
                    if target:
                        got = targets("self")
                        if got:
                            src_card = got[0][1].card_data
                    for _ in range(max(1, val)):
                        if len(self.hands[p]) < MAX_HAND:
                            self.hands[p].append(dict(src_card))
                elif atype == "add_to_hand":
                    for _ in range(max(1, val)):
                        if len(self.hands[p]) >= MAX_HAND:
                            break
                        if act.get("source") == "graveyard":
                            if self.graveyard[p] <= 0:
                                break
                            self.graveyard[p] -= 1
                        self.hands[p].append(self._generated_card(act))
                elif atype == "tutor":
                    ftype = act.get("filter_type", "")
                    fcost = int(act.get("filter_cost", -1))
                    for _ in range(max(1, val)):
                        if len(self.hands[p]) >= MAX_HAND:
                            break
                        hit = None
                        for i in range(len(self.decks[p]) - 1, -1, -1):
                            c = self.decks[p][i]
                            if ftype and c.get("type") != ftype:
                                continue
                            if fcost >= 0 and int(c.get("cost", 0)) != fcost:
                                continue
                            hit = i
                            break
                        if hit is None:
                            break
                        self.hands[p].append(self.decks[p].pop(hit))
                elif atype == "gain_keyword" and kw:
                    if target:
                        got = targets("self")
                    elif 8 <= t_idx <= 12 and (t_idx - 8) < len(self.boards[p]):
                        got = [(p, self.boards[p][t_idx - 8])]  # 舊行為
                    elif self_follower is not None:
                        got = [(p, self_follower)]
                    else:
                        got = []
                    for _side, f in got:
                        f.apply_keyword(kw, act.get("duration", ""))
                elif atype == "add_earth_sigil":
                    self.earth_sigils[p] += val
                elif atype == "spellboost_hand":
                    self._apply_spellboost_to_hand(p, val)
                elif atype == "cost_reduce_hand":
                    ftype = act.get("filter_type", "")
                    new_hand = []
                    for c in self.hands[p]:
                        if not ftype or c.get("type") == ftype:
                            c = dict(c)
                            c["cost_reduction"] = int(
                                c.get("cost_reduction", 0)) + val
                        new_hand.append(c)
                    self.hands[p] = new_hand
                elif atype in ("cost_reduce_self", "set_cost_self"):
                    pass  # 靜態費用修正由 _effective_cost 讀取
                elif atype == "gain_max_hp":
                    self.max_hp_leader[p] += val
                    self.hp[p] += val
                elif atype == "gain_evidence":
                    self.evidence_count[p] += val
                elif atype == "fuse":
                    fodder = [i for i, c in enumerate(self.hands[p])
                              if c.get("type") == "follower"]
                    fodder.sort(key=lambda i: self._effective_cost(self.hands[p][i]))
                    for idx in sorted(fodder[:val], reverse=True):
                        self.hands[p].pop(idx)
                        self.graveyard[p] += 1
                    self.fusion_count[p] += val

    def _execute_legacy_effects(self, card: dict, t_idx: int):
        p, opp = self.active, 1 - self.active
        eff = card.get("effects", {})
        for _ in range(eff.get("draw", 0)):
            if self.decks[p] and len(self.hands[p]) < MAX_HAND:
                self.hands[p].append(self.decks[p].pop())
        self.hp[opp] -= eff.get("dmg_face", 0)
        self._ensure_state()
        self.hp[p] = min(self.max_hp_leader[p], self.hp[p] + eff.get("heal", 0))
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
        self._ensure_state()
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
                self.rally_count[p] += 1
                self._ensure_state(); self.rally_this_turn[p] += 1
            # 策動近似：護符/法術的 act 能力於下個自己回合開始
            # 一次性自動觸發（忽略策動費用、不可重複，見報告）；
            # 從者卡的 act 則在場上每回合開始觸發。
            v2 = card.get("effects_v2") or {}
            if c_type != "follower" and any(
                    br.get("trigger") == "act"
                    for br in v2.get("branches", [])):
                self.pending_act[p].append(card)

            if card.get("effects_v2"):
                self.execute_compiled_branches(
                    card, trigger="fanfare", t_idx=t_idx, owner=p,
                    self_follower=summoned_follower,
                    chosen_opp=t_idx - 2 if 2 <= t_idx <= 6 else -1,
                    chosen_my=t_idx - 8 if 8 <= t_idx <= 12 else -1,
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

            defender = (self.boards[opp][tgt_idx - 1]
                        if tgt_idx > 0 else None)
            self.execute_compiled_branches(
                attacker.card_data, trigger="strike", owner=p,
                self_follower=attacker,
                chosen_opp=tgt_idx - 1 if tgt_idx > 0 else -1,
                context_follower=defender)
            if defender is not None and defender.hp > 0:
                self.execute_compiled_branches(
                    defender.card_data, trigger="attacked", owner=opp,
                    self_follower=defender, context_follower=attacker)

            defender_died = False
            if attacker.hp <= 0:
                self._cleanup_dead_followers(p)
                if defender is not None and defender.hp <= 0:
                    self._cleanup_dead_followers(opp)
            elif tgt_idx == 0:
                self.hp[opp] -= attacker.atk
                if attacker.drain:
                    self.hp[p] = min(self.max_hp_leader[p],
                                     self.hp[p] + attacker.atk)
            elif defender is None or defender.hp <= 0:
                # Step23: strike/attacked 已擊殺 defender，不幽靈反擊，
                # 補 strike_destroy；drain 依實際傷害（0）不回復。
                defender_died = defender is not None
                self._cleanup_dead_followers(p)
                self._cleanup_dead_followers(opp)
                if defender_died and attacker.hp > 0:
                    self.execute_compiled_branches(
                        attacker.card_data, trigger="strike_destroy",
                        owner=p, self_follower=attacker)
            else:
                dealt = 0
                if not getattr(defender, "immune_damage", False):
                    dealt = attacker.atk
                    defender.hp -= dealt
                if attacker.drain and dealt > 0:
                    self.hp[p] = min(self.max_hp_leader[p],
                                     self.hp[p] + dealt)
                if not attacker.immune_turn:
                    if not getattr(attacker, "immune_damage", False):
                        attacker.hp -= defender.atk
                    if defender.bane:
                        attacker.hp = 0
                if attacker.bane:
                    defender.hp = 0
                defender_died = defender.hp <= 0
                if defender_died and attacker.immune_turn:
                    self.hp[opp] -= 1

                self._cleanup_dead_followers(p)
                self._cleanup_dead_followers(opp)
                if defender_died and attacker.hp > 0:
                    self.execute_compiled_branches(
                        attacker.card_data, trigger="strike_destroy",
                        owner=p, self_follower=attacker)
            # 雙重攻擊近似：每回合額外攻擊一次
            if (attacker.hp > 0 and getattr(attacker, "double_attack", False)
                    and not attacker.extra_attack_used):
                attacker.extra_attack_used = True
                attacker.can_attack = True

        elif action == 157:
            self.cur_pp[p] += 1
            self.extra_pp_used[0 if self.turn <= 5 else 1] = True

        elif action == 158:
            for f in list(self.boards[p]):
                self.execute_compiled_branches(f.card_data, trigger="end_of_turn", owner=p, self_follower=f)
                f.immune_turn = False
            for f in list(self.boards[opp]):
                self.execute_compiled_branches(f.card_data, trigger="opp_end_of_turn", owner=opp, self_follower=f)
            for side in (p, opp):
                for f in self.boards[side]:
                    f.remove_temp_effects()
                self._cleanup_dead_followers(side)

            self.combo_count[p] = 0
            self._ensure_state()
            self.rally_this_turn[p] = 0
            self.active = opp
            if self.active == 0:
                self.turn += 1
            if self.max_pp[self.active] < 10:
                self.max_pp[self.active] += 1
            self.cur_pp[self.active] = max(
                0, self.max_pp[self.active]
                - self.pp_lock_next[self.active])
            self.pp_lock_next[self.active] = 0

            for f in self.boards[self.active]:
                f.can_attack = True
                f.can_face = True
                f.extra_attack_used = False

            if self.decks[self.active] and len(self.hands[self.active]) < MAX_HAND:
                self.hands[self.active].append(self.decks[self.active].pop())
            elif not self.decks[self.active]:
                self.hp[self.active] = 0

            # 回合開始（近似順序：PP 回復+抽牌後）：證據累積、
            # 策動待觸發、場上 start_of_turn/act、敵方 opp_start。
            a, o = self.active, 1 - self.active
            self.evidence_count[a] += 1
            pending, self.pending_act[a] = self.pending_act[a], []
            for act_card in pending:
                self.execute_compiled_branches(
                    act_card, trigger="act", owner=a)
            for f in list(self.boards[a]):
                if f.hp > 0:
                    self.execute_compiled_branches(
                        f.card_data, trigger="start_of_turn",
                        owner=a, self_follower=f)
                    self.execute_compiled_branches(
                        f.card_data, trigger="act", owner=a, self_follower=f)
            for f in list(self.boards[o]):
                if f.hp > 0:
                    self.execute_compiled_branches(
                        f.card_data, trigger="opp_start_of_turn",
                        owner=o, self_follower=f)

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
