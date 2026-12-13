import random
import re
import numpy as np
from config import (ACTION_SIZE, ITEM_DIM, GLOBAL_DIM, MAX_HAND, MAX_BOARD,
                    ROI_MAP, board_slot_boxes)
from module_1_database import CardDatabase
from token_stats import lookup_token
from mulligan import mulligan_replace_indices

# Step 17：咒術增幅機制判定快取。_effective_cost 在 legal mask /
# encode 熱路徑反覆呼叫，原本每次掃 effects_v2 branches。
# 以 id(card) 為鍵並保存 card 參照防 id 重用誤判；卡片
# effects_v2 視為靜態（compile 重跑會產生新 dict 物件）。
_SPELLBOOST_MECHANIC_CACHE: dict = {}
# Step22：靜態費用修正（cost_reduce_self/set_cost_self）掃描快取，
# 同上以 id(card) 為鍵並保存參照防重用。
_COST_STATIC_CACHE: dict = {}
# Step28C：encode 手牌特徵快取。db.card_to_feature_vector 本身
# 有快取，但每次呼叫仍建構 sorted(keywords)/flags/sorted(effects)
# 快取鍵（profile 為 encode 最大成本）。此處以 (id(db), id(card))
# 快取基準向量，保存 db/card 參照防 id 重用，並以
# (atk, hp, type, keywords, effects 內容, effects_v2 keywords
# 與四旗標) 指紋驗證（Step29 Gemini 審查 #1 補齊：原指紋只記
# effects/effects_v2 的 id，同 dict 原地修改會 stale）；
# cost 不入指紋，vec[0] 由 encode 以即時費用覆寫。
_HAND_FEATURE_CACHE: dict = {}
# Step28C：fanfare 指定目標過濾的靜態結構快取（branches 與
# targeted acts 不隨對局狀態變；條件滿足與否仍逐次評估）。
_FANFARE_FILTER_CACHE: dict = {}
_LEGACY_TARGET_OPP = frozenset({
    "destroy_opp_follower", "dmg_follower", "destroy_follower",
    "banish_follower", "bounce_follower", "transform_follower",
    "steal_follower", "buff_follower", "silence"})
# Step28A（Gemini #4）：heal 不列入——execute 中 heal target=""
# 是回復主戰者而非指定我方從者，列入會使無費用過濾的 heal
# 誤觸發「有未過濾指定效果」而丟棄同卡的費用約束。
_LEGACY_TARGET_MY = frozenset({
    "buff_ally", "gain_keyword", "copy_follower"})


class FastRNG:
    """Step36：輕量 PRNG 取代 env.rng 的 random.Random。

    盤點量測：clone 的 getstate/setstate（MT 約 625 int）佔
    clone 成本約 82%，而 env.rng 只用 sample/randrange/
    shuffle。改 SplitMix64 單一 int 狀態：clone 複製 int、
    determinized 語意不變（同狀態同序列、分支互不干擾）。
    介面相容既有呼叫與測試：seed/random/randrange/shuffle/
    sample/getstate/setstate/clone。隨機序列與 MT 不同，
    不依賴固定序列的測試不受影響；seed 決定性保留。
    """
    __slots__ = ("_state",)
    _MASK = (1 << 64) - 1

    def __init__(self, seed=None):
        self.seed(seed)

    def seed(self, seed=None):
        if seed is None:
            seed = random.getrandbits(64)
        # SplitMix 播種攪拌，避免相鄰 seed 序列相關
        x = (int(seed) + 0x9E3779B97F4A7C15) & self._MASK
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & self._MASK
        self._state = (x ^ (x >> 31)) & self._MASK or 0x2545F4914F6CDD1D

    def _next64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & self._MASK
        x = self._state
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & self._MASK
        return (x ^ (x >> 31)) & self._MASK

    def random(self) -> float:
        return (self._next64() >> 11) * (1.0 / (1 << 53))

    def randrange(self, n: int) -> int:
        if n <= 0:
            raise ValueError("randrange 參數須為正整數")
        # 拒絕取樣避免 modulo bias
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            x = self._next64()
            if x < limit:
                return x % n

    def shuffle(self, seq) -> None:
        for i in range(len(seq) - 1, 0, -1):
            j = self.randrange(i + 1)
            seq[i], seq[j] = seq[j], seq[i]

    def sample(self, population, k: int) -> list:
        pool = list(population)
        n = len(pool)
        if k < 0 or k > n:
            raise ValueError("sample 大小超出母體")
        for i in range(k):
            j = i + self.randrange(n - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]

    def getstate(self):
        return self._state

    def setstate(self, state):
        self._state = int(state) & self._MASK or 0x2545F4914F6CDD1D

    def clone(self) -> "FastRNG":
        other = FastRNG.__new__(FastRNG)
        other._state = self._state
        return other


class Follower:
    """場上從者實體：保存即時攻防、關鍵字狀態與卡片完整規則參照"""
    __slots__ = (
        "card_id", "name", "atk", "hp", "max_hp",
        "can_attack", "can_face", "ward", "bane", "drain",
        "immune_turn", "sevo_face", "card_data",
        # Step26A：潛行/威壓與進化狀態（特徵通道 9/10/11；
        # 戰鬥語意未改，僅追蹤與編碼，見回報）
        "ambush", "intimidate", "evolved", "super_evolved",
        # Step22 常駐限制/暫時效果（預設 False/空 = 舊行為）
        "untargetable", "immune_damage", "cannot_attack",
        "double_attack", "extra_attack_used",
        # Step70
        "barrier", "cannot_be_attacked",
        "cannot_be_destroyed_by_effects", "must_be_targeted",
        "temp_keywords", "temp_buffs",
        # Step71：是否已計入本場同名進場歷史（排除自身用）
        "entered_recorded",
        # Step72B：沉默（失去所有能力）與本回合進場（突進/疾馳
        # 被沉默或變身後重算攻擊權用）
        "silenced", "entered_this_turn", "temp_silence_state",
        "attacked_this_turn",  # Step74 攻擊刷新防護
        "cannot_evolve",  # Step75 不能進化
        # Step87：多次攻擊/無視守護/光紋/攻擊次數計數
        "attack_count", "attacks_used", "ignore_ward", "light_rune",
    )

    def __init__(self, card: dict, summon_sick: bool = True):
        self.card_id = card.get("id", "0")
        self.name = card.get("name", "從者")
        self.atk = int(card.get("atk", 1))
        self.hp = int(card.get("hp", 1))
        self.max_hp = self.hp
        self.card_data = card

        # Step72B：常駐關鍵字可能只在 effects_v2.keywords
        # （token/感知快照），與 card.keywords 合併判定，
        # 原版僅 barrier 看 v2，守護/疾馳等會遺失。
        kw = list(card.get("keywords", []) or [])
        for _k in (card.get("effects_v2") or {}).get(
                "keywords") or []:
            if _k not in kw:
                kw.append(_k)
        self.ward = "ward" in kw
        self.bane = "bane" in kw
        self.drain = "drain" in kw
        self.ambush = "ambush" in kw
        self.intimidate = "intimidate" in kw
        self.super_evolved = bool(card.get("super_evolved", False))
        # Step75：超進化者視為已進化（原不一致狀態可再進化）
        self.evolved = bool(card.get("evolved", False)) \
            or self.super_evolved
        self.cannot_evolve = bool(
            (card.get("effects_v2") or {}).get(
                "cannot_evolve", card.get("cannot_evolve", False)))
        self.sevo_face = int(card.get("effects", {}).get("sevo_face", 0))
        self.immune_turn = False
        v2 = card.get("effects_v2") or {}
        self.untargetable = bool(v2.get("untargetable", card.get("untargetable", False)))
        self.immune_damage = bool(v2.get("immune_damage", card.get("immune_damage", False)))
        self.cannot_attack = bool(v2.get("cannot_attack", card.get("cannot_attack", False)))
        self.double_attack = bool(v2.get("double_attack", card.get("double_attack", False)))
        self.barrier = "barrier" in kw or "barrier" in (v2.get("keywords") or [])
        self.cannot_be_attacked = bool(v2.get(
            "cannot_be_attacked", card.get("cannot_be_attacked", False)))
        self.cannot_be_destroyed_by_effects = bool(v2.get(
            "cannot_be_destroyed_by_effects",
            card.get("cannot_be_destroyed_by_effects", False)))
        self.must_be_targeted = bool(v2.get(
            "must_be_targeted", card.get("must_be_targeted", False)))
        self.extra_attack_used = False
        self.silenced = bool(card.get("silenced", False))
        self.temp_silence_state = None
        self.entered_this_turn = bool(summon_sick)
        self.temp_keywords = []
        self.temp_buffs = []
        self.entered_recorded = False
        self.attacked_this_turn = False
        # Step87
        self.attack_count = max(1, int(
            v2.get("attack_count", card.get("attack_count", 1)) or 1))
        if self.double_attack and self.attack_count < 2:
            self.attack_count = 2
        self.attacks_used = 0
        self.ignore_ward = bool(v2.get(
            "ignore_ward", card.get("ignore_ward", False)))
        self.light_rune = bool(v2.get("light_rune")
                               or "light_rune" in kw)
        if self.silenced:
            self.ignore_ward = False
            self.light_rune = False
            self.attack_count = 1

        if "storm" in kw and not self.silenced:
            self.can_attack, self.can_face = True, True
        elif "rush" in kw and not self.silenced:
            self.can_attack, self.can_face = True, False
        else:
            self.can_attack = not summon_sick
            self.can_face = not summon_sick
        if self.silenced:
            self.ward = self.bane = self.drain = False
            self.ambush = self.intimidate = self.barrier = False
            self.untargetable = self.immune_damage = False
            self.cannot_attack = self.double_attack = False
            self.cannot_be_attacked = False
            self.cannot_be_destroyed_by_effects = False
            self.must_be_targeted = False
            self.sevo_face = 0

    def apply_keyword(self, kw: str, duration: str = ""):
        if duration == "until_end_of_turn":
            self.temp_keywords.append(kw)
        if kw == "storm":
            if not getattr(self, "attacked_this_turn", False):
                self.can_attack = True
                self.can_face = True
        elif kw == "rush":
            if not getattr(self, "attacked_this_turn", False):
                self.can_attack = True
        elif kw == "ward":
            self.ward = True
        elif kw == "bane":
            self.bane = True
        elif kw == "drain":
            self.drain = True
        elif kw == "ambush":
            self.ambush = True
        elif kw == "intimidate":
            self.intimidate = True
        elif kw == "barrier":
            self.barrier = True
        # Step72B：授予常駐型能力以偽關鍵字編碼（編譯器約定）
        elif kw == "cannot_be_attacked":
            self.cannot_be_attacked = True
        elif kw == "untargetable":
            self.untargetable = True
        elif kw == "immune_damage":
            self.immune_damage = True
        elif kw == "cannot_attack":
            self.cannot_attack = True
        elif kw == "cannot_be_destroyed_by_effects":
            self.cannot_be_destroyed_by_effects = True
        elif kw == "must_be_targeted":
            self.must_be_targeted = True
        elif kw == "double_attack":
            self.double_attack = True
            self.attack_count = max(
                2, getattr(self, "attack_count", 1))
        elif kw == "light_rune":
            self.light_rune = True
        elif kw == "ignore_ward":
            self.ignore_ward = True

    def remove_keyword(self, kw: str):
        """Step70 移除關鍵字（守護/必殺/吸血/潛行/威懾/障壁等）。"""
        if kw == "ward":
            self.ward = False
        elif kw == "bane":
            self.bane = False
        elif kw == "drain":
            self.drain = False
        elif kw == "ambush":
            self.ambush = False
        elif kw == "intimidate":
            self.intimidate = False
        elif kw == "barrier":
            self.barrier = False
        elif kw == "cannot_be_attacked":
            self.cannot_be_attacked = False
        elif kw == "untargetable":
            self.untargetable = False
        elif kw == "immune_damage":
            self.immune_damage = False
        elif kw == "cannot_attack":
            self.cannot_attack = False
        elif kw == "cannot_be_destroyed_by_effects":
            self.cannot_be_destroyed_by_effects = False
        elif kw == "must_be_targeted":
            self.must_be_targeted = False
        elif kw == "double_attack":
            self.double_attack = False
            if getattr(self, "attack_count", 1) == 2:
                self.attack_count = 1
        elif kw == "light_rune":
            self.light_rune = False
        elif kw == "ignore_ward":
            self.ignore_ward = False
        elif kw == "storm":
            self.can_face = False
            # Step72B：本回合進場且無突進時，失去疾馳即
            # 不能攻擊（原版仍可攻擊從者）。
            card = getattr(self, "card_data", None) or {}
            innate = set(card.get("keywords") or []) | set(
                (card.get("effects_v2") or {}).get(
                    "keywords") or [])
            if getattr(self, "entered_this_turn", False) \
                    and "rush" not in innate \
                    and "rush" not in getattr(
                        self, "temp_keywords", []):
                self.can_attack = False
        elif kw == "rush":
            # Step72B：本回合進場且無疾馳（can_face）時，
            # 失去突進即不能攻擊。
            if getattr(self, "entered_this_turn", False) \
                    and not self.can_face:
                self.can_attack = False
        self.temp_keywords = [k for k in getattr(
            self, "temp_keywords", []) if k != kw]

    def silence(self, duration: str = ""):
        """Step72B 沉默：失去所有能力（關鍵字/常駐旗標/效果分支）。

        攻防數值（含已獲得的 +/- 與進化加成）保留，與 WB
        「失去所有能力」一致；暫時增益的到期扣除仍保留
        temp_buffs。疾馳/突進消失後，攻擊權依是否本回合
        進場重算：本回合進場者不能攻擊，已在場者可正常
        攻擊（含主戰者）。cannot_attack 等限制一併解除。
        原 card_data 不改（返回手牌後恢復原卡能力）；
        silenced 旗標由 execute_compiled_branches 中央守衛
        阻擋其一切 trigger 分支。之後新獲得的關鍵字仍生效。
        """
        # Step72B：until_end_of_turn 沉默到期恢復（快照原狀態；
        # 已永久沉默者不快照，到期不誤恢復）。
        if duration != "until_end_of_turn":
            # Step74：永久沉默取消暫時沉默到期還原
            self.temp_silence_state = None
        if duration == "until_end_of_turn" and not self.silenced:
            self.temp_silence_state = {
                k: getattr(self, k) for k in (
                    "ward", "bane", "drain", "ambush", "intimidate",
                    "barrier", "untargetable", "immune_damage",
                    "cannot_attack", "double_attack",
                    "cannot_be_attacked",
                    "cannot_be_destroyed_by_effects",
                    "must_be_targeted", "sevo_face",
                    "can_attack", "can_face")}
            self.temp_silence_state["temp_keywords"] = list(
                self.temp_keywords)
        self.silenced = True
        self.ward = self.bane = self.drain = False
        self.ambush = self.intimidate = self.barrier = False
        self.untargetable = self.immune_damage = False
        self.cannot_attack = self.double_attack = False
        self.cannot_be_attacked = False
        self.cannot_be_destroyed_by_effects = False
        self.must_be_targeted = False
        self.sevo_face = 0
        self.ignore_ward = False
        self.light_rune = False
        self.attack_count = 1
        self.temp_keywords = []
        if getattr(self, "entered_this_turn", False):
            self.can_attack = False
            self.can_face = False
        elif self.can_attack:
            # 已在場且尚未攻擊：失去疾馳不影響正常攻擊權
            self.can_face = True

    def clone(self) -> "Follower":
        f = Follower.__new__(Follower)
        f.card_id, f.name = self.card_id, self.name
        f.atk, f.hp, f.max_hp = self.atk, self.hp, self.max_hp
        f.can_attack, f.can_face = self.can_attack, self.can_face
        f.ward, f.bane, f.drain = self.ward, self.bane, self.drain
        f.immune_turn, f.sevo_face = self.immune_turn, self.sevo_face
        f.card_data = self.card_data
        # Step28C：正常 Follower 直接欄位存取（免 13 次 getattr）；
        # 手刻缺欄位者 AttributeError 後走原 getattr 預設路徑。
        try:
            f.ambush = self.ambush
            f.intimidate = self.intimidate
            f.evolved = self.evolved
            f.super_evolved = self.super_evolved
            f.untargetable = self.untargetable
            f.immune_damage = self.immune_damage
            f.cannot_attack = self.cannot_attack
            f.double_attack = self.double_attack
            f.extra_attack_used = self.extra_attack_used
            f.temp_keywords = list(self.temp_keywords)
            f.temp_buffs = list(self.temp_buffs)
            f.barrier = self.barrier
            f.cannot_be_attacked = self.cannot_be_attacked
            f.cannot_be_destroyed_by_effects = \
                self.cannot_be_destroyed_by_effects
            f.must_be_targeted = self.must_be_targeted
            f.entered_recorded = self.entered_recorded
            f.silenced = self.silenced
            f.entered_this_turn = self.entered_this_turn
            f.attacked_this_turn = self.attacked_this_turn
            f.cannot_evolve = self.cannot_evolve
            f.attack_count = self.attack_count
            f.attacks_used = self.attacks_used
            f.ignore_ward = self.ignore_ward
            f.light_rune = self.light_rune
            f.temp_silence_state = (
                {**self.temp_silence_state,
                 "temp_keywords": list(
                     self.temp_silence_state.get(
                         "temp_keywords", []))}
                if self.temp_silence_state else None)
        except AttributeError:
            f.ambush = getattr(self, "ambush", False)
            f.intimidate = getattr(self, "intimidate", False)
            f.evolved = getattr(self, "evolved", False)
            f.super_evolved = getattr(self, "super_evolved", False)
            f.untargetable = getattr(self, "untargetable", False)
            f.immune_damage = getattr(self, "immune_damage", False)
            f.cannot_attack = getattr(self, "cannot_attack", False)
            f.double_attack = getattr(self, "double_attack", False)
            f.extra_attack_used = getattr(
                self, "extra_attack_used", False)
            f.temp_keywords = list(getattr(self, "temp_keywords", []))
            f.temp_buffs = list(getattr(self, "temp_buffs", []))
            f.barrier = getattr(self, "barrier", False)
            f.cannot_be_attacked = getattr(
                self, "cannot_be_attacked", False)
            f.cannot_be_destroyed_by_effects = getattr(
                self, "cannot_be_destroyed_by_effects", False)
            f.must_be_targeted = getattr(self, "must_be_targeted", False)
            f.entered_recorded = getattr(
                self, "entered_recorded", False)
            f.silenced = getattr(self, "silenced", False)
            f.entered_this_turn = getattr(
                self, "entered_this_turn", False)
            f.attacked_this_turn = getattr(
                self, "attacked_this_turn", False)
            f.cannot_evolve = getattr(
                self, "cannot_evolve", False)
            f.attack_count = getattr(self, "attack_count", 1)
            f.attacks_used = getattr(self, "attacks_used", 0)
            f.ignore_ward = getattr(self, "ignore_ward", False)
            f.light_rune = getattr(self, "light_rune", False)
            _tss = getattr(self, "temp_silence_state", None)
            f.temp_silence_state = (
                {**_tss, "temp_keywords": list(
                    _tss.get("temp_keywords", []))}
                if _tss else None)
        return f

    def remove_temp_effects(self):
        """回合結束移除 until_end_of_turn 增益/關鍵字（Step22）。

        Step28A（Gemini #2）：暫時 storm/rush 亦須到期（原版漏
        清，can_face/can_attack 永久殘留並污染特徵通道 4/5）；
        卡片本體常駐關鍵字不被暫時賦予的到期清除。暫時增益
        反向扣除，HP 可因此歸零由呼叫端 cleanup。
        """
        for atk, hp in getattr(self, "temp_buffs", []):
            self.atk = max(0, self.atk - atk)
            self.hp -= hp
            self.max_hp = max(1, self.max_hp - hp)
        self.temp_buffs = []
        card = getattr(self, "card_data", None) or {}
        innate = set() if getattr(self, "silenced", False) else \
            set(card.get("keywords") or [])
        if not getattr(self, "silenced", False):
            innate.update((card.get("effects_v2") or {}).get(
                "keywords") or [])
        for kw in getattr(self, "temp_keywords", []):
            if kw in innate:
                continue
            if kw == "storm":
                self.can_face = False
                if "rush" not in innate:
                    self.can_attack = False
            elif kw == "rush":
                if "storm" not in innate:
                    self.can_attack = False
            elif kw == "ward":
                self.ward = False
            elif kw == "bane":
                self.bane = False
            elif kw == "drain":
                self.drain = False
            elif kw == "ambush":
                self.ambush = False
            elif kw == "intimidate":
                self.intimidate = False
            elif kw == "barrier":
                self.barrier = False
            elif kw in ("cannot_be_attacked", "untargetable",
                        "immune_damage", "cannot_attack",
                        "cannot_be_destroyed_by_effects",
                        "must_be_targeted", "double_attack"):
                # 偽關鍵字暫時授予到期；卡片本體常駐旗標保留
                v2 = card.get("effects_v2") or {}
                if not (v2.get(kw) or card.get(kw)):
                    setattr(self, kw, False)
        self.temp_keywords = []
        # Step72B：暫時沉默到期恢復能力快照
        state = getattr(self, "temp_silence_state", None)
        if state:
            self.temp_silence_state = None
            self.silenced = False
            for k, v in state.items():
                if k == "temp_keywords":
                    # Step74：暫時關鍵字清單還原（原遺失變永久）
                    self.temp_keywords = list(v)
                elif k in ("can_attack", "can_face"):
                    setattr(self, k, bool(
                        v and not getattr(
                            self, "attacked_this_turn", False)))
                else:
                    # Step74：沉默期間新授予者不被快照覆寫
                    setattr(self, k, bool(v or getattr(self, k, False)))

    def write_feature_vector(self, vec: np.ndarray) -> None:
        """把特徵直接寫入既有列（Step 17：encode 熱路徑免配置）。

        vec 須為長度 ITEM_DIM 的零列（encode 的矩陣列），
        只寫非零維度，語意與 to_feature_vector 相同。
        佈局見 config Step26A 說明（形狀不變）：0 費用、
        9 潛行、10 威壓、11 進化序數、12 限制碼、
        13 受傷比例、14 免傷（immune_damage/immune_turn）。
        getattr 容錯手刻 Follower（舊測試/感知層逐欄賦值）。
        """
        # Step28C：直接欄位存取，缺欄位才逐欄 getattr 預設；
        # 最後 tuple 一次賦值（免 16 次 numpy 純量賦值），
        # 公式單一來源、數值與原版逐位相同（vec 為零列，
        # 通道 13 未受傷時寫 0.0 與原版留零相同）。
        try:
            ambush, intimidate = self.ambush, self.intimidate
            evolved, super_evolved = self.evolved, self.super_evolved
            double_ready = (self.double_attack
                            and not self.extra_attack_used)
            untargetable = self.untargetable
            cannot_attack = self.cannot_attack
            immune_damage = self.immune_damage
        except AttributeError:
            ambush = getattr(self, "ambush", False)
            intimidate = getattr(self, "intimidate", False)
            evolved = getattr(self, "evolved", False)
            super_evolved = getattr(self, "super_evolved", False)
            double_ready = (getattr(self, "double_attack", False)
                            and not getattr(
                                self, "extra_attack_used", False))
            untargetable = getattr(self, "untargetable", False)
            cannot_attack = getattr(self, "cannot_attack", False)
            immune_damage = getattr(self, "immune_damage", False)
        vec[:] = (
            min(10, max(0, int(
                (self.card_data or {}).get("cost", 0) or 0))) / 10.0,
            min(15, max(0, self.atk)) / 12.0,
            min(15, max(0, self.hp)) / 12.0,
            1.0,
            float(self.can_face),
            float(self.can_attack),
            float(self.ward),
            float(self.bane),
            float(self.drain),
            float(ambush),
            float(intimidate),
            (1.0 if super_evolved else 0.5 if evolved else 0.0),
            (4 * bool(untargetable) + 2 * bool(cannot_attack)
             + bool(double_ready)) / 7.0,
            (1.0 - max(0, self.hp) / self.max_hp
             if self.max_hp > 0 and self.hp < self.max_hp else 0.0),
            # Step70 障壁以免傷通道 0.5 表示（形狀不變）
            (1.0 if (self.immune_turn or immune_damage)
             else 0.5 if getattr(self, "barrier", False) else 0.0),
            min(5, max(0, self.sevo_face)) / 5.0,
        )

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
        # Step23 Gemini 修正欄位（Step25E 自 step23 移植）
        "pp_lock_next", "rally_this_turn",
        # Step70 信仰/護符計數/墓地身分/進化次數
        "faith_count", "amulet_count", "graveyard_cards",
        "evolve_count",
        # Step71：每方本場已進場卡名累計（離場仍保留）
        "entered_name_counts",
        # Step71：開局留換各方實際換掉張數（回放/診斷）
        "mulligan_replaced",
        # Step72B：護符實體（倒數/謝幕曲/回合觸發）與紋章
        # （主戰者常駐效果，不佔場上格、不計 amulet_count）。
        # amulet_entities[side]=[{"card":dict,"countdown":int|None}]
        # amulet_count 仍為計數真相（感知/手刻 env 可只有計數，
        # entities 為已知身分的子集）。
        "amulet_entities", "emblems",
        # Step75：本回合是否已耗點進化/超進化（合計上限1次）
        "evolved_this_turn",
        # Step28C：_ensure_state 已補齊旗標（熱路徑免逐欄 getattr）
        "_state_ready",
        # Step87：歷史/事件狀態
        "prev_attacked_leader", "attacked_leader_this_turn",
        "amulet_acted_this_turn", "evidence_acted_this_turn",
        "artifact_kinds_entered", "last_discarded_count",
        "once_per_turn_used", "_last_summoned", "_last_added_hand",
        "_in_hand_trigger", "_seq_state", "_ctx_card",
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
        # Step36：FastRNG 單 int 狀態，clone 不再複製 MT 狀態。
        self.rng = FastRNG(
            seed if seed is not None else random.getrandbits(64))
        self.max_hp_leader = [20, 20]
        # Step23: 先手開局即計證據 1，後手於其第一回合開始 +1，
        # 雙方依自己回合數對稱累積（原版後手永遠早一回合達成）。
        self.evidence_count = [1, 0]
        self.rally_count = [0, 0]
        self.rally_this_turn = [0, 0]
        self.fusion_count = [0, 0]
        self.pp_lock_next = [0, 0]
        self.faith_count = [0, 0]
        self.amulet_count = [0, 0]
        self.graveyard_cards = [[], []]
        self.evolve_count = [0, 0]
        self.evolved_this_turn = [False, False]
        self.entered_name_counts = [{}, {}]
        self.mulligan_replaced = [0, 0]
        self.amulet_entities = [[], []]
        self.emblems = [[], []]
        self.pending_act = [[], []]
        self._trigger_depth = 0
        # Step87
        self.prev_attacked_leader = [False, False]
        self.attacked_leader_this_turn = [False, False]
        self.amulet_acted_this_turn = [0, 0]
        self.evidence_acted_this_turn = [0, 0]
        self.artifact_kinds_entered = [[], []]
        self.last_discarded_count = [0, 0]
        self.once_per_turn_used = set()
        self._last_summoned = []
        self._last_added_hand = []
        self._in_hand_trigger = False
        self._seq_state = {}
        self._ctx_card = None
        self.decks = [list(deck0 or []), list(deck1 or [])]
        self.rng.shuffle(self.decks[0])
        self.rng.shuffle(self.decks[1])
        # Step71 開局留換：雙方先各抽 4 張，依 mulligan 策略
        # （費用曲線/引擎/稀有卡/先後手，與 live 建議同一套）
        # 決定保留/換掉；換掉的牌先置旁、抽等量替代牌後才
        # 洗回牌庫，故不會立刻抽回同一張實體牌。留換完成後
        # env 已是先攻第 1 回合，先攻再抽回合牌至 5 張；
        # 後攻維持 4 張，於自己第 1 回合開始抽至 5 張。
        self.hands = [
            [self.decks[0].pop()
             for _ in range(min(4, len(self.decks[0])))],
            [self.decks[1].pop()
             for _ in range(min(4, len(self.decks[1])))],
        ]
        self.mulligan_replaced = [
            len(self._perform_opening_mulligan(0)),
            len(self._perform_opening_mulligan(1)),
        ]
        if self.decks[0] and len(self.hands[0]) < MAX_HAND:
            self.hands[0].append(self.decks[0].pop())
        # Step74：起手牌奧義計數自開局起算
        self.hands = [[self._stamp_skybound(c, side)
                       for c in self.hands[side]]
                      for side in (0, 1)]
        self.boards: list[list[Follower]] = [[], []]
        self.done = False
        self.winner = -1
        self.last_illegal_action = None
        self.illegal_count = 0
        self._state_ready = True  # Step28C

    def _perform_opening_mulligan(self, side: int) -> list:
        """Step71 單方開局留換，回傳實際換掉的手牌 index。

        策略由 mulligan.mulligan_replace_indices 決定（先攻
        is_second=False、後攻 True）。替代牌先自剩餘牌庫抽，
        換掉的牌之後才洗回，避免立刻抽回同一張；替代牌放回
        原手牌位置，保留牌順序不變。牌庫不足以替代全部時
        只換可替代的數量（合成小牌組防呆；正常 40 張牌組
        剩餘 36 張必足夠）。
        """
        hand = self.hands[side]
        deck = self.decks[side]
        replace = mulligan_replace_indices(
            hand, hand + deck, is_second=(side == 1))
        replace = replace[:len(deck)]
        if not replace:
            return []
        replaced_cards = [hand[idx] for idx in replace]
        replacements = [deck.pop() for _ in replace]
        for idx, card in zip(replace, replacements):
            hand[idx] = card
        deck.extend(replaced_cards)
        self.rng.shuffle(deck)
        return replace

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
        # Step28C：__new__+setstate 跳過 Random() 的 seed()
        # （profile 約佔 clone 一半）；setstate 後序列與原版
        # Random()+setstate 逐值相同。無 src rng 時仍需播種。
        src_rng = getattr(self, "rng", None)
        if isinstance(src_rng, FastRNG):
            env.rng = src_rng.clone()  # Step36：複製單 int 狀態
        elif src_rng is not None:
            # 相容手刻 env 塞入的 random.Random
            env.rng = random.Random.__new__(random.Random)
            env.rng.setstate(src_rng.getstate())
        else:
            env.rng = FastRNG()
        env.max_hp_leader = list(getattr(self, "max_hp_leader", [20, 20]))
        env.evidence_count = list(getattr(self, "evidence_count", [0, 0]))
        env.rally_count = list(getattr(self, "rally_count", [0, 0]))
        env.fusion_count = list(getattr(self, "fusion_count", [0, 0]))
        env.pending_act = [list(x) for x in
                           getattr(self, "pending_act", [[], []])]
        env._trigger_depth = getattr(self, "_trigger_depth", 0)
        env.pp_lock_next = list(getattr(self, "pp_lock_next", [0, 0]))
        env.rally_this_turn = list(getattr(self, "rally_this_turn", [0, 0]))
        env.faith_count = list(getattr(self, "faith_count", [0, 0]))
        env.amulet_count = list(getattr(self, "amulet_count", [0, 0]))
        env.graveyard_cards = [list(x) for x in getattr(
            self, "graveyard_cards", [[], []])]
        env.evolve_count = list(getattr(self, "evolve_count", [0, 0]))
        env.evolved_this_turn = list(getattr(
            self, "evolved_this_turn", [False, False]))
        env.entered_name_counts = [
            dict(x) for x in getattr(
                self, "entered_name_counts", [{}, {}])]
        env.mulligan_replaced = list(getattr(
            self, "mulligan_replaced", [0, 0]))
        env.amulet_entities = [
            [dict(e) for e in side] for side in getattr(
                self, "amulet_entities", [[], []])]
        env.emblems = [list(x) for x in getattr(
            self, "emblems", [[], []])]
        # Step87（emblem dict 複製，倒數不與本體共享）
        env.emblems = [[dict(e) if isinstance(e, dict) else e
                        for e in side] for side in env.emblems]
        env.prev_attacked_leader = list(getattr(
            self, "prev_attacked_leader", [False, False]))
        env.attacked_leader_this_turn = list(getattr(
            self, "attacked_leader_this_turn", [False, False]))
        env.amulet_acted_this_turn = list(getattr(
            self, "amulet_acted_this_turn", [0, 0]))
        env.evidence_acted_this_turn = list(getattr(
            self, "evidence_acted_this_turn", [0, 0]))
        env.artifact_kinds_entered = [list(x) for x in getattr(
            self, "artifact_kinds_entered", [[], []])]
        env.last_discarded_count = list(getattr(
            self, "last_discarded_count", [0, 0]))
        env.once_per_turn_used = set(getattr(
            self, "once_per_turn_used", set()))
        env._last_summoned = []
        env._last_added_hand = []
        env._in_hand_trigger = False
        env._seq_state = dict(getattr(self, "_seq_state", {}))
        env._ctx_card = None
        # Step28C：clone 已逐欄補齊 Step22/23 欄位（缺欄位用
        # 預設），故標記 ready；唯 rng 為 None 的手刻 env 例外，
        # 交 _ensure_state 補播種（與原版行為相同）。
        env._state_ready = src_rng is not None
        return env

    def _ensure_state(self):
        """手刻 env（__new__ 後逐欄位賦值）補 Step22/23 欄位預設。

        逐欄位補缺（Step25E）：已有值（含感知層先寫入的計數器）
        不覆寫；evidence 預設 [0, 0] 為中局未知近似，開局對稱
        [1, 0] 僅由 __init__ 設定。
        Step28C：_state_ready 旗標快速路徑（__init__/clone/
        首次補齊後設定）；手刻 env 無旗標走原逐欄補缺。
        """
        if getattr(self, "_state_ready", False):
            return
        if getattr(self, "rng", None) is None:
            self.rng = FastRNG(random.getrandbits(64))
        for attr, default in (
                ("max_hp_leader", [20, 20]),
                ("evidence_count", [0, 0]),
                ("rally_count", [0, 0]),
                ("rally_this_turn", [0, 0]),
                ("fusion_count", [0, 0]),
                ("pp_lock_next", [0, 0]),
                ("pending_act", [[], []]),
                ("faith_count", [0, 0]),
                ("amulet_count", [0, 0]),
                ("graveyard_cards", [[], []]),
                ("evolve_count", [0, 0]),
                ("evolved_this_turn", [False, False]),
                ("entered_name_counts", [{}, {}]),
                ("mulligan_replaced", [0, 0]),
                ("amulet_entities", [[], []]),
                ("emblems", [[], []]),
                ("prev_attacked_leader", [False, False]),
                ("attacked_leader_this_turn", [False, False]),
                ("amulet_acted_this_turn", [0, 0]),
                ("evidence_acted_this_turn", [0, 0]),
                ("artifact_kinds_entered", [[], []]),
                ("last_discarded_count", [0, 0]),
                ("once_per_turn_used", set()),
                ("_last_summoned", []),
                ("_last_added_hand", []),
                ("_in_hand_trigger", False),
                ("_seq_state", {}),
                ("_ctx_card", None),
                ("_trigger_depth", 0)):
            if getattr(self, attr, None) is None:
                setattr(self, attr, default)
        self._state_ready = True  # Step28C

    def _metric(self, name: str, p: int, card: dict = None,
                self_follower: Follower | None = None,
                condition_name: str = "") -> int:
        """通用門檻/變量數值的量測值（Step22）。未知名稱回 0。

        Step28C：原版每次建構 23 鍵 dict 並全量求值（含 ward
        掃描）；改為僅計算被問的指標，名稱/數值與原表逐一相同。
        """
        self._ensure_state()
        opp = 1 - p
        if name == "my_hp":
            return int(self.hp[p])
        if name == "opp_hp":
            return int(self.hp[opp])
        if name in ("my_hand", "my_hand_count"):
            return len(self.hands[p])
        if name in ("opp_hand", "opp_hand_count"):
            return len(self.hands[opp])
        if name in ("my_board", "my_board_count"):
            return len(self.boards[p])
        if name in ("opp_board", "opp_board_count"):
            return len(self.boards[opp])
        if name == "all_board_count":
            return len(self.boards[p]) + len(self.boards[opp])
        if name == "my_graveyard":
            return int(self.graveyard[p])
        if name == "opp_graveyard":
            return int(self.graveyard[opp])
        if name == "earth_sigils":
            return int(self.earth_sigils[p])
        if name == "combo_count":
            return int(self.combo_count[p])
        if name == "evidence_count":
            return int(self.evidence_count[p])
        if name == "rally_count":
            return int(self.rally_count[p])
        if name == "rally_this_turn":
            return int(getattr(self, "rally_this_turn", [0, 0])[p])
        if name == "fusion_count":
            return int(self.fusion_count[p])
        if name == "max_pp":
            return int(self.max_pp[p])
        if name == "turn":
            return int(self.turn)
        if name == "opp_ward":
            return int(any(f.ward for f in self.boards[opp]))
        if name == "my_ward":
            return int(any(f.ward for f in self.boards[p]))
        if name == "my_other_same_name_entered_count":
            # Step71：本場自己已進場的其他同名卡累計。進場時
            # 先記錄自身再判定，故已記錄且同名者扣回 1；
            # 手牌靜態評估（self_follower=None）不扣。
            wanted = (condition_name
                      or getattr(self_follower, "name", "")
                      or (card or {}).get("name", ""))
            counts = getattr(self, "entered_name_counts", [{}, {}])[p]
            total = int(counts.get(wanted, 0)) if wanted else 0
            if (self_follower is not None
                    and getattr(self_follower, "entered_recorded", False)
                    and self_follower.name == wanted):
                total -= 1
            return max(0, total)
        if name == "my_other_board":
            return sum(1 for f in self.boards[p]
                       if f is not self_follower)
        if name in ("my_amulet_count", "amulet_count"):
            return int(getattr(self, "amulet_count", [0, 0])[p]) \
                + int(self.earth_sigils[p])
        if name == "opp_amulet_count":
            return int(getattr(self, "amulet_count", [0, 0])[opp]) \
                + int(self.earth_sigils[opp])
        if name == "faith_count":
            return int(getattr(self, "faith_count", [0, 0])[p])
        if name == "skybound_count":
            # Step74：有進手戳記者以進手時點差分計數；
            # 無戳記（live 快照/手刻 env）退回全域近似。
            current = int(self.turn) + int(
                getattr(self, "evolve_count", [0, 0])[p])
            base = (card or {}).get("_skybound_base")
            if base is not None:
                return max(0, current - int(base))
            return current
        if name == "my_hand_spell":
            return sum(1 for c in self.hands[p]
                       if c.get("type") == "spell")
        if name == "my_hand_follower":
            return sum(1 for c in self.hands[p]
                       if c.get("type") == "follower")
        if name == "my_deck":
            return len(self.decks[p])
        if name == "opp_deck":
            return len(self.decks[opp])
        if name == "self_evolved":
            return int(bool(self_follower is not None
                            and getattr(self_follower, "evolved", False)))
        if name == "self_super_evolved":
            return int(bool(self_follower is not None and getattr(
                self_follower, "super_evolved", False)))
        if name == "my_super_evolved_on_board":
            return sum(1 for f in self.boards[p]
                       if getattr(f, "super_evolved", False))
        if name == "hp_missing":
            return max(0, self.max_hp_leader[p] - self.hp[p])
        # --- Step87 metrics ---
        if name == "spellboost_count":
            return int((card or {}).get("spellboost_count", 0))
        if name == "self_atk":
            if self_follower is not None:
                return int(self_follower.atk)
            return int((card or {}).get("atk", 0) or 0)
        if name == "self_hp":
            if self_follower is not None:
                return int(self_follower.hp)
            return int((card or {}).get("hp", 0) or 0)
        if name == "self_cost":
            return self._effective_cost(card) if card else 0
        if name == "artifact_kinds_entered":
            return len(getattr(
                self, "artifact_kinds_entered", [[], []])[p])
        if name == "prev_turn_attacked_leader":
            return int(getattr(
                self, "prev_attacked_leader", [False, False])[p])
        if name == "my_evolved_board_count":
            return sum(1 for f in self.boards[p]
                       if getattr(f, "evolved", False))
        if name in ("my_board_cost_ge5_count",
                    "my_board_original_cost_ge5_count"):
            return sum(1 for f in self.boards[p]
                       if self._follower_cost(f) >= 5)
        if name == "evidence_acted_this_turn":
            return int(getattr(
                self, "evidence_acted_this_turn", [0, 0])[p])
        if name == "amulet_acted_this_turn":
            return int(getattr(
                self, "amulet_acted_this_turn", [0, 0])[p])
        if name == "last_discarded_count":
            return int(getattr(
                self, "last_discarded_count", [0, 0])[p])
        if name == "opp_hp_missing":
            return max(0, self.max_hp_leader[opp] - self.hp[opp])
        if name == "combo_plus_one":
            return int(self.combo_count[p]) + 1
        if name == "fused_count":
            return int((card or {}).get("fused_count", 0))
        if name == "my_last_words_board_count":
            return sum(1 for f in self.boards[p]
                       if any(br.get("trigger") == "last_words"
                              for br in (f.card_data.get("effects_v2")
                                         or {}).get("branches", [])))
        if name == "my_other_board_same_cost_as_context":
            ctx = getattr(self, "_ctx_card", None)
            if not ctx:
                return 0
            want = int(ctx.get("cost", 0) or 0)
            n = sum(1 for f in self.boards[p]
                    if self._follower_cost(f) == want)
            n += sum(1 for e in self.amulet_entities[p]
                     if int(e["card"].get("cost", 0) or 0) == want
                     and e["card"] is not card)
            return n
        if name == "my_emblem_count":
            return len(getattr(self, "emblems", [[], []])[p])
        # Step70：自己場上「其他」原始消費為 N 的卡片數。
        # card_data.cost 是印刷/原始費用，減費另存 cost_reduction
        # 等欄位，不影響此計數；self_follower 以身分排除，
        # 避免探鼠把自己也算進「其他」而誤觸 +2/+1。
        for prefix, side, exclude_self in (
                ("my_other_board_original_cost_", p, True),
                ("my_board_original_cost_", p, False),
                ("opp_board_original_cost_", opp, False)):
            suffix = "_count"
            if name.startswith(prefix) and name.endswith(suffix):
                cost_text = name[len(prefix):-len(suffix)]
                if cost_text.isdigit():
                    wanted_cost = int(cost_text)
                    return sum(
                        1 for f in self.boards[side]
                        if (not exclude_self or f is not self_follower)
                        and self._follower_cost(f) == wanted_cost)
        for prefix, side in (("my_board_original_cost_ge", p),
                             ("opp_board_original_cost_ge", opp)):
            if name.startswith(prefix) and name.endswith("_count"):
                t = name[len(prefix):-6]
                if t.isdigit():
                    return sum(1 for f in self.boards[side]
                               if self._follower_cost(f) >= int(t))
        return 0

    def _condition_met(self, br: dict, p: int, card: dict,
                       self_follower: Follower | None = None) -> bool:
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
        if ctype == "enhance":
            # 爆能強化：剩餘 PP 須付得起與印刷費用的差額
            diff = thresh - int(card.get("cost", 0) or 0)
            return diff <= 0 or self.cur_pp[p] >= diff
        if ctype == "faith":
            return getattr(self, "faith_count", [0, 0])[p] >= thresh
        if ctype == "skybound":
            return self._metric("skybound_count", p, card) >= thresh
        if ctype == "threshold":
            val = self._metric(
                br.get("condition_metric", ""), p, card,
                self_follower=self_follower,
                condition_name=br.get("condition_card_name", ""))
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
        # Step74：靜態減費只認 fanfare（手牌常駐）分支；
        # last_words 等觸發內的 cost_reduce_self 不得在
        # 手牌階段就生效。choose 群組只取第一選項避免疊加。
        result = []
        _seen_choose = set()
        for br in v2.get("branches", []):
            if br.get("trigger") not in ("fanfare", None, ""):
                continue
            group = int(br.get("choose_group", 0))
            if group > 0:
                if group in _seen_choose:
                    continue
                _seen_choose.add(group)
            for act in br.get("actions", []):
                if act.get("action_type") in ("cost_reduce_self",
                                              "set_cost_self"):
                    result.append((br, act))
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
        # Step28C：靜態動作只查一次快取（原版查兩次）；無靜態
        # 動作且無增幅/減費欄位時快速回傳（多數卡片路徑）。
        # 順序語意不變：set_cost 先行、再增幅/減費、最後靜態減費。
        _hit = _COST_STATIC_CACHE.get(id(card))
        static = (_hit[1] if _hit is not None and _hit[0] is card
                  else self._cost_static_actions(card))
        sb_count = int(card.get("spellboost_count", 0))
        reduction = int(card.get("cost_reduction", 0))
        # Step25B 本回合減費（cost_reduction_temp，回合結束到期還原；
        # next_turn 減費在持有者回合開始轉入 temp，見 step 158）。
        reduction += int(card.get("cost_reduction_temp", 0))
        if not static and sb_count <= 0 and not reduction:
            return max(0, cost)
        # Step23: set_cost 先行，再扣增幅/減費（原覆寫使減費失效）
        for br, act in static:
            if act["action_type"] == "set_cost_self" and \
                    self._condition_met(br, self.active, card):
                cost = int(act.get("value", 0))
        if sb_count > 0 and self._has_spellboost_mechanic(card):
            cost -= sb_count
        cost -= reduction
        for br, act in static:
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

    @staticmethod
    def _cost_filter_ok(act: dict, cost: int) -> bool:
        """filter_cost（等於）/min/max 費用過濾（Step26B）。

        三欄位皆 -1/缺欄位 = 不過濾（舊資料行為不變）；多欄位
        同時存在時全部須滿足（如檢索費用範圍 min+max）。
        cost 為印刷費用，不含手牌減費/增幅修正。
        """
        exact = SVHeadlessEnv._filter_int(act.get("filter_cost"))
        if exact >= 0 and cost != exact:
            return False
        lo = SVHeadlessEnv._filter_int(act.get("filter_cost_min"))
        hi = SVHeadlessEnv._filter_int(act.get("filter_cost_max"))
        if lo >= 0 and hi >= 0 and lo > hi:
            lo, hi = hi, lo  # Step28A：反序範圍正規化，不全擋
        if lo >= 0 and cost < lo:
            return False
        if hi >= 0 and cost > hi:
            return False
        return True

    @staticmethod
    def _filter_int(value) -> int:
        """filter_cost 欄位安全解析（Step28A 自查）：None/字串/
        bool 等舊資料或 LLM 輸出不使 mask 崩潰，無法解析視為
        不過濾（-1），與缺欄位行為一致。"""
        if isinstance(value, bool) or value is None:
            return -1
        try:
            return int(value)
        except (TypeError, ValueError):
            return -1

    @staticmethod
    def _follower_cost(f) -> int:
        """場上從者印刷費用（Step28A Gemini #1 部分）：card_data
        缺失/None（手刻 Follower）回 0，不使 mask/resolve 崩潰。"""
        card = getattr(f, "card_data", None) or {}
        try:
            return int(card.get("cost", 0) or 0)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _has_cost_filter(act: dict) -> bool:
        return any(SVHeadlessEnv._filter_int(act.get(k)) >= 0
                   for k in ("filter_cost", "filter_cost_min",
                             "filter_cost_max", "filter_atk_min",
                             "filter_atk_max", "filter_hp_min",
                             "filter_hp_max", "filter_class_id")) \
            or bool(act.get("filter_name") or act.get("filter_trait")
                    or act.get("filter_keyword")
                    or act.get("filter_other")
                    or SVHeadlessEnv._filter_int(
                        act.get("filter_evolved")) >= 0)

    @staticmethod
    def _stat_filter_ok(act: dict, follower) -> bool:
        """Step70 攻擊力/生命值過濾（當前值）。"""
        for key, val, is_min in (
                ("filter_atk_min", follower.atk, True),
                ("filter_atk_max", follower.atk, False),
                ("filter_hp_min", follower.hp, True),
                ("filter_hp_max", follower.hp, False)):
            bound = SVHeadlessEnv._filter_int(act.get(key))
            if bound >= 0 and (val < bound if is_min else val > bound):
                return False
        return True

    @staticmethod
    def _class_filter_ok(act: dict, follower) -> bool:
        """Step72B 職業過濾（mask 與 resolve 共用判定）。"""
        want = SVHeadlessEnv._filter_int(act.get("filter_class_id"))
        if want < 0:
            return True
        card = getattr(follower, "card_data", None) or {}
        have = card.get("class_id", card.get(
            "clan", card.get("class", card.get("raw_class"))))
        try:
            return int(have) == want
        except (TypeError, ValueError):
            return False

    # --- Step87 trait/filter ---
    _TRAIT_TRIBES = {
        "創造物": {14}, "巨像": {12}, "士兵": {2}, "死者": {6},
        "人偶": {15}, "證據": {21}, "妖精": {5}, "馬納歷亞": {11},
        "土之印": {8}, "海洋": {17}, "財寶": {18},
    }
    _TRAIT_CLASS = {
        "夜魔": 5, "皇家護衛": 2, "精靈": 1, "巫師": 3,
        "龍族": 4, "主教": 6, "超越者": 7,
    }

    @classmethod
    def _trait_ok(cls, card, trait) -> bool:
        if not trait:
            return True
        card = card or {}
        name = str(card.get("name") or "")
        if trait in name:
            return True
        tribes = set(card.get("tribes") or [])
        if tribes & cls._TRAIT_TRIBES.get(trait, set()):
            return True
        want_class = cls._TRAIT_CLASS.get(trait)
        if want_class is not None:
            have = card.get("class_id", card.get(
                "clan", card.get("class", card.get("raw_class"))))
            try:
                return int(have) == want_class
            except (TypeError, ValueError):
                return False
        if trait == "獵境者":
            return "獵境" in name
        if trait == "證據":
            return name == "神域的物證"
        return False

    @classmethod
    def _card_filter_ok(cls, act, card) -> bool:
        """Step87 手牌/牌堆卡 filter（名稱/特徵/類型/費用/職業/融合）。"""
        card = card or {}
        if act.get("filter_type") and card.get("type") != act["filter_type"]:
            # 證據護符等 type 可能為 amulet；filter amulet 亦接受證據特徵
            if not (act["filter_type"] == "amulet"
                    and cls._trait_ok(card, "證據")):
                return False
        if act.get("filter_name") and act["filter_name"] not in str(
                card.get("name") or ""):
            return False
        if act.get("filter_trait") and not cls._trait_ok(
                card, act["filter_trait"]):
            return False
        if not cls._cost_filter_ok(
                act, int(card.get("cost", 0) or 0)):
            return False
        want_class = cls._filter_int(act.get("filter_class_id"))
        if want_class >= 0:
            have = card.get("class_id", card.get(
                "clan", card.get("class", card.get("raw_class"))))
            try:
                if int(have) != want_class:
                    return False
            except (TypeError, ValueError):
                return False
        if act.get("filter_fusion"):
            v2 = card.get("effects_v2") or {}
            if not (v2.get("fusion_target")
                    or card.get("fusion_target")
                    or any(br.get("trigger") == "hand_fusion"
                           for br in v2.get("branches", []))):
                return False
        return True

    def _fanfare_target_filters(self, card: dict, tgt_mode: str):
        """出牌指定目標的費用過濾約束（Step26B，供 legal mask）。

        回傳 (constraints, has_untargeted_alternative)：
        - constraints=None：無費用約束（無 fanfare 指定動作、
          有未過濾的指定動作、或約束 branch 條件未滿足），
          mask 維持舊行為不過濾，避免誤擋可打牌（Step24 教訓）。
        - constraints=[act, ...]：目標須滿足任一 act 的費用
          過濾（多效果共用一個指定編碼的近似：不滿足者由
          _resolve_targets 安全跳過，不會誤作用於超費目標）。
        - has_untargeted_alternative：choose-one 有不需指定
          目標的選項，mask 另開放無目標打出。
        條件未滿足的 branch 不產生約束（效果不會執行）。
        """
        want = {"opp_follower": "chosen_opp_follower",
                "my_follower": "chosen_my_follower"}.get(tgt_mode)
        if want is None:
            return None, False
        # Step28C：靜態結構（fanfare branches + 各 branch 的
        # targeted acts + choose_group）以 (id(card), tgt_mode)
        # 快取並保存 card 參照防 id 重用；legacy 集合改模組常數
        # （原版每次呼叫重建兩集合並重掃 branches）。條件滿足
        # 與否仍逐次以當下狀態評估，語意不變。
        cache_key = (id(card), tgt_mode)
        hit = _FANFARE_FILTER_CACHE.get(cache_key)
        if hit is not None and hit[0] is card:
            branch_data = hit[1]
        else:
            # target 空字串的舊資料：依 action_type 預設指定方向
            legacy = (_LEGACY_TARGET_OPP
                      if tgt_mode == "opp_follower"
                      else _LEGACY_TARGET_MY)
            v2 = card.get("effects_v2") or {}
            branch_data = [
                (br,
                 [a for a in br.get("actions", [])
                  if a.get("target") == want
                  or (not a.get("target")
                      and a.get("action_type") in legacy)],
                 int(br.get("choose_group", 0)))
                for br in v2.get("branches", [])
                if br.get("trigger") == "fanfare"]
            if len(_FANFARE_FILTER_CACHE) >= 8192:
                _FANFARE_FILTER_CACHE.clear()
            _FANFARE_FILTER_CACHE[cache_key] = (card, branch_data)
        if not branch_data:
            return None, False

        constraints, saw_targeted, untargeted_alt = [], False, False
        for br, acts, group in branch_data:
            # Step28A 自查：choose 無目標選項須條件滿足才算
            # alternative（原版條件未滿足亦開放無目標打出，
            # 法術可繞過指定目標限制）。
            if not self._condition_met(br, self.active, card):
                continue
            if group > 0 and not acts:
                untargeted_alt = True
            if not acts:
                continue
            saw_targeted = True
            for a in acts:
                if not self._has_cost_filter(a):
                    return None, untargeted_alt  # 有未過濾指定效果
                constraints.append(a)
        if not saw_targeted or not constraints:
            return None, untargeted_alt
        return constraints, untargeted_alt

    @staticmethod
    def _is_emblem_card(card: dict) -> bool:
        """Step72B 紋章判定：effects_v2/card 的 is_emblem 旗標。

        紋章是主戰者常駐效果，不佔場上格、不計護符數；
        未標旗標的「獲得紋章」分支若編譯器以 unsupported
        抑制，sim 不執行（安全抑制，不臆測紋章內容）。
        """
        v2 = card.get("effects_v2") or {}
        return bool(v2.get("is_emblem") or card.get("is_emblem"))

    @staticmethod
    def _card_countdown(card: dict):
        """Step72B 倒數護符倒數值：欄位優先，卡文【倒數_N】次之。

        回傳 int 或 None（非倒數護符）。欄位名容忍
        countdown / countdown_value（card 與 effects_v2）。
        """
        v2 = card.get("effects_v2") or {}
        for src in (v2, card):
            for key in ("countdown", "countdown_value"):
                val = src.get(key)
                if val is not None:
                    try:
                        val = int(val)
                    except (TypeError, ValueError):
                        continue
                    if val >= 0:
                        return val
        text = str(card.get("skill_text")
                   or card.get("raw_text") or "")
        m = re.search(r"倒數[_\s：:]*(\d+)", text)
        return int(m.group(1)) if m else None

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
            # Step 24: 護符同樣佔場上格，滿場不可打出（舊版僅
            # 擋從者，護符會被建議打出後 step 失敗）。
            if card.get("type") in ("follower", "amulet") \
                    and self._board_full(p) \
                    and not self._is_emblem_card(card):
                continue
            tgt_mode = card.get("target", "none")
            if tgt_mode in ("opp_follower", "my_follower"):
                # Step22/23: 不能被指定者排除於指定目標外
                # （隨機/全體不受影響）。Step26B：fanfare 指定
                # 效果帶 filter_cost/min/max 時，超費/低費目標
                # 不可選；無合法目標時法術不可打、從者/護符
                # 本體以無目標進場、choose-one 有無目標選項
                # 時開放無目標打出。
                tgt_board = opp_board if tgt_mode == "opp_follower" \
                    else board
                offset = 2 if tgt_mode == "opp_follower" else 8
                constraints, untargeted_alt = \
                    self._fanfare_target_filters(card, tgt_mode)
                _must = [j for j, f in enumerate(tgt_board)
                         if getattr(f, "must_be_targeted", False)
                         and not getattr(f, "untargetable", False)] \
                    if tgt_mode == "opp_follower" else []
                targetable = [
                    j for j, f in enumerate(tgt_board)
                    if not getattr(f, "untargetable", False)
                    and (not _must or j in _must)
                    and (constraints is None or any(
                        self._cost_filter_ok(
                            a, self._follower_cost(f))
                        and self._stat_filter_ok(a, f)
                        and self._class_filter_ok(a, f)
                        and (not a.get("filter_name")
                             or a["filter_name"] in f.name)
                        and (not a.get("filter_trait")
                             or self._trait_ok(f.card_data,
                                               a["filter_trait"]))
                        and (self._filter_int(
                                a.get("filter_evolved")) < 0
                             or bool(getattr(f, "evolved", False))
                             == bool(self._filter_int(
                                 a.get("filter_evolved"))))
                        and (not a.get("filter_keyword")
                             or a["filter_keyword"] != "ward"
                             or getattr(f, "ward", False))
                        for a in constraints))]
                for j in targetable:
                    mask[i * 13 + (offset + j)] = 1.0
                if untargeted_alt or (not targetable and card.get(
                        "type") in ("follower", "amulet")):
                    mask[i * 13 + 0] = 1.0
            else:
                # "none" 與未知/新版 target_mode 一律可無目標打出：
                # 舊版未知值直接無任何合法動作，1 費可打牌會被
                # mask 誤擋、規劃只剩結束回合（Step 24 實機）。
                mask[i * 13 + 0] = 1.0

        can_evo = (p == 0 and self.turn >= 5) or (p == 1 and self.turn >= 4)
        can_sevo = (p == 0 and self.turn >= 7) or (p == 1 and self.turn >= 6)
        # Step75 官方規則：耗點進化/超進化每回合合計上限1次，
        # 同回合不可進化+超進化（原無上限，可單回合傾瀉
        # 2EP+2SEP）；超進化只能對未進化者（原已進化再超
        # 進化疊加+5/+5）；不能進化/hp<=0 者不可進化。
        _evo_used = bool(getattr(
            self, "evolved_this_turn", [False, False])[p])
        for i in range(len(board)):
            _f = board[i]
            _ok = (not _evo_used and _f.hp > 0
                   and not getattr(_f, "evolved", False)
                   and not getattr(_f, "cannot_evolve", False))
            if can_evo and self.ep[p] > 0 and _ok:
                mask[117 + i] = 1.0
            if can_sevo and self.sep[p] > 0 and _ok:
                mask[122 + i] = 1.0

        def _attackable(t):
            return not (getattr(t, "cannot_be_attacked", False)
                        or getattr(t, "intimidate", False)
                        or getattr(t, "ambush", False))
        has_ward = any(f.ward and _attackable(f) for f in opp_board)
        for i, f in enumerate(board):
            if not f.can_attack or f.atk <= 0 or \
                    getattr(f, "cannot_attack", False):
                continue
            _ignore = getattr(f, "ignore_ward", False)
            if (not has_ward or _ignore) and f.can_face:
                mask[127 + i * 6 + 0] = 1.0
            for j, target in enumerate(opp_board):
                if not _attackable(target):
                    continue
                if has_ward and not target.ward and not _ignore:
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
            self._ensure_state()
            self.graveyard_cards[side].append(f.card_data)
            self.execute_compiled_branches(
                f.card_data, trigger="last_words", owner=side,
                self_follower=f)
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
                    self._ensure_state()
                    for entity in list(self.amulet_entities[side]):
                        self.execute_compiled_branches(
                            entity["card"],
                            trigger="ally_follower_destroyed",
                            owner=side)
                    for emblem in list(self.emblems[side]):
                        self.execute_compiled_branches(
                            emblem,
                            trigger="ally_follower_destroyed",
                            owner=side)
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
        # Step87 手牌中魔力增幅觸發（減費/X 成長由分支表達）
        for _ in range(amount):
            self._fire_hand_triggers(player, "hand_spellboost")

    def _resolve_targets(self, act, p, t_idx, chosen_opp, chosen_my,
                         self_follower, context_follower, default_target):
        """action target → [(side, Follower)]（Step22）。

        target 空字串 = 舊 cards.json：嚴格依出牌 t_idx（無指定即
        no-op，Step21 行為不變）。明確 chosen_* 而無指定索引時
        （進化/攻擊/回合觸發）以最佳目標近似玩家選擇；random_*
        用 env.rng 不放回抽選（determinized）；all_* 全體。
        Step26B：filter_cost/min/max 過濾所有目標型態（指定/
        隨機/全體/任一/自身/攻擊者，印刷費用）；指定到不合
        費用者回空（效果安全跳過、不改選他人），legal mask
        同步過濾出牌指定槽位。
        """
        opp = 1 - p
        target = act.get("target", "") or default_target
        strict = not act.get("target", "")
        count = max(1, int(act.get("target_count", 1)))

        def eligible(f):
            if not (self._cost_filter_ok(act, self._follower_cost(f))
                    and self._stat_filter_ok(act, f)):
                return False
            if not self._class_filter_ok(act, f):
                return False
            # Step87 名稱/特徵/關鍵字/進化/其他過濾
            if act.get("filter_other") and f is self_follower:
                return False
            if act.get("filter_name") and act["filter_name"] not in str(
                    getattr(f, "name", "")):
                return False
            if act.get("filter_trait") and not self._trait_ok(
                    getattr(f, "card_data", None) or {"name": f.name},
                    act["filter_trait"]):
                return False
            if act.get("filter_exclude_trait") and self._trait_ok(
                    getattr(f, "card_data", None) or {"name": f.name},
                    act["filter_exclude_trait"]):
                return False
            fe = self._filter_int(act.get("filter_evolved"))
            if fe >= 0 and bool(getattr(f, "evolved", False)) != bool(fe):
                return False
            fk = act.get("filter_keyword")
            if fk:
                have = {
                    "ward": getattr(f, "ward", False),
                    "bane": getattr(f, "bane", False),
                    "drain": getattr(f, "drain", False),
                    "ambush": getattr(f, "ambush", False),
                    "intimidate": getattr(f, "intimidate", False),
                    "barrier": getattr(f, "barrier", False),
                    "light_rune": getattr(f, "light_rune", False),
                    "last_words": any(
                        br.get("trigger") == "last_words"
                        for br in ((getattr(f, "card_data", None)
                                    or {}).get("effects_v2") or {}
                                   ).get("branches", [])),
                }.get(fk)
                if have is None:
                    have = fk in ((getattr(f, "card_data", None) or {})
                                  .get("keywords") or [])
                if not have:
                    return False
            return True

        def best(board, side):
            cand = [(i, f) for i, f in enumerate(board)
                    if eligible(f) and not getattr(f, "untargetable", False)]
            if not cand:
                return []
            return [(side, max(cand, key=lambda x: x[1].atk + x[1].hp)[1])]

        if target == "self":
            if self_follower is not None and eligible(self_follower):
                return [(p, self_follower)]
            return []
        if target == "attacker":
            if context_follower is not None and eligible(context_follower):
                return [(opp, context_follower)]
            return []
        if target == "chosen_opp_follower":
            idx = chosen_opp
            if idx is None or idx < 0:
                idx = t_idx - 2 if 2 <= t_idx <= 6 else -1
            must = [f for f in self.boards[opp]
                    if getattr(f, "must_be_targeted", False)
                    and not getattr(f, "untargetable", False)
                    and eligible(f)]
            got = []
            if 0 <= idx < len(self.boards[opp]):
                f = self.boards[opp][idx]
                ok = eligible(f) and not getattr(f, "untargetable", False) \
                    and (not must or f in must)
                if ok:
                    got = [(opp, f)]
            elif not strict:
                got = [(opp, must[0])] if must else best(
                    self.boards[opp], opp)
            # Step70 多指定：其餘名額選最佳合法目標（不重複）
            if count > 1 and got:
                pool = [f for f in self.boards[opp]
                        if f is not got[0][1] and eligible(f)
                        and not getattr(f, "untargetable", False)
                        and (not must or f in must)]
                pool.sort(key=lambda f: f.atk + f.hp, reverse=True)
                got += [(opp, f) for f in pool[:count - 1]]
            return got
        if target == "chosen_my_follower":
            idx = chosen_my
            if idx is None or idx < 0:
                idx = t_idx - 8 if 8 <= t_idx <= 12 else -1
            got = []
            if 0 <= idx < len(self.boards[p]):
                f = self.boards[p][idx]
                if eligible(f) and not getattr(
                        f, "untargetable", False):
                    got = [(p, f)]
            elif not strict:
                got = best(self.boards[p], p)
            # Step72B 多指定（我方）：其餘名額選最佳合法目標
            # 不重複（原版只有 chosen_opp 支援 target_count>1）
            if count > 1 and got:
                pool = [f for f in self.boards[p]
                        if f is not got[0][1] and eligible(f)
                        and not getattr(f, "untargetable", False)]
                pool.sort(key=lambda f: f.atk + f.hp, reverse=True)
                got += [(p, f) for f in pool[:count - 1]]
            return got
        if target == "chosen_any_follower":
            # 無動作編碼可指定任一從者：最佳敵方、次弱我方近似
            got = best(self.boards[opp], opp)
            if got:
                if count > 1:
                    pool = [f for f in self.boards[opp]
                            if f is not got[0][1] and eligible(f)
                            and not getattr(
                                f, "untargetable", False)]
                    pool.sort(key=lambda f: f.atk + f.hp,
                              reverse=True)
                    got += [(opp, f) for f in pool[:count - 1]]
                return got
            cand = [f for f in self.boards[p]
                    if eligible(f)
                    and not getattr(f, "untargetable", False)]
            if cand:
                return [(p, min(cand, key=lambda f: f.atk + f.hp))]
            return []
        # --- Step87 新目標 ---
        if target == "entered_follower":
            if context_follower is not None and eligible(context_follower):
                side = p if context_follower in self.boards[p] else opp
                return [(side, context_follower)]
            return []
        if target == "just_summoned":
            return [(p if f in self.boards[p] else opp, f)
                    for f in getattr(self, "_last_summoned", [])
                    if f.hp > 0 and eligible(f)
                    and (f in self.boards[p] or f in self.boards[opp])]
        if target in ("chosen_other_my_follower",
                      "random_other_my_follower"):
            pool = [f for f in self.boards[p]
                    if f is not self_follower and eligible(f)
                    and not getattr(f, "untargetable", False)]
            if not pool:
                return []
            if target.startswith("random"):
                return [(p, f) for f in self.rng.sample(
                    pool, min(count, len(pool)))]
            pool.sort(key=lambda f: f.atk + f.hp, reverse=True)
            return [(p, f) for f in pool[:count]]
        if target == "chosen_other_any_follower":
            pool = ([(opp, f) for f in self.boards[opp]
                     if eligible(f)
                     and not getattr(f, "untargetable", False)]
                    + [(p, f) for f in self.boards[p]
                       if f is not self_follower and eligible(f)
                       and not getattr(f, "untargetable", False)])
            if not pool:
                return []
            pool.sort(key=lambda x: x[1].atk + x[1].hp, reverse=True)
            return pool[:count]
        if target in ("highest_atk_opp_follower",
                      "lowest_hp_opp_follower"):
            pool = [f for f in self.boards[opp] if eligible(f)]
            if not pool:
                return []
            if target.startswith("highest"):
                top = max(f.atk for f in pool)
                pool = [f for f in pool if f.atk == top]
            else:
                low = min(f.hp for f in pool)
                pool = [f for f in pool if f.hp == low]
            return [(opp, f) for f in self.rng.sample(
                pool, min(count, len(pool)))]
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
            return [(opp, f) for f in self.boards[opp] if eligible(f)]
        if target == "all_my_followers":
            return [(p, f) for f in self.boards[p] if eligible(f)]
        if target == "all_other_my_followers":
            return [(p, f) for f in self.boards[p]
                    if f is not self_follower and eligible(f)]
        if target == "all_other_followers":
            return ([(p, f) for f in self.boards[p]
                     if f is not self_follower and eligible(f)]
                    + [(opp, f) for f in self.boards[opp]
                       if eligible(f)])
        if target == "all_followers":
            return ([(p, f) for f in self.boards[p] if eligible(f)]
                    + [(opp, f) for f in self.boards[opp] if eligible(f)])
        return []

    @staticmethod
    def _reset_cost_mods(card: dict) -> dict:
        """區域變更重置費用修正（Step26B）：減費綁手牌實例，
        抽牌/檢索進手、回手、複製進手、洗回牌庫時清除
        permanent/temp/pending，避免打出後消耗的減費被
        複製/回手卡繼承、或洗回後重抽仍帶舊減費。無修正
        時回原物件（身分不變，舊行為）；有修正時複製，
        不污染 clone/牌庫共用的 dict。"""
        keys = ("cost_reduction", "cost_reduction_temp",
                "cost_reduction_next_pending")
        if not any(k in card for k in keys):
            return card
        card = dict(card)
        for k in keys:
            card.pop(k, None)
        return card

    def _board_slots_used(self, side: int) -> int:
        # Step74（Gemini P2）：一般/倒數護符佔場上格
        # （amulet_entities 實體），紋章不佔格、土之印
        # 維持計數近似不佔格（文件化 approx）。
        return len(self.boards[side]) + len(
            getattr(self, "amulet_entities", [[], []])[side])

    def _board_full(self, side: int) -> bool:
        return self._board_slots_used(side) >= MAX_BOARD

    def _stamp_skybound(self, card: dict, side: int) -> dict:
        # Step74（Gemini P3）：奧義計數自進手起算（回合+
        # 進化次數差分），神抽不再直接滿充能。複製 dict
        # 避免污染牌組模板/同名副本。
        stamped = dict(card)
        stamped["_skybound_base"] = (
            int(self.turn) + int(
                getattr(self, "evolve_count", [0, 0])[side]) - 1)
        return stamped

    def _draw_cards(self, player: int, n: int):
        for _ in range(max(0, n)):
            if self.decks[player] and len(self.hands[player]) < MAX_HAND:
                self.hands[player].append(self._stamp_skybound(
                    self._reset_cost_mods(self.decks[player].pop()),
                    player))
                # Step70 抽牌時觸發（深度守衛防連鎖）
                self._ensure_state()
                _draw_src = [f.card_data for f in self.boards[player]]
                _draw_src += [e["card"] for e in
                              self.amulet_entities[player]]
                _draw_src += list(self.emblems[player])
                if self._trigger_depth < 8 and any(
                        br.get("trigger") == "card_drawn"
                        for _c in _draw_src
                        for br in (_c.get("effects_v2")
                                   or {}).get("branches", [])):
                    self._trigger_depth += 1
                    try:
                        for f in list(self.boards[player]):
                            if f.hp > 0:
                                self.execute_compiled_branches(
                                    f.card_data, trigger="card_drawn",
                                    owner=player, self_follower=f)
                        for entity in list(
                                self.amulet_entities[player]):
                            self.execute_compiled_branches(
                                entity["card"], trigger="card_drawn",
                                owner=player)
                        for emblem in list(self.emblems[player]):
                            self.execute_compiled_branches(
                                emblem, trigger="card_drawn",
                                owner=player)
                    finally:
                        self._trigger_depth -= 1

    def _token_template(self, act, val, kw, default_name) -> dict:
        """召喚/變身 token 模板（Step26A/71）。

        明文身材（value 或 hp_value 非零）優先，不被查表覆寫
        （含 0 攻 token：value=0 但 hp_value>0 視為明文）；
        具名 token 查表補費用/關鍵字/effects_v2（Step71：
        入神的實驗體被召喚時仍須保留進場歷史效果）；
        查不到維持 1/1 佔位（compile 端標 needs_llm）。
        """
        hp_value = int(act.get("hp_value", 0) or 0)
        name = act.get("token_name") or default_name
        hit = lookup_token(act.get("token_name"))
        if val == 0 and hp_value == 0:
            if hit:
                kws = list(hit.get("keywords") or [])
                if kw and kw not in kws:
                    kws.append(kw)
                tpl = {"id": "token", "name": name, "type": "follower",
                       "atk": hit["atk"], "hp": hit["hp"],
                       "keywords": kws}
                if hit.get("cost") is not None:
                    tpl["cost"] = int(hit["cost"])
                if hit.get("effects_v2"):
                    tpl["effects_v2"] = hit["effects_v2"]
                return tpl
            return {"id": "token", "name": name, "type": "follower",
                    "atk": 1, "hp": 1,
                    "keywords": [kw] if kw else []}
        kws = list((hit or {}).get("keywords") or [])
        if kw and kw not in kws:
            kws.append(kw)
        tpl = {"id": "token", "name": name, "type": "follower",
               "atk": max(0, val),
               "hp": max(1, hp_value or val),
               "keywords": kws}
        if hit:
            if hit.get("cost") is not None:
                tpl["cost"] = int(hit["cost"])
            if hit.get("effects_v2"):
                tpl["effects_v2"] = hit["effects_v2"]
        return tpl

    def _generated_card(self, act) -> dict:
        """生成卡近似（Step22）：身分僅有名稱/類型/費用資訊時，
        以 1 費 1/1 從者（或指定費用法術/護符）佔位，見報告。
        Step26B：filter_cost_max/min 佔位費用取上限/下限。
        Step26A：具名 token 查 TOKEN_STAT_MAP（或 compile 嵌入
        secondary_value=ATK/hp_value=HP）用正確身材，查不到
        維持 1/1 佔位不臆測；費用未知維持 1 費佔位。"""
        ftype = act.get("filter_type") or "follower"
        cost = int(act.get("filter_cost", -1))
        if cost < 0:
            cost = int(act.get("filter_cost_max", -1))
        if cost < 0:
            cost = int(act.get("filter_cost_min", -1))
        atk, hp, keywords = 1, 1, []
        embedded_hp = int(act.get("hp_value", 0) or 0)
        if embedded_hp > 0:
            atk = max(0, int(act.get("secondary_value", 0) or 0))
            hp, ftype = embedded_hp, "follower"
        else:
            hit = lookup_token(act.get("token_name"))
            if hit:
                atk, hp, ftype = hit["atk"], hit["hp"], "follower"
                keywords = list(hit.get("keywords") or [])
                if cost < 0 and hit.get("cost") is not None:
                    cost = int(hit["cost"])
        if act.get("keyword") and act["keyword"] not in keywords:
            keywords.append(act["keyword"])
        generated = {"id": "generated",
                     "name": act.get("token_name") or "生成卡",
                     "type": ftype, "cost": cost if cost >= 0 else 1,
                     "atk": atk, "hp": hp, "target": "none",
                     "keywords": keywords, "effects": {},
                     "effects_v2": {"target_mode": "none",
                                    "keywords": list(keywords),
                                    "is_earth_sigil": False,
                                    "branches": []}}
        # Step71：具名生成卡保留查表 effects_v2（如實驗體加入
        # 手牌後打出仍檢查同名進場歷史），關鍵字同步合併。
        hit = lookup_token(act.get("token_name"))
        if hit and hit.get("effects_v2"):
            generated["effects_v2"] = hit["effects_v2"]
            for token_kw in hit.get("keywords") or []:
                if token_kw not in generated["keywords"]:
                    generated["keywords"].append(token_kw)
        return generated

    # --- Step25B 局面價值評估（choose-one / 策動閘門共用）---
    def _evaluate_state(self, p: int) -> float:
        """啟發式局面分數（p 視角，越高越好）。

        用途僅為 sim 內部選擇（choose-one 取 max、策動是否值得
        付 PP），非勝率模型。權重取向：斬殺絕對優先；主戰者
        血量邊際價值隨血量降低上升（低血傷害/回復更值錢）；
        手牌張數約 1.5 分/張（滿血時抽2 > 打臉3，符合前期
        卡差取向）；場面以攻防與關鍵字計；當回合 PP 0.5/點
        作為策動/回復 PP 的機會成本。
        """
        self._ensure_state()
        opp = 1 - p
        if self.hp[opp] <= 0 and self.hp[p] > 0:
            return 1000.0 + self.hp[p]
        if self.hp[p] <= 0:
            return -1000.0

        def leader(hp):
            return 0.35 * hp - 8.0 / (hp + 1.0)

        score = leader(self.hp[p]) - leader(self.hp[opp])
        for side, sign in ((p, 1.0), (opp, -1.0)):
            face_atk = 0
            for f in self.boards[side]:
                score += sign * (0.55 * f.atk + 0.45 * f.hp
                                 + (0.6 if f.ward else 0.0)
                                 + (0.5 if f.bane else 0.0)
                                 + (0.4 if f.drain else 0.0)
                                 + (0.3 if f.can_attack and f.can_face
                                    else 0.0))
                if f.can_attack and f.can_face:
                    face_atk += f.atk
            # 場攻可斬殺威脅（守護存在時打臉受阻，不計）
            foe = 1 - side
            if face_atk >= self.hp[foe] > 0 and not any(
                    f.ward for f in self.boards[foe]):
                score += sign * 6.0
        for c in self.hands[p]:
            cost = int(c.get("cost", 0))
            score += 1.35 + 0.12 * min(cost, 8)
            score += 0.2 * min(3, int(c.get("cost_reduction", 0))
                               + int(c.get("cost_reduction_temp", 0)))
            # Step26B：下回合 pending 減費折現計值（choose-one
            # 比較 next_turn 減費選項時不至於視為零價值）
            score += 0.1 * min(
                3, int(c.get("cost_reduction_next_pending", 0)))
            score += 0.1 * min(3, int(c.get("spellboost_count", 0)))
            if p == self.active and self._effective_cost(c) <= self.cur_pp[p]:
                score += 0.35  # 本回合可打出的牌節奏價值較高
        score += 1.2 * len(self.hands[opp]) * -1.0
        score += 0.5 * self.cur_pp[p] if p == self.active else 0.0
        score += 0.9 * (self.max_pp[p] - self.max_pp[opp])
        score += 0.4 * ((self.ep[p] + self.sep[p])
                        - (self.ep[opp] + self.sep[opp]))
        score += 0.35 * self.earth_sigils[p]
        score += 0.04 * min(20, self.graveyard[p])
        score += 0.15 * min(5, self.evidence_count[p] + self.rally_count[p]
                            + self.fusion_count[p])
        score += 0.03 * (len(self.decks[p]) - len(self.decks[opp]))
        return score

    def _pick_choose_branch(self, candidates, card, p, trigger, t_idx,
                            owner, self_follower, chosen_opp, chosen_my,
                            context_follower):
        """choose-one 分支評估取 max（Step25B，取代固定第一選項）。

        每個選項在 clone 上實際執行後以 _evaluate_state 評分；
        條件不滿足/素材不足/策動 PP 不足的選項不列入；同分取
        先出現者（舊行為）。clone 的 rng 與本體相同，隨機選項
        的評估結果與實際執行一致（determinized）。
        回傳選中 branch 的 id()，無可執行選項回 None。
        """
        # Step74：partial 選項不列入評估（與主迴圈抑制一致，
        # 原選中 partial 後整組失效）
        candidates = [b for b in candidates if not b.get("partial")]
        if not candidates:
            return None
        if len(candidates) == 1:
            return id(candidates[0])
        if self._trigger_depth >= 6:
            return id(candidates[0])  # 連鎖觸發深度守衛：退回第一選項
        best_id, best_score = None, None
        self._trigger_depth += 1
        try:
            for br in candidates:
                clone = self.clone()
                clone_follower = None
                if self_follower is not None:
                    for i, f in enumerate(self.boards[p]):
                        if f is self_follower and i < len(clone.boards[p]):
                            clone_follower = clone.boards[p][i]
                            break
                # Step72B：context_follower（攻擊者等）須映射到
                # clone，否則 choose 評估會改到本體從者。
                clone_context = None
                if context_follower is not None:
                    for _side in (0, 1):
                        for i, f in enumerate(self.boards[_side]):
                            if f is context_follower and i < len(
                                    clone.boards[_side]):
                                clone_context = clone.boards[_side][i]
                fake = dict(card)
                fake["effects_v2"] = {
                    **(card.get("effects_v2") or {}),
                    "branches": [{**br, "choose_group": 0}]}
                executed = clone.execute_compiled_branches(
                    fake, trigger=trigger, t_idx=t_idx, owner=owner,
                    self_follower=clone_follower, chosen_opp=chosen_opp,
                    chosen_my=chosen_my,
                    context_follower=clone_context)
                if not executed:
                    continue
                score = clone._evaluate_state(p)
                if best_score is None or score > best_score + 1e-9:
                    best_id, best_score = id(br), score
        finally:
            self._trigger_depth -= 1
        return best_id

    def _tutor_score(self, card: dict, p: int) -> float:
        """檢索目標評分（Step25B）：費用曲線/手牌需求優先。

        考量身材/效果價值、費用效率、本回合或下回合可否打出、
        與手牌同費用重疊（曲線缺口）、手牌無可打牌時的補曲線、
        斬殺（疾馳/打臉效果）、解場與回復需求。同分由呼叫端
        以牌庫位置（近牌頂優先）決勝，保留舊行為。
        """
        opp = 1 - p
        cost = int(card.get("cost", 0))
        score = -0.28 * cost
        kw = card.get("keywords", []) or []
        if card.get("type") == "follower":
            score += 0.55 * int(card.get("atk", 0)) \
                + 0.45 * int(card.get("hp", 0))
            score += {"storm": 0.7, "rush": 0.35, "ward": 0.6,
                      "bane": 0.5, "drain": 0.4, "ambush": 0.3,
                      "intimidate": 0.4}.get(kw[0], 0.0) if kw else 0.0
            score += sum({"storm": 0.7, "rush": 0.35, "ward": 0.6,
                          "bane": 0.5, "drain": 0.4, "ambush": 0.3,
                          "intimidate": 0.4}.get(k, 0.0) for k in kw[1:])
            if "storm" in kw and int(card.get("atk", 0)) >= self.hp[opp]:
                score += 8.0  # 疾馳斬殺
            if "ward" in kw and sum(f.atk for f in self.boards[opp]) \
                    >= self.hp[p]:
                score += 1.0  # 擋斬殺守護
        # 效果價值：branches 優先，舊卡用 legacy effects
        v2 = card.get("effects_v2") or {}
        effect_score, face_dmg, has_removal, has_heal = 0.0, 0, False, False
        if v2.get("branches"):
            for br in v2["branches"]:
                if br.get("trigger") not in ("fanfare", "act"):
                    continue
                for a in br.get("actions", []):
                    at, val = a.get("action_type", ""), int(a.get("value", 0))
                    if at == "draw":
                        effect_score += 1.5 * val
                    elif at == "dmg_face":
                        face_dmg += val
                        effect_score += 0.4 * val
                    elif at in ("destroy_opp_follower", "destroy_follower",
                                "banish_follower", "bounce_follower"):
                        has_removal = True
                        effect_score += 2.2
                    elif at in ("dmg_follower", "dmg_all_opp"):
                        has_removal = True
                        effect_score += 0.45 * val
                    elif at == "heal":
                        has_heal = True
                        effect_score += 0.35 * val
                    elif at == "ramp":
                        effect_score += 0.9 * val
                    elif at == "summon_follower":
                        effect_score += (0.55 * val + 0.45 * (
                            int(a.get("hp_value", 0)) or val)) \
                            * max(1, int(a.get("secondary_value", 1)))
                    elif at == "tutor":
                        effect_score += 1.2
                    elif at in ("buff_self", "buff_ally", "buff_all_ally"):
                        effect_score += 0.55 * val + 0.45 * int(
                            a.get("secondary_value", 0))
            effect_score = min(effect_score, 4.5)
        else:
            eff = card.get("effects", {}) or {}
            face_dmg = int(eff.get("dmg_face", 0))
            has_heal = int(eff.get("heal", 0)) > 0
            has_removal = int(eff.get("dmg_follower", 0)) > 0
            effect_score = (1.5 * int(eff.get("draw", 0))
                            + 0.4 * face_dmg + 0.35 * int(eff.get("heal", 0))
                            + 0.9 * int(eff.get("ramp", 0))
                            + 0.45 * int(eff.get("dmg_follower", 0)))
        score += effect_score
        if face_dmg >= self.hp[opp] > 0:
            score += 8.0  # 效果斬殺
        if has_removal and self.boards[opp] and (
                max(f.atk + f.hp for f in self.boards[opp]) >= 6
                or any(f.ward for f in self.boards[opp])):
            score += 1.2  # 對方有大怪/守護，解場需求高
        if has_heal and self.hp[p] <= 8:
            score += 0.8
        # 費用曲線：本回合可打 > 下回合可打 > 超曲線懲罰
        if cost <= self.cur_pp[p]:
            score += 0.9
        elif cost <= self.max_pp[p] + 1:
            score += 0.55
        else:
            score -= 0.45 * (cost - (self.max_pp[p] + 1))
        hand_costs = [self._effective_cost(c) for c in self.hands[p]]
        score -= 0.35 * sum(1 for c in hand_costs if c == cost)
        if cost <= self.cur_pp[p] and not any(
                c <= self.cur_pp[p] for c in hand_costs):
            score += 0.7  # 手牌無可打牌，補本回合曲線
        return score

    def _expire_cost_temp(self, side: int):
        """本回合減費到期還原（Step25B/26B）：清該側手牌 temp
        減費（step 158 雙方皆清）。以 dict 複製修改，避免
        污染 clone 共用的卡片 dict；permanent/pending 不動。"""
        if any(int(c.get("cost_reduction_temp", 0))
               for c in self.hands[side]):
            new_hand = []
            for c in self.hands[side]:
                if int(c.get("cost_reduction_temp", 0)):
                    c = dict(c)
                    c.pop("cost_reduction_temp", None)
                new_hand.append(c)
            self.hands[side] = new_hand

    def _activate_next_cost(self, side: int):
        """下回合減費生效（Step25B/26B）：持有者回合開始時
        pending 與既有 temp 加算轉入 temp（該回合結束到期，
        不覆蓋）；dict 複製修改，clone 隔離。回合開始抽進
        的新牌無 pending，不受影響（快照語意）。"""
        if any(int(c.get("cost_reduction_next_pending", 0))
               for c in self.hands[side]):
            new_hand = []
            for c in self.hands[side]:
                pending = int(c.get("cost_reduction_next_pending", 0))
                if pending:
                    c = dict(c)
                    c["cost_reduction_temp"] = int(
                        c.get("cost_reduction_temp", 0)) + pending
                    c.pop("cost_reduction_next_pending", None)
                new_hand.append(c)
            self.hands[side] = new_hand

    def _try_act(self, card: dict, owner: int,
                 self_follower: Follower | None = None) -> int:
        """策動觸發（Step25B）：扣 PP、PP 不足不觸發、價值閘門。

        回合開始自動觸發近似（無動作編碼可主動策動）：先在
        clone 上試執行，實際增益（_evaluate_state 差，含 PP
        機會成本）為正才真正觸發；免費策動首次維持舊行為
        直接觸發。可重複策動在增益為正且 PP 足夠時重複，
        上限 10 次防呆。回傳實際觸發次數（0=未觸發，呼叫端
        保留待下回合再試）。
        """
        v2 = card.get("effects_v2") or {}
        act_branches = [br for br in v2.get("branches", [])
                        if br.get("trigger") == "act"]
        if not act_branches:
            return 0
        repeatable = any(br.get("act_repeatable") for br in act_branches)
        act_cost = max(int(br.get("act_cost", 0)) for br in act_branches)
        executed = 0
        while executed < 10:
            if self_follower is not None and (
                    self_follower.hp <= 0
                    or self_follower not in self.boards[owner]):
                break
            if act_cost > 0 or executed > 0:
                clone = self.clone()
                clone_follower = None
                if self_follower is not None:
                    idx = self.boards[owner].index(self_follower)
                    if idx < len(clone.boards[owner]):
                        clone_follower = clone.boards[owner][idx]
                base = self._evaluate_state(owner)
                done = clone.execute_compiled_branches(
                    card, trigger="act", owner=owner,
                    self_follower=clone_follower)
                if not done:
                    break  # PP 不足/條件不滿足：不觸發、不消耗資源
                if clone._evaluate_state(owner) <= base + 1e-9:
                    break  # 增益不抵 PP 機會成本：保留待下回合
            if not self.execute_compiled_branches(
                    card, trigger="act", owner=owner,
                    self_follower=self_follower):
                break
            executed += 1
            # Step87 護符/證據策動事件
            self.amulet_acted_this_turn[owner] += 1
            self._fire_board_triggers(
                owner, "amulet_act", context_card=card)
            self._fire_hand_triggers(
                owner, "hand_amulet_act", context_card=card)
            if self._trait_ok(card, "證據"):
                self.evidence_acted_this_turn[owner] += 1
                self._fire_board_triggers(
                    owner, "evidence_act", context_card=card)
                self._fire_hand_triggers(
                    owner, "hand_evidence_act", context_card=card)
            if not repeatable:
                break
        return executed

    def _damage_leader(self, side, amount) -> int:
        """Step72B 統一主戰者傷害並觸發 leader_damaged。

        原版只有 dmg_face action 觸發，戰鬥打臉/舊版直傷/
        超進化打臉皆不觸發。amount<=0 不觸發。
        """
        if amount <= 0:
            return 0
        self.hp[side] -= amount
        if self.hp[side] <= 0:
            return amount  # Step74：斬殺不觸發回血翻盤
        if self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                for f in list(self.boards[side]):
                    if f.hp > 0:
                        self.execute_compiled_branches(
                            f.card_data, trigger="leader_damaged",
                            owner=side, self_follower=f)
                # 護符/紋章的 leader_damaged 常駐效果（Step74）
                self._ensure_state()
                for entity in list(self.amulet_entities[side]):
                    self.execute_compiled_branches(
                        entity["card"], trigger="leader_damaged",
                        owner=side)
                for emblem in list(self.emblems[side]):
                    self.execute_compiled_branches(
                        emblem, trigger="leader_damaged",
                        owner=side)
            finally:
                self._trigger_depth -= 1
        return amount

    def _apply_evo_form(self, follower):
        """Step75：套用進化形態常駐關鍵字/靜態旗標
        （effects_v2.evo_keywords/evo_*，Step75 編譯器新增；
        舊資料無此欄位時 no-op）。"""
        v2 = (follower.card_data or {}).get("effects_v2") or {}
        for kw in v2.get("evo_keywords") or []:
            follower.apply_keyword(kw)
        for flag in ("untargetable", "immune_damage",
                     "cannot_attack", "double_attack",
                     "cannot_be_attacked",
                     "cannot_be_destroyed_by_effects",
                     "must_be_targeted"):
            if v2.get("evo_" + flag):
                setattr(follower, flag, True)

    def _is_invincible(self, side, follower) -> bool:
        """Step75 超進化無敵衍生判定：控制者回合中傷害歸零
        且不被能力破壞（官方規則，每個自己回合皆然，不限
        超進化當回合；沉默後失去）。原 immune_turn 旗標只在
        超進化當回合有效、感知層對雙方一律設旗標誤免傷。"""
        return bool(getattr(follower, "super_evolved", False)
                    and side == self.active
                    and not getattr(follower, "silenced", False))

    def _damage_follower(self, side, follower, amount) -> int:
        """Step70 統一從者傷害：免傷/障壁（首次歸零並失去）。"""
        if amount <= 0 or getattr(follower, "immune_damage", False) \
                or self._is_invincible(side, follower):
            return 0
        if getattr(follower, "barrier", False):
            follower.barrier = False
            return 0
        follower.hp -= amount
        if follower.hp > 0 and self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                self.execute_compiled_branches(
                    follower.card_data, trigger="follower_damaged",
                    owner=side, self_follower=follower)
            finally:
                self._trigger_depth -= 1
        return amount

    def _record_follower_entered(self, side, entered,
                                 fire_ally: bool = True):
        """Step71 統一進場登記：同名歷史/連携計數與進場觸發。

        先記錄自身（同名條件 metric 再扣回自身，得「其他」張數），
        再執行自身 self_entered（打出/召喚/拉牌/復活/複製皆然，
        與只在打出時觸發的 fanfare 入場曲分開），最後觸發場上
        既有從者的 ally/opp entered。重複登記同一實例不重複計數。
        """
        if entered is None:
            return
        self._ensure_state()
        if not getattr(entered, "entered_recorded", False):
            entered.entered_recorded = True
            counts = self.entered_name_counts[side]
            counts[entered.name] = int(counts.get(entered.name, 0)) + 1
            if self._trait_ok(entered.card_data, "創造物"):
                kinds = self.artifact_kinds_entered[side]
                if entered.name not in kinds:
                    kinds.append(entered.name)
            self.rally_count[side] += 1
            self.rally_this_turn[side] += 1
            self.execute_compiled_branches(
                entered.card_data, trigger="self_entered",
                owner=side, self_follower=entered)
        if fire_ally:
            self._fire_entered_triggers(side, entered)

    def _fire_entered_triggers(self, side, entered):
        """Step70 從者進場觸發：場上既有從者（排除進場者）。"""
        if entered is None or self._trigger_depth >= 8:
            return
        self._trigger_depth += 1
        try:
            for f in list(self.boards[side]):
                if f is not entered and f.hp > 0:
                    self.execute_compiled_branches(
                        f.card_data, trigger="ally_follower_entered",
                        owner=side, self_follower=f,
                        context_follower=entered)
            for f in list(self.boards[1 - side]):
                if f.hp > 0:
                    self.execute_compiled_branches(
                        f.card_data, trigger="opp_follower_entered",
                        owner=1 - side, self_follower=f,
                        context_follower=entered)
        finally:
            self._trigger_depth -= 1

    def _fire_hand_triggers(self, side, trigger, context_card=None):
        """Step87 手牌中觸發：逐張手牌執行對應分支（防遞迴）。"""
        self._ensure_state()
        if self._in_hand_trigger or self._trigger_depth >= 8:
            return
        if not any(br.get("trigger") == trigger
                   for c in self.hands[side]
                   for br in (c.get("effects_v2") or {}).get(
                       "branches", [])):
            return
        self._in_hand_trigger = True
        self._trigger_depth += 1
        try:
            for c in list(self.hands[side]):
                if c in self.hands[side]:
                    self.execute_compiled_branches(
                        c, trigger=trigger, owner=side,
                        context_card=context_card)
        finally:
            self._trigger_depth -= 1
            self._in_hand_trigger = False

    def _fire_board_triggers(self, side, trigger,
                             context_follower=None,
                             context_card=None):
        """Step87 場上/護符/紋章常駐事件觸發。"""
        self._ensure_state()
        if self._trigger_depth >= 8:
            return
        self._trigger_depth += 1
        try:
            for f in list(self.boards[side]):
                if f.hp > 0:
                    self.execute_compiled_branches(
                        f.card_data, trigger=trigger, owner=side,
                        self_follower=f,
                        context_follower=context_follower,
                        context_card=context_card)
            for entity in list(self.amulet_entities[side]):
                self.execute_compiled_branches(
                    entity["card"], trigger=trigger, owner=side,
                    context_follower=context_follower,
                    context_card=context_card)
            for emblem in list(self.emblems[side]):
                self.execute_compiled_branches(
                    emblem, trigger=trigger, owner=side,
                    context_follower=context_follower,
                    context_card=context_card)
        finally:
            self._trigger_depth -= 1

    def _discard_card_at(self, side, idx):
        """Step87 統一捨棄：進墓地並觸發 discarded。"""
        card = self.hands[side].pop(idx)
        self.graveyard_cards[side].append(card)
        self.graveyard[side] += 1
        self.last_discarded_count[side] = getattr(
            self, "last_discarded_count", [0, 0])[side] + 1
        if self._trigger_depth < 8 and any(
                br.get("trigger") == "discarded"
                for br in (card.get("effects_v2") or {}).get(
                    "branches", [])):
            self._trigger_depth += 1
            try:
                self.execute_compiled_branches(
                    card, trigger="discarded", owner=side)
            finally:
                self._trigger_depth -= 1
        return card

    def _expire_emblem(self, side, emblem):
        if emblem in self.emblems[side]:
            self.emblems[side].remove(emblem)
            self.graveyard[side] += 1
            self.graveyard_cards[side].append(emblem)
            self.execute_compiled_branches(
                emblem, trigger="last_words", owner=side)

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
        context_card: dict | None = None,
    ):
        """執行 effects_v2 branches（Step22 擴充，舊資料行為不變）。

        近似語意（報告詳列）：choose-one 依局面價值選最佳選項
        （Step25B 分支 clone 評估取 max）；策動扣 act_cost PP、
        PP 不足不觸發（_try_act 於回合開始價值閘門觸發）；
        證據/連携/融合為計數器；非 fanfare 的 chosen_* 以最佳
        目標近似；生成卡 1/1 佔位。回傳實際執行 branch 數
        （舊呼叫端忽略回傳值，相容）。
        """
        self._ensure_state()
        # Step72B 安全抑制：未知/替代形態觸發永不執行
        # （激奏/結晶/紋章獲得等未建模形態由編譯器標
        # unsupported，sim 不得無條件誤觸）。
        if trigger in ("unsupported", "accelerate",
                       "crystallize", "emblem"):
            return 0
        # Step72B 沉默：被沉默從者的所有能力分支不執行
        # （謝幕曲/攻擊時/回合觸發等皆然）。self_follower
        # 為 None 的法術/護符/紋章不受影響。
        if self_follower is not None and getattr(
                self_follower, "silenced", False):
            return 0
        p = self.active if owner is None else owner
        opp = 1 - p
        if context_card is not None:
            self._ctx_card = context_card
        v2 = card.get("effects_v2")
        if not v2:
            return 0

        if trigger == "fanfare" and v2.get("is_earth_sigil"):
            self.earth_sigils[p] += 1

        chosen_choose = {}  # group -> 選中 branch id（Step25B）
        _seq_snapshot = dict(getattr(self, "_seq_state", {}))
        _enhance_paid = False  # Step74：爆能差額只扣一次
        _act_paid = False  # Step74：策動費用只扣一次
        executed_count = 0
        for br in v2.get("branches", []):
            if self_follower is not None and getattr(
                    self_follower, "silenced", False):
                break  # 執行中被沉默：後續分支不再發動
            if br.get("trigger") != trigger:
                continue
            # Step75 F2：進化形態分支（evolved_only）只在已
            # 進化時生效；已進化且有同 trigger 進化形態分支
            # 時，本體分支被取代不重複執行（謝幕曲抽1+抽2）。
            _evolved = bool(self_follower is not None and getattr(
                self_follower, "evolved", False))
            if br.get("evolved_only") and not _evolved:
                continue
            if _evolved and not br.get("evolved_only") \
                    and trigger not in ("evolve", "super_evolve") \
                    and any(b.get("evolved_only")
                            and b.get("trigger") == trigger
                            for b in v2.get("branches", [])):
                continue
            # Step87 進化前限定
            if br.get("unevolved_only") and _evolved:
                continue
            # Step87 事件對象過濾（進場/使用/融合等 context）
            if (br.get("event_filter_name")
                    or br.get("event_filter_trait")
                    or self._filter_int(
                        br.get("event_filter_cost_min")) >= 0
                    or self._filter_int(
                        br.get("event_filter_cost_max")) >= 0
                    or self._filter_int(
                        br.get("event_filter_class_id")) >= 0
                    or br.get("event_other")
                    or br.get("event_own_turn")):
                if br.get("event_own_turn") and p != self.active:
                    continue
                _ctx_card = context_card
                if _ctx_card is None and context_follower is not None:
                    _ctx_card = context_follower.card_data
                if _ctx_card is None:
                    continue
                _ev_act = {
                    "filter_name": br.get("event_filter_name", ""),
                    "filter_trait": br.get("event_filter_trait", ""),
                    "filter_cost_min": br.get(
                        "event_filter_cost_min", -1),
                    "filter_cost_max": br.get(
                        "event_filter_cost_max", -1),
                    "filter_class_id": br.get(
                        "event_filter_class_id", -1),
                }
                if not self._card_filter_ok(_ev_act, _ctx_card):
                    continue
                if br.get("event_other") and (
                        context_follower is self_follower
                        or _ctx_card is card):
                    continue
            # Step87 依序發動：只執行當前序號
            _seq = int(br.get("sequence_index", 0) or 0)
            _seq_key = None
            if _seq > 0:
                _seq_key = (p, id(card), trigger)
                _cur = getattr(self, "_seq_state", None)
                if _cur is None:
                    self._seq_state = {}
                    _cur = self._seq_state
                if _seq_snapshot.get(_seq_key, 1) != _seq:
                    continue
            # Step87 每回合限1次
            _once_key = None
            if br.get("once_per_turn"):
                _once_key = (p, card.get("name"), trigger,
                             _seq, id(br))
                if _once_key in self.once_per_turn_used:
                    continue
            # Step74（Gemini P1）：partial branch 高風險抑制
            # ——含代價類 action（捨牌/洗手/交換/融合/增費）
            # 或 choose 群組不完整時整段不執行，避免只付
            # 代價無收益或白嫖收益扭曲訓練；純收益 partial
            # 仍執行（保守低估）。
            if br.get("partial"):
                _cost_acts = {"discard_hand", "shuffle_hand_to_deck",
                              "swap_hands", "fuse",
                              "cost_increase_hand"}
                if int(br.get("choose_group", 0)) > 0 or any(
                        a.get("action_type") in _cost_acts
                        for a in br.get("actions", [])):
                    continue
            group = int(br.get("choose_group", 0))
            if group > 0:
                if group not in chosen_choose:
                    candidates = [
                        b for b in v2.get("branches", [])
                        if b.get("trigger") == trigger
                        and int(b.get("choose_group", 0)) == group]
                    chosen_choose[group] = self._pick_choose_branch(
                        candidates, card, p, trigger, t_idx, owner,
                        self_follower, chosen_opp, chosen_my,
                        context_follower)
                if id(br) != chosen_choose[group]:
                    continue  # choose-one：只執行評估最佳選項
            # Step25B 策動費用：PP 不足不觸發，且在消耗型條件
            # （土印/墓地/葬送素材）檢查前先擋，避免白消耗資源。
            act_cost = int(br.get("act_cost", 0)) \
                if trigger == "act" and not _act_paid else 0
            if act_cost > self.cur_pp[p]:
                continue

            ctype = br.get("condition_type", "none")
            thresh = int(br.get("condition_threshold", 0))
            # Step26D（simulator 小修正，Gemini 審查 Step25）：
            # fuse 素材檢查前置於消耗型條件扣除之前，素材
            # 不足整段不執行且不白消耗土印/墓地/葬送素材；
            # 葬送亦消耗手牌從者，素材需求須一併計入。
            fuse_acts = [a for a in br.get("actions", [])
                         if a.get("action_type") == "fuse"]
            if fuse_acts:
                need = sum(int(a.get("value", 1))
                           for a in fuse_acts)
                if ctype == "burial_rite":
                    need += max(1, thresh)
                have = sum(1 for c in self.hands[p]
                           if c.get("type") == "follower")
                if have < need:
                    continue
            if ctype in ("earth_rite", "necromancy", "burial_rite"):
                if not self._condition_met(
                        br, p, card, self_follower=self_follower):
                    continue
                if ctype == "earth_rite":
                    self.earth_sigils[p] -= thresh
                    self._fire_hand_triggers(p, "hand_earth_rite")
                elif ctype == "necromancy":
                    self.graveyard[p] -= thresh
                    # Step72B：消耗墓地須同步移除身分，否則
                    # 亡者召還仍可拉回已被死靈術消耗的卡。
                    del self.graveyard_cards[p][:thresh]
                else:
                    fodder = [i for i, c in enumerate(self.hands[p])
                              if c.get("type") == "follower"]
                    fodder.sort(key=lambda i: self._effective_cost(self.hands[p][i]))
                    for idx in sorted(fodder[:max(1, thresh)], reverse=True):
                        buried = self.hands[p].pop(idx)
                        self.graveyard[p] += 1
                        self.graveyard_cards[p].append(buried)
            elif not self._condition_met(
                    br, p, card, self_follower=self_follower):
                continue

            if ctype == "enhance" and not _enhance_paid:
                # 爆能強化強制改付爆能費用：補扣差額 PP
                # （Step74：多 branch 同卡只扣一次，原逐段重扣）
                diff = thresh - int(card.get("cost", 0) or 0)
                if diff > 0:
                    self.cur_pp[p] -= diff
                _enhance_paid = True
                self._fire_board_triggers(
                    p, "enhance_played", context_card=card)
            elif ctype == "faith":
                self.faith_count[p] -= thresh  # 原子消耗
            if act_cost:
                self.cur_pp[p] -= act_cost  # 策動扣費（條件通過後）
                _act_paid = True
            executed_count += 1
            if _once_key is not None:
                self.once_per_turn_used.add(_once_key)
            if _seq_key is not None:
                self._seq_state[_seq_key] = _seq + 1

            for act in br.get("actions", []):
                atype = act.get("action_type", "")
                val = int(act.get("value", 0))
                sec = int(act.get("secondary_value", 0))
                kw = act.get("keyword", "")
                target = act.get("target", "")
                if act.get("value_source"):
                    val = int(act.get("base_value", 0) or 0) + \
                        self._metric(
                            act["value_source"], p, card,
                            self_follower=self_follower) * (val or 1)
                if act.get("secondary_source"):
                    sec = self._metric(
                        act["secondary_source"], p, card,
                        self_follower=self_follower) * (sec or 1)
                if act.get("target_count_source"):
                    act = {**act, "target_count": max(0, self._metric(
                        act["target_count_source"], p, card,
                        self_follower=self_follower))}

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
                    # Step87：filter 全面過濾（名稱/特徵/類型/費用/
                    # 職業）；有 filter 時玩家選擇近似捨最不值者
                    # （費用最高優先捨？取費用最低保留曲線：
                    # 捨費用最高者釋放手牌），無 filter 隨機。
                    # val>=99 或 value_source 手牌數 = 全部。
                    sides = ([p, opp] if target == "both_players"
                             else [opp] if target == "opp_leader"
                             else [p])
                    self.last_discarded_count[p] = 0
                    for side in sides:
                        for _ in range(val):
                            pool = [i for i, c in enumerate(
                                self.hands[side])
                                if self._card_filter_ok(act, c)
                                and c is not card]
                            if not pool:
                                # 全部捨棄含自身觸發卡不在手牌，
                                # pool 空即結束
                                break
                            if act.get("filter_name") or act.get(
                                    "filter_trait") or act.get(
                                    "filter_type"):
                                idx = max(pool, key=lambda i: int(
                                    self.hands[side][i].get(
                                        "cost", 0) or 0))
                            else:
                                idx = pool[self.rng.randrange(
                                    len(pool))]
                            self._discard_card_at(side, idx)
                elif atype == "shuffle_hand_to_deck":
                    # Step87 指定返回近似：選費用最高（最卡手）者
                    for _ in range(val):
                        pool = [i for i, c in enumerate(self.hands[p])
                                if self._card_filter_ok(act, c)]
                        if not pool:
                            break
                        idx = max(pool, key=lambda i: int(
                            self.hands[p][i].get("cost", 0) or 0))
                        self.decks[p].append(self._reset_cost_mods(
                            self.hands[p].pop(idx)))
                    self.rng.shuffle(self.decks[p])
                elif atype == "dmg_face":
                    if target == "my_leader":
                        self._damage_leader(p, val)
                    elif target == "both_leaders":
                        self._damage_leader(p, val)
                        self._damage_leader(opp, val)
                    else:
                        self._damage_leader(opp, val)
                elif atype in ("dmg_follower", "dmg_all_opp"):
                    default = ("all_opp_followers" if atype == "dmg_all_opp"
                               else "chosen_opp_follower")
                    for _side, f in targets(default):
                        self._damage_follower(_side, f, val)
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype == "heal":
                    if target in ("", "my_leader"):
                        _before = self.hp[p]
                        self.hp[p] = min(self.max_hp_leader[p], self.hp[p] + val)
                        if self.hp[p] > _before:
                            self._fire_board_triggers(
                                p, "leader_healed")
                    elif target == "opp_leader":
                        self.hp[opp] = min(self.max_hp_leader[opp],
                                           self.hp[opp] + val)
                    elif target == "both_leaders":
                        self.hp[p] = min(self.max_hp_leader[p],
                                          self.hp[p] + val)
                        self.hp[opp] = min(self.max_hp_leader[opp],
                                           self.hp[opp] + val)
                    else:
                        for _side, f in targets("chosen_my_follower"):
                            f.hp = min(f.max_hp, f.hp + val)
                elif atype == "ramp":
                    self.max_pp[p] = min(10, self.max_pp[p] + val)
                elif atype == "restore_pp":
                    self.cur_pp[p] = max(0, min(self.max_pp[p], self.cur_pp[p] + val))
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
                    _got = targets(default)
                    if not _got and atype == "buff_self" \
                            and self_follower is None:
                        # Step87 手牌中此卡攻防增益（實例 dict）
                        card["atk"] = max(
                            0, int(card.get("atk", 0) or 0) + val)
                        card["hp"] = int(card.get("hp", 0) or 0) + sec
                    for _side, f in _got:
                        f.atk = max(0, f.atk + val)
                        f.hp += sec
                        f.max_hp = max(1, f.max_hp + sec)
                        if f.hp > f.max_hp and sec < 0:
                            f.hp = f.max_hp
                        if act.get("duration") == "until_end_of_turn":
                            f.temp_buffs.append((val, sec))
                        if (val > 0 or sec > 0) and f.hp > 0:
                            self.execute_compiled_branches(
                                f.card_data, trigger="self_buffed",
                                owner=_side, self_follower=f)
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype in ("destroy_opp_follower", "destroy_follower"):
                    for _side, f in targets("chosen_opp_follower"):
                        # Step75：超進化者於控制者回合不被能力
                        # 破壞（官方規則；Step72B 註解有誤）。
                        if not getattr(
                                f, "cannot_be_destroyed_by_effects",
                                False) and not self._is_invincible(
                                _side, f):
                            f.hp = 0
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype == "banish_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if f in self.boards[side]:
                            self.boards[side].remove(f)
                            self._fire_board_triggers(
                                side, "ally_card_vanished",
                                context_follower=f)
                elif atype == "bounce_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if f not in self.boards[side]:
                            continue
                        self.boards[side].remove(f)
                        if len(self.hands[side]) < MAX_HAND:
                            self.hands[side].append(
                                self._stamp_skybound(
                                    self._reset_cost_mods(
                                        dict(f.card_data)), side))
                        else:
                            self.graveyard[side] += 1  # 手牌滿近似進墓地
                            self.graveyard_cards[side].append(
                                f.card_data)
                elif atype == "transform_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if f not in self.boards[side]:
                            continue
                        idx = self.boards[side].index(f)
                        tpl = self._token_template(act, val, kw,
                                                   "變身衍生物")
                        new_f = Follower(tpl, summon_sick=True)
                        # Step72B：變身保留進場回合身分，攻擊權
                        # 依新形態關鍵字重算（變身為疾馳可打臉；
                        # 已攻擊過者 can_attack=False 不恢復）。
                        new_f.entered_this_turn = getattr(
                            f, "entered_this_turn", False)
                        new_f.entered_recorded = getattr(
                            f, "entered_recorded", False)
                        new_f.attacked_this_turn = getattr(
                            f, "attacked_this_turn", False)
                        if new_f.attacked_this_turn:
                            new_f.can_attack = False
                            new_f.can_face = False
                        if not f.can_attack and not getattr(
                                f, "entered_this_turn", False):
                            new_f.can_attack = False
                            new_f.can_face = False
                        elif not new_f.entered_this_turn:
                            new_f.can_attack = f.can_attack
                            new_f.can_face = f.can_face or \
                                new_f.can_face
                        self.boards[side][idx] = new_f
                elif atype == "steal_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if side != opp or f not in self.boards[opp]:
                            continue
                        if not self._board_full(p):
                            self.boards[opp].remove(f)
                            f.can_attack = f.can_face = False
                            self.boards[p].append(f)
                elif atype == "summon_follower" and (
                        act.get("filter_type") == "amulet"
                        or act.get("token_name") == "神域的物證"):
                    # Step87 護符衍生物召喚（如神域的物證）：
                    # 登記護符實體而非從者；證據護符策動抽1、
                    # 證據-1（官網原文）
                    side = opp if act.get("side") == "opp" else p
                    for _ in range(max(1, sec)):
                        if self._board_full(side):
                            break
                        amulet_card = {
                            "id": "token_amulet",
                            "name": act.get("token_name") or "護符",
                            "type": "amulet", "cost": int(
                                act.get("filter_cost", 1)
                                if int(act.get("filter_cost", -1)) >= 0
                                else 1),
                            "atk": 0, "hp": 0, "keywords": [],
                            "tribes": [21] if act.get(
                                "token_name") == "神域的物證" else [],
                            "effects_v2": {
                                "target_mode": "none",
                                "keywords": [], "branches": (
                                    [{"trigger": "act",
                                      "act_cost": 1,
                                      "act_repeatable": True,
                                      "actions": [
                                          {"action_type": "draw",
                                           "value": 1},
                                          {"action_type":
                                           "gain_evidence",
                                           "value": -1}]}]
                                    if act.get("token_name")
                                    == "神域的物證" else [])},
                        }
                        self.amulet_count[side] += 1
                        self.amulet_entities[side].append({
                            "card": amulet_card, "countdown": None})
                        self.pending_act[side].append(amulet_card)
                        if act.get("token_name") == "神域的物證":
                            self.evidence_count[side] += 1
                elif atype == "summon_follower":
                    side = opp if act.get("side") == "opp" else p
                    count = max(1, sec)
                    tpl = self._token_template(act, val, kw, "衍生物")
                    if act.get("remove_last_words") and tpl.get(
                            "effects_v2"):
                        tpl = {**tpl, "effects_v2": {
                            **tpl["effects_v2"], "branches": [
                                b for b in tpl["effects_v2"].get(
                                    "branches", [])
                                if b.get("trigger") != "last_words"]}}
                    self._last_summoned = []
                    for _ in range(count):
                        if not self._board_full(side):
                            new_f = Follower(tpl, summon_sick=True)
                            new_f.atk += int(act.get("bonus_atk", 0) or 0)
                            new_f.hp += int(act.get("bonus_hp", 0) or 0)
                            new_f.max_hp += int(
                                act.get("bonus_hp", 0) or 0)
                            self.boards[side].append(new_f)
                            self._last_summoned.append(new_f)
                            self._record_follower_entered(side, new_f)
                elif atype == "summon_from_deck":
                    # Step70 牌組/手牌拉怪（徒姬）：隨機抽符合
                    # 費用/職業過濾的從者；distinct_name 時本次
                    # 召喚不重複卡名（同名副本留在原區域）。
                    # 召喚不觸發其入場曲，但觸發進場類能力。
                    zone = self.hands[p] if act.get("source") == "hand" \
                        else self.decks[p]
                    want_class = self._filter_int(
                        act.get("filter_class_id"))
                    excluded_names = set()
                    for _ in range(max(1, val)):
                        if self._board_full(p):
                            break
                        pool = []
                        for i, c in enumerate(zone):
                            if c.get("type") != "follower":
                                continue
                            if act.get("distinct_name") and \
                                    c.get("name") in excluded_names:
                                continue
                            if not self._card_filter_ok(act, c):
                                continue
                            if want_class >= 0:
                                have = next(
                                    (c[k] for k in (
                                        "class_id", "clan", "class",
                                        "raw_class")
                                     if c.get(k) is not None), None)
                                try:
                                    if int(have) != want_class:
                                        continue
                                except (TypeError, ValueError):
                                    continue
                            pool.append(i)
                        if not pool:
                            break
                        idx = pool[self.rng.randrange(len(pool))]
                        chosen = zone.pop(idx)
                        excluded_names.add(chosen.get("name"))
                        new_f = Follower(
                            self._reset_cost_mods(dict(chosen)),
                            summon_sick=True)
                        self.boards[p].append(new_f)
                        self._last_summoned = [new_f]
                        self._record_follower_entered(p, new_f)
                elif atype == "copy_follower":
                    for _side, f in targets("chosen_my_follower"):
                        for _ in range(max(1, val)):
                            if self._board_full(p):
                                break
                            clone = f.clone()
                            kws = list(clone.card_data.get(
                                "keywords", [])) + list(
                                (clone.card_data.get("effects_v2")
                                 or {}).get("keywords", []))
                            if getattr(clone, "silenced", False):
                                clone.can_attack = False
                                clone.can_face = False
                            else:
                                clone.can_attack = \
                                    "storm" in kws or "rush" in kws
                                clone.can_face = "storm" in kws
                            clone.extra_attack_used = False
                            # Step71：複製體是新進場實例，不繼承
                            # 原體的 entered_recorded 歷史登記。
                            clone.entered_recorded = False
                            clone.entered_this_turn = True
                            self.boards[p].append(clone)
                            self._last_summoned = [clone]
                            self._record_follower_entered(p, clone)
                elif atype == "copy_to_hand":
                    src_card = card
                    if target:
                        got = targets("self")
                        if got:
                            src_card = got[0][1].card_data
                    for _ in range(max(1, val)):
                        if len(self.hands[p]) < MAX_HAND:
                            self.hands[p].append(
                                self._stamp_skybound(
                                    self._reset_cost_mods(
                                        dict(src_card)), p))
                elif atype == "add_to_hand":
                    for _ in range(max(1, val)):
                        if len(self.hands[p]) >= MAX_HAND:
                            break
                        if act.get("source") == "graveyard":
                            if self.graveyard[p] <= 0:
                                break
                            self.graveyard[p] -= 1
                            # Step72B：墓地有身分時回收真卡
                            # （依 filter_type/token_name 隨機抽），
                            # 無身分才維持生成卡近似。
                            pool = [c for c in
                                    self.graveyard_cards[p]
                                    if (not act.get("filter_type")
                                        or c.get("type") == act.get(
                                            "filter_type"))
                                    and (not act.get("token_name")
                                         or c.get("name") == act.get(
                                             "token_name"))]
                            if pool:
                                chosen = pool[self.rng.randrange(
                                    len(pool))]
                                self.graveyard_cards[p].remove(chosen)
                                self.hands[p].append(
                                    self._stamp_skybound(
                                        self._reset_cost_mods(
                                            dict(chosen)), p))
                                continue
                        _gen = self._generated_card(act)
                        if int(act.get("generated_cost", -1)) >= 0:
                            _gen["cost"] = int(act["generated_cost"])
                        _gen["atk"] = int(_gen.get("atk", 0) or 0) \
                            + int(act.get("bonus_atk", 0) or 0)
                        _gen["hp"] = int(_gen.get("hp", 0) or 0) \
                            + int(act.get("bonus_hp", 0) or 0)
                        if act.get("remove_last_words") and _gen.get(
                                "effects_v2"):
                            _gen["effects_v2"] = {
                                **_gen["effects_v2"], "branches": [
                                    b for b in _gen["effects_v2"].get(
                                        "branches", [])
                                    if b.get("trigger")
                                    != "last_words"]}
                        _gen = self._stamp_skybound(_gen, p)
                        self.hands[p].append(_gen)
                        self._last_added_hand = [_gen]
                elif atype == "tutor":
                    # Step25B：依費用曲線/手牌需求評分選檢索目標
                    # （_tutor_score），取代牌頂第一張符合者；多張
                    # 檢索逐張重評（手牌曲線隨之更新）。同分取近
                    # 牌頂者（index 大），保留舊行為決勝。
                    ftype = act.get("filter_type", "")
                    for _ in range(max(1, val)):
                        if len(self.hands[p]) >= MAX_HAND:
                            break
                        hit, hit_key = None, None
                        for i, c in enumerate(self.decks[p]):
                            if not self._card_filter_ok(act, c):
                                continue
                            key = (self._tutor_score(c, p), i)
                            if hit_key is None or key > hit_key:
                                hit, hit_key = i, key
                        if hit is None:
                            break
                        self.hands[p].append(self._stamp_skybound(
                            self._reset_cost_mods(
                                self.decks[p].pop(hit)), p))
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
                        # Step26B：舊 target 空字串路徑同樣過濾費用
                        if self._cost_filter_ok(
                                act, self._follower_cost(f)):
                            f.apply_keyword(kw, act.get("duration", ""))
                elif atype == "add_earth_sigil":
                    self.earth_sigils[p] += val
                elif atype == "spellboost_hand":
                    self._apply_spellboost_to_hand(p, val)
                elif atype in ("cost_reduce_hand", "cost_increase_hand"):
                    # Step25B/26B duration 三軌+雙軌：
                    # until_end_of_turn→temp（任一玩家回合結束
                    # 到期，含對手回合中觸發者）、next_turn→
                    # pending（下個持有者回合開始生效、該回合
                    # 結束到期）、until_next_turn_end→temp+pending
                    # （本回合與下個自己回合皆可用）、空/permanent
                    # →cost_reduction（舊行為永久）。未知 duration
                    # 字串保守視為本回合，不再靜默當永久高估。
                    # 疊加規則：同軌/跨軌皆加算（_effective_cost
                    # 下限 0），到期只清 temp 軌、pending 轉入
                    # temp 時與既有 temp 加算，不覆蓋。減費綁
                    # 觸發當下手牌實例，之後抽進的牌不受影響。
                    # filter_type 與 filter_cost/min/max（印刷
                    # 費用）同時過濾。
                    ftype = act.get("filter_type", "")
                    duration = act.get("duration", "") or ""
                    keys = {
                        "until_end_of_turn": ("cost_reduction_temp",),
                        "this_turn": ("cost_reduction_temp",),
                        "end_of_turn": ("cost_reduction_temp",),
                        "until_end_of_opponent_turn":
                            ("cost_reduction_temp",),
                        "next_turn": ("cost_reduction_next_pending",),
                        "next_own_turn": ("cost_reduction_next_pending",),
                        "until_next_turn_end": (
                            "cost_reduction_temp",
                            "cost_reduction_next_pending"),
                        "permanent": ("cost_reduction",),
                        "": ("cost_reduction",),
                    }.get(duration, ("cost_reduction_temp",))
                    # Step72B cost_increase_hand：費用+N 以負
                    # 減費同軌道表示，target 決定陣營手牌。
                    side = opp if target == "opp_leader" else p
                    delta = -val if atype == "cost_increase_hand" \
                        else val
                    new_hand = []
                    for c in self.hands[side]:
                        if target == "just_added_hand" and c not in \
                                getattr(self, "_last_added_hand", []):
                            new_hand.append(c)
                            continue
                        if self._card_filter_ok(act, c):
                            c = dict(c)
                            for key in keys:
                                c[key] = int(c.get(key, 0)) + delta
                        new_hand.append(c)
                    self.hands[side] = new_hand
                elif atype in ("cost_reduce_self", "set_cost_self"):
                    # Step87 手牌觸發時實際累積減費；fanfare 靜態
                    # 分支仍由 _effective_cost 讀取（trigger 區分，
                    # 避免打出時重複扣減）
                    if trigger.startswith("hand_"):
                        if atype == "cost_reduce_self":
                            card["cost_reduction"] = int(
                                card.get("cost_reduction", 0)) + val
                        else:
                            card["cost"] = val
                elif atype == "gain_max_hp":
                    self.max_hp_leader[p] += val
                    self.hp[p] += val
                elif atype == "gain_evidence":
                    self.evidence_count[p] += val
                elif atype == "gain_ep":
                    # Step34A：EP 回復，上限 2（初始值/encode /2）
                    # Step35A：下限 0，負 value（LLM 異常輸出）
                    # 不使 EP/SEP 變負數污染 encode
                    self.ep[p] = max(0, min(2, self.ep[p] + val))
                elif atype == "gain_sep":
                    self.sep[p] = max(0, min(2, self.sep[p] + val))
                elif atype in ("evolve_follower",
                               "super_evolve_follower"):
                    # 效果自動進化：不耗 EP/SEP、不觸發進化時/
                    # 超進化時關鍵字分支（研究確認兩者分開）
                    sup = atype == "super_evolve_follower"
                    for side, f in targets("chosen_my_follower"):
                        # Step75：已進化者不可再（超）進化
                        # （原效果超進化可疊加+5/+5）
                        if f.evolved or getattr(
                                f, "cannot_evolve", False):
                            continue
                        gain = 3 if sup else 2
                        f.atk += gain; f.hp += gain; f.max_hp += gain
                        if not getattr(f, "attacked_this_turn", False):
                            f.can_attack = True
                        f.evolved = True
                        self._apply_evo_form(f)
                        if sup:
                            f.super_evolved = True
                            f.immune_turn = True
                            self.has_super_evolved[side] = True
                        self.evolve_count[side] += 1
                        self._fire_board_triggers(
                            side, "ally_evolved",
                            context_follower=f)
                elif atype == "reanimate":
                    # 亡者召還：墓地原始消費<=value 且最高者隨機
                    for _ in range(max(1, sec)):
                        if self._board_full(p):
                            break
                        pool = [c for c in self.graveyard_cards[p]
                                if c.get("type") == "follower"
                                and int(c.get("cost", 0) or 0) <= val]
                        if pool:
                            top = max(int(c.get("cost", 0) or 0)
                                      for c in pool)
                            pool = [c for c in pool
                                    if int(c.get("cost", 0) or 0) == top]
                            chosen = pool[self.rng.randrange(len(pool))]
                            self.graveyard_cards[p].remove(chosen)
                            self.graveyard[p] = max(
                                0, self.graveyard[p] - 1)
                            tpl = dict(chosen)
                        else:
                            # 無墓地身分（感知/舊狀態）：N/N 近似
                            if self.graveyard[p] <= 0:
                                break
                            self.graveyard[p] -= 1
                            tpl = {"id": "reanimate", "name": "亡者召還",
                                   "type": "follower", "cost": val,
                                   "atk": max(1, val),
                                   "hp": max(1, val), "keywords": []}
                        new_f = Follower(tpl, summon_sick=True)
                        self.boards[p].append(new_f)
                        self._record_follower_entered(p, new_f)
                elif atype == "destroy_amulet":
                    # 護符無完整實體：以 amulet_count/土之印計數近似
                    # Step72B：self=自己護符（策動自毀）；任一
                    # 指定優先破壞敵方護符；隨機任一依護符數
                    # 比例抽陣營（原版 self/任一誤作雙方全拆）。
                    if target in ("chosen_my_follower",
                                  "random_my_follower",
                                  "all_my_followers", "self"):
                        sides = [p]
                    elif target in ("chosen_opp_follower",
                                    "random_opp_follower",
                                    "all_opp_followers"):
                        sides = [opp]
                    elif target == "chosen_any_follower":
                        sides = [opp] if (self.amulet_count[opp]
                                          + self.earth_sigils[opp]
                                          ) else [p]
                    elif target == "random_follower":
                        total_p = self.amulet_count[p] \
                            + self.earth_sigils[p]
                        total_o = self.amulet_count[opp] \
                            + self.earth_sigils[opp]
                        if total_p + total_o == 0:
                            sides = []
                        else:
                            sides = [opp if self.rng.randrange(
                                total_p + total_o) < total_o else p]
                    else:
                        # Step74：無 target 安全預設只拆自己
                        sides = [p]
                    for side in sides:
                        total = self.amulet_count[side] \
                            + self.earth_sigils[side]
                        n = total if str(target).startswith("all") \
                            else min(total, max(
                                1, int(act.get("target_count", 1))))
                        # Step72B：已知身分護符優先被破壞並觸發
                        # 其謝幕曲、進墓地（原版只扣計數）；
                        # 其次土之印，最後未知計數。
                        while n > 0 and self.amulet_entities[side]:
                            # Step74：self 自毀拆自身實體（以
                            # 執行中卡片身分比對），非最後登記
                            _idx = len(self.amulet_entities[side]) - 1
                            if target == "self":
                                for _i, _e in enumerate(
                                        self.amulet_entities[side]):
                                    if _e["card"] is card:
                                        _idx = _i
                                        break
                            entity = self.amulet_entities[side].pop(
                                _idx)
                            self.amulet_count[side] = max(
                                0, self.amulet_count[side] - 1)
                            self.graveyard[side] += 1
                            self.graveyard_cards[side].append(
                                entity["card"])
                            if entity["card"] in \
                                    self.pending_act[side]:
                                self.pending_act[side].remove(
                                    entity["card"])
                            n -= 1
                            self.execute_compiled_branches(
                                entity["card"],
                                trigger="last_words", owner=side)
                        cut_sigil = min(self.earth_sigils[side], n)
                        self.earth_sigils[side] -= cut_sigil
                        self.amulet_count[side] = max(
                            0, self.amulet_count[side] - (n - cut_sigil))
                elif atype == "remove_keyword" and kw:
                    for _side, f in targets("chosen_opp_follower"):
                        f.remove_keyword(kw)
                elif atype == "silence":
                    # Step72B 沉默（與編譯器約定 action 名稱）：
                    # 預設指定敵方從者，target 可隨機/全體/我方。
                    for _side, f in targets("chosen_opp_follower"):
                        f.silence(act.get("duration", ""))
                elif atype == "swap_hands":
                    # Step72B 交換手牌（與編譯器約定）：雙方手牌
                    # 整體互換；費用修正/增幅綁卡片實例隨牌移動。
                    self.hands[p], self.hands[opp] = \
                        self.hands[opp], self.hands[p]
                    # Step74：交換後奧義計數自新持有者進手起算
                    self.hands[p] = [self._stamp_skybound(c, p)
                                     for c in self.hands[p]]
                    self.hands[opp] = [self._stamp_skybound(c, opp)
                                       for c in self.hands[opp]]
                elif atype == "gain_rally":
                    # Step72B 連携數+N（編譯器約定）
                    self.rally_count[p] += val
                    self.rally_this_turn[p] += val
                elif atype == "gain_faith":
                    self.faith_count[p] += val

                # --- Step87 新 actions ---
                elif atype == "gain_emblem":
                    side = opp if act.get("side") == "opp" else p
                    emblem = {
                        "id": "emblem",
                        "name": "紋章：" + str(
                            act.get("token_name") or card.get("name")),
                        "type": "amulet", "cost": 0, "atk": 0,
                        "hp": 0, "keywords": [],
                        "effects_v2": {
                            "target_mode": "none", "keywords": [],
                            "is_emblem": True,
                            "branches": act.get(
                                "emblem_branches") or []},
                    }
                    cd = int(act.get("emblem_countdown", -1))
                    if cd >= 0:
                        emblem["countdown"] = cd
                    self.emblems[side].append(emblem)
                elif atype == "remove_emblems":
                    sides = ([opp] if act.get("side") == "opp"
                             else [p] if act.get("side") == "my"
                             else [p, opp])
                    for side in sides:
                        self.emblems[side] = [
                            e for e in self.emblems[side]
                            if act.get("filter_name")
                            and act["filter_name"] not in e.get(
                                "name", "")]
                elif atype == "banish_amulet":
                    sides = ([opp] if act.get("side") == "opp"
                             else [p] if act.get("side") == "my"
                             else [p, opp])
                    for side in sides:
                        # 消失：不觸發謝幕曲、不進墓地
                        self.amulet_count[side] = max(
                            0, self.amulet_count[side]
                            - len(self.amulet_entities[side]))
                        self.amulet_entities[side] = []
                        if act.get("filter_trait") == "證據":
                            self.evidence_count[side] = 0
                elif atype == "adjust_countdown":
                    # target=self：自身護符/紋章；filter_name：同名；
                    # all_my_followers：自己全部護符；side=opp 敵方
                    sides = [opp] if act.get("side") == "opp" else [p]
                    for side in sides:
                        for entity in list(
                                self.amulet_entities[side]):
                            if target == "self" and entity[
                                    "card"] is not card:
                                continue
                            if act.get("filter_name") and act[
                                    "filter_name"] not in entity[
                                    "card"].get("name", ""):
                                continue
                            if entity.get("countdown") is not None:
                                entity["countdown"] += val
                                if entity["countdown"] <= 0:
                                    self.amulet_entities[side].remove(
                                        entity)
                                    self.amulet_count[side] = max(
                                        0, self.amulet_count[side] - 1)
                                    self.graveyard[side] += 1
                                    self.graveyard_cards[
                                        side].append(entity["card"])
                                    if entity["card"] in \
                                            self.pending_act[side]:
                                        self.pending_act[side].remove(
                                            entity["card"])
                                    self.execute_compiled_branches(
                                        entity["card"],
                                        trigger="last_words",
                                        owner=side)
                        for emblem in list(self.emblems[side]):
                            if target == "self" and emblem is not card:
                                continue
                            if act.get("filter_name") and act[
                                    "filter_name"] not in emblem.get(
                                    "name", ""):
                                continue
                            if emblem.get("countdown") is not None:
                                emblem["countdown"] += val
                                if emblem["countdown"] <= 0:
                                    self._expire_emblem(side, emblem)
                elif atype == "distribute_damage":
                    # 分配總量：貪婪最優近似——先擊殺可擊殺者
                    # （低血優先），餘量打最高攻者/主戰者
                    remaining = val
                    pool = [(opp, f) for f in self.boards[opp]
                            if f.hp > 0]
                    include_leader = target in (
                        "all_opp_followers_and_leader",
                        "all_followers_and_leaders")
                    while remaining > 0 and pool:
                        killable = [x for x in pool
                                    if x[1].hp <= remaining]
                        if killable:
                            side_f = min(
                                killable,
                                key=lambda x: (x[1].hp, -x[1].atk))
                            dmg = side_f[1].hp
                        else:
                            side_f = max(pool, key=lambda x: x[1].atk)
                            dmg = remaining
                        dealt = self._damage_follower(
                            side_f[0], side_f[1], dmg)
                        remaining -= dmg if dealt or dmg else dmg
                        pool = [(sd, f) for sd, f in pool
                                if f.hp > 0]
                        if dealt == 0 and dmg > 0:
                            break  # 免傷/障壁避免無限迴圈
                    if remaining > 0 and include_leader:
                        self._damage_leader(opp, remaining)
                    self._cleanup_dead_followers(p)
                    self._cleanup_dead_followers(opp)
                elif atype == "swap_atk_hp":
                    if self_follower is not None:
                        self_follower.atk, self_follower.hp = (
                            self_follower.hp, self_follower.atk)
                        self_follower.max_hp = max(
                            self_follower.max_hp, self_follower.hp)
                    else:
                        card["atk"], card["hp"] = (
                            int(card.get("hp", 0) or 0),
                            int(card.get("atk", 0) or 0))
                elif atype == "add_to_deck":
                    for _ in range(max(1, val)):
                        gen = self._generated_card(act)
                        if int(act.get("generated_cost", -1)) >= 0:
                            gen["cost"] = int(act["generated_cost"])
                        self.decks[p].append(gen)
                    self.rng.shuffle(self.decks[p])
                elif atype == "buff_hand_follower":
                    for c in self.hands[p]:
                        if c.get("type") == "follower" and \
                                self._card_filter_ok(act, c):
                            c["atk"] = max(0, int(
                                c.get("atk", 0) or 0) + val)
                            c["hp"] = int(c.get("hp", 0) or 0) + sec
                elif atype == "gain_keyword_hand":
                    # just_added_hand 目標優先
                    pool = (list(getattr(self, "_last_added_hand", []))
                            if target == "just_added_hand"
                            else [c for c in self.hands[p]
                                  if self._card_filter_ok(act, c)])
                    for c in pool:
                        if c in self.hands[p] and kw:
                            kws = list(c.get("keywords") or [])
                            if kw not in kws:
                                kws.append(kw)
                            c["keywords"] = kws
                            v2c = dict(c.get("effects_v2") or {})
                            vk = list(v2c.get("keywords") or [])
                            if kw not in vk:
                                vk.append(kw)
                            v2c["keywords"] = vk
                            c["effects_v2"] = v2c
                elif atype == "copy_opp_deck_to_hand":
                    pool = list(self.decks[opp])
                    self.rng.shuffle(pool)
                    seen, copied = set(), []
                    for c in pool:
                        if c.get("name") in seen:
                            continue
                        seen.add(c.get("name"))
                        copied.append(c)
                        if len(copied) >= val:
                            break
                    self._last_added_hand = []
                    for c in copied:
                        if len(self.hands[p]) < MAX_HAND:
                            nc = self._stamp_skybound(
                                self._reset_cost_mods(dict(c)), p)
                            self.hands[p].append(nc)
                            self._last_added_hand.append(nc)
                elif atype == "gain_combo":
                    self.combo_count[p] += val
                elif atype == "halve_opp_max_hp":
                    self.max_hp_leader[opp] = max(
                        1, self.max_hp_leader[opp] // 2)
                    self.hp[opp] = min(
                        self.hp[opp], self.max_hp_leader[opp])
                elif atype == "set_leader_max_hp":
                    side = opp if act.get("side") == "opp" else p
                    if val > 0:
                        self.max_hp_leader[side] = val
                        self.hp[side] = min(
                            self.hp[side], val)
                    else:
                        # 負值：生命上限 -|val|
                        self.max_hp_leader[side] = max(
                            1, self.max_hp_leader[side] + val)
                        self.hp[side] = min(
                            self.hp[side], self.max_hp_leader[side])
                elif atype == "banish_deck_cards":
                    self.decks[p] = [
                        c for c in self.decks[p]
                        if not self._card_filter_ok(act, c)]
                elif atype == "destroy_same_name_opp":
                    got = targets("chosen_opp_follower")
                    if got:
                        name = got[0][1].name
                        for f in list(self.boards[opp]):
                            if f.name == name and not getattr(
                                    f, "cannot_be_destroyed_by_effects",
                                    False) and not self._is_invincible(
                                    opp, f):
                                f.hp = 0
                        self._cleanup_dead_followers(opp)
                elif atype == "buff_deck_followers":
                    new_deck = []
                    for c in self.decks[p]:
                        if c.get("type") == "follower":
                            c = dict(c)
                            c["atk"] = max(0, int(
                                c.get("atk", 0) or 0) + val)
                            c["hp"] = int(c.get("hp", 0) or 0) + sec
                        new_deck.append(c)
                    self.decks[p] = new_deck
                elif atype == "gain_graveyard":
                    self.graveyard[p] += val
                elif atype == "fuse":

                    fodder = [i for i, c in enumerate(self.hands[p])
                              if c.get("type") == "follower"]
                    fodder.sort(key=lambda i: self._effective_cost(self.hands[p][i]))
                    _fused = fodder[:val]
                    for idx in sorted(_fused, reverse=True):
                        self.graveyard_cards[p].append(
                            self.hands[p].pop(idx))
                        self.graveyard[p] += 1
                    # Step74：只計實際消耗素材
                    self.fusion_count[p] += len(_fused)
                    if _fused:
                        self._fire_board_triggers(
                            p, "fusion_performed", context_card=card)
        return executed_count

    def _execute_legacy_effects(self, card: dict, t_idx: int):
        p, opp = self.active, 1 - self.active
        eff = card.get("effects", {})
        self._draw_cards(p, int(eff.get("draw", 0)))
        self._damage_leader(opp, int(eff.get("dmg_face", 0)))
        self._ensure_state()
        self.hp[p] = min(self.max_hp_leader[p], self.hp[p] + eff.get("heal", 0))
        if eff.get("ramp", 0) and self.max_pp[p] < 10:
            self.max_pp[p] += 1
        dmg_f = eff.get("dmg_follower", 0)
        if dmg_f > 0:
            # Step72B：舊版傷害同樣受障壁/免傷與受傷觸發約束
            if 2 <= t_idx <= 6 and (t_idx - 2) < len(self.boards[opp]):
                self._damage_follower(
                    opp, self.boards[opp][t_idx - 2], dmg_f)
            elif card.get("target") == "none":
                for f in list(self.boards[opp]):
                    self._damage_follower(opp, f, dmg_f)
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
            # Step87 融合近似：打出融合卡時若手牌有素材，
            # 自動融合 1 張（消耗素材、fused_count+1、觸發
            # hand_fusion/fusion_performed/amulet_fusion）。
            _fv2 = card.get("effects_v2") or {}
            if _fv2.get("fusion_target"):
                _target = str(_fv2["fusion_target"])
                _mat_idx = None
                for _i, _c in enumerate(self.hands[p]):
                    if _target == "卡片":
                        _mat_idx = _i
                        break
                    if _target == "護符卡" and (
                            _c.get("type") == "amulet"
                            or self._trait_ok(_c, "證據")):
                        _mat_idx = _i
                        break
                    if self._trait_ok(_c, _target):
                        _mat_idx = _i
                        break
                if _mat_idx is not None:
                    _mat = self.hands[p].pop(_mat_idx)
                    self.graveyard[p] += 1
                    self.graveyard_cards[p].append(_mat)
                    card = dict(card)
                    card["fused_count"] = int(
                        card.get("fused_count", 0)) + 1
                    self.fusion_count[p] += 1
                    self.execute_compiled_branches(
                        card, trigger="hand_fusion", owner=p,
                        context_card=_mat)
                    self._fire_board_triggers(
                        p, "fusion_performed", context_card=card)
                    if _mat.get("type") == "amulet" or \
                            self._trait_ok(_mat, "證據"):
                        self._fire_board_triggers(
                            p, "amulet_fusion", context_card=card)

            if c_type == "spell" and self._is_emblem_card(card):
                # Step74：紋章型法術登記常駐，不進墓地
                self.emblems[p].append(card)
            elif c_type == "spell":
                self.graveyard[p] += 1
                self.graveyard_cards[p].append(card)
                self._apply_spellboost_to_hand(p, 1)
            if c_type == "amulet":
                # Step72B：紋章不佔格/不計護符；土之印只計
                # earth_sigils（fanfare 執行時 +1），原版同時
                # amulet_count+1 使護符數重複計 2。
                # 一般/倒數護符登記實體供倒數/謝幕曲/回合觸發。
                _v2 = card.get("effects_v2") or {}
                if self._is_emblem_card(card):
                    self.emblems[p].append(card)
                elif _v2.get("is_earth_sigil") or card.get(
                        "is_earth_sigil"):
                    # Step74：v2.is_earth_sigil 由 execute
                    # fanfare 加計；僅 card 旗標（v2 未標）
                    # 時在此加計不漏、不重複。
                    if not _v2.get("is_earth_sigil"):
                        self.earth_sigils[p] += 1
                else:
                    self.amulet_count[p] += 1
                    self.amulet_entities[p].append({
                        "card": card,
                        "countdown": self._card_countdown(card)})
            # Step70 連擊含本卡：fanfare 判定前先計數
            self.combo_count[p] += 1

            summoned_follower = None
            if c_type == "follower" and not self._board_full(p):
                summoned_follower = Follower(card, summon_sick=True)
                self.boards[p].append(summoned_follower)
                # Step71：先登記進場歷史並觸發 self_entered；
                # fanfare 入場曲隨後執行，ally entered 維持
                # fanfare 後觸發的既有順序。
                self._record_follower_entered(
                    p, summoned_follower, fire_ally=False)
            # 策動近似（Step25B）：護符/法術的 act 能力於下個自己
            # 回合開始自動觸發，扣 act_cost PP 且經價值閘門；
            # 未觸發/可重複者保留佇列。從者 act 在場每回合開始
            # 同樣經 _try_act 觸發。無主動策動動作編碼為近似。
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
            if summoned_follower is not None:
                self._fire_entered_triggers(p, summoned_follower)
            # Step70 使用法術/卡片觸發（場上既有從者）
            if self._trigger_depth < 8:
                self._trigger_depth += 1
                try:
                    for f in list(self.boards[p]):
                        if f is summoned_follower or f.hp <= 0:
                            continue
                        if c_type == "spell":
                            self.execute_compiled_branches(
                                f.card_data, trigger="spell_played",
                                owner=p, self_follower=f,
                                context_card=card)
                        self.execute_compiled_branches(
                            f.card_data, trigger="card_played",
                            owner=p, self_follower=f,
                            context_card=card)
                    # Step74：護符/紋章同樣接收使用觸發
                    self._ensure_state()
                    for _trig in (("spell_played", "card_played")
                                  if c_type == "spell"
                                  else ("card_played",)):
                        for entity in list(self.amulet_entities[p]):
                            self.execute_compiled_branches(
                                entity["card"], trigger=_trig,
                                owner=p, context_card=card)
                        for emblem in list(self.emblems[p]):
                            self.execute_compiled_branches(
                                emblem, trigger=_trig, owner=p,
                                context_card=card)
                finally:
                    self._trigger_depth -= 1

        elif 117 <= action <= 121:
            self.ep[p] -= 1
            self.evolved_this_turn[p] = True
            f = self.boards[p][action - 117]
            f.atk += 2
            f.hp += 2
            f.max_hp += 2
            if not getattr(f, "attacked_this_turn", False):
                f.can_attack = True
            f.evolved = True
            self._apply_evo_form(f)
            self.evolve_count[p] += 1
            self.execute_compiled_branches(f.card_data, trigger="evolve", owner=p, self_follower=f)
            self._fire_board_triggers(
                p, "ally_evolved", context_follower=f)

        elif 122 <= action <= 126:
            self.sep[p] -= 1
            self.evolved_this_turn[p] = True
            self.has_super_evolved[p] = True
            f = self.boards[p][action - 122]
            f.atk += 3
            f.hp += 3
            f.max_hp += 3
            if not getattr(f, "attacked_this_turn", False):
                f.can_attack = True
            f.immune_turn = True
            f.evolved = True
            f.super_evolved = True
            self._apply_evo_form(f)
            self.evolve_count[p] += 1
            # Step75 官方規則：超進化同時觸發【進化時】與
            # 【超進化時】（原只觸發超進化時，進化效果遺失）
            _v2 = f.card_data.get("effects_v2") or {}
            if _v2:
                self.execute_compiled_branches(f.card_data, trigger="evolve", owner=p, self_follower=f)
                self.execute_compiled_branches(f.card_data, trigger="super_evolve", owner=p, self_follower=f)
                # legacy sevo_face fallback：v2 無 super_evolve
                # 分支時不漏傷（有分支時已由分支結算不重複）
                if f.sevo_face and not any(
                        b.get("trigger") == "super_evolve"
                        for b in _v2.get("branches", [])):
                    self._damage_leader(opp, f.sevo_face)
            else:
                self._damage_leader(opp, f.sevo_face)
            self._fire_board_triggers(
                p, "ally_evolved", context_follower=f)

        elif 127 <= action <= 156:
            rel = action - 127
            atk_idx, tgt_idx = rel // 6, rel % 6
            attacker = self.boards[p][atk_idx]
            attacker.can_attack = False
            attacker.attacked_this_turn = True
            # Step72B：潛伏攻擊後失去（原版永久不可被攻擊）
            attacker.ambush = False

            defender = (self.boards[opp][tgt_idx - 1]
                        if tgt_idx > 0 else None)
            attacker.attacks_used = getattr(
                attacker, "attacks_used", 0) + 1
            if tgt_idx == 0:
                self.attacked_leader_this_turn[p] = True
            self._fire_board_triggers(
                p, "ally_attack", context_follower=attacker)
            if defender is not None:
                self.execute_compiled_branches(
                    attacker.card_data, trigger="clash", owner=p,
                    self_follower=attacker,
                    context_follower=defender)
                self.execute_compiled_branches(
                    defender.card_data, trigger="clash", owner=opp,
                    self_follower=defender,
                    context_follower=attacker)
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
            # Step74 幽靈戰鬥防護：strike/attacked 觸發使任一
            # 戰鬥者離場（回手/放逐/變身/奪取）即中止戰鬥，
            # 不再造成傷害/反擊。
            if attacker not in self.boards[p] or (
                    defender is not None
                    and defender not in self.boards[opp]):
                self._cleanup_dead_followers(p)
                self._cleanup_dead_followers(opp)
            elif attacker.hp <= 0:
                self._cleanup_dead_followers(p)
                if defender is not None and defender.hp <= 0:
                    self._cleanup_dead_followers(opp)
            elif tgt_idx == 0:
                self._damage_leader(opp, attacker.atk)
                if attacker.drain:
                    self.hp[p] = min(self.max_hp_leader[p],
                                     self.hp[p] + attacker.atk)
            elif defender is None or defender.hp <= 0:
                # Step23: strike/attacked 已擊殺 defender，不幽靈反擊，
                # 補 strike_destroy；drain 依實際傷害（0）不回復。
                defender_died = defender is not None
                # Step75：超進化追擊1傷含攻擊時能力破壞，
                # 綁超進化身分（原只綁 immune_turn 戰鬥擊殺）
                if defender_died and getattr(
                        attacker, "super_evolved", False) \
                        and not getattr(attacker, "silenced", False):
                    self._damage_leader(opp, 1)
                self._cleanup_dead_followers(p)
                self._cleanup_dead_followers(opp)
                if defender_died and attacker.hp > 0:
                    self.execute_compiled_branches(
                        attacker.card_data, trigger="strike_destroy",
                        owner=p, self_follower=attacker)
            else:
                dealt = self._damage_follower(
                    opp, defender, attacker.atk)
                if attacker.drain and dealt > 0:
                    self.hp[p] = min(self.max_hp_leader[p],
                                     self.hp[p] + dealt)
                if not self._is_invincible(p, attacker):
                    self._damage_follower(p, attacker, defender.atk)
                    if defender.bane and dealt > 0:
                        attacker.hp = 0
                if attacker.bane and dealt > 0 \
                        and not self._is_invincible(opp, defender):
                    defender.hp = 0
                defender_died = defender.hp <= 0
                if defender_died and getattr(
                        attacker, "super_evolved", False) \
                        and not getattr(attacker, "silenced", False):
                    self._damage_leader(opp, 1)

                self._cleanup_dead_followers(p)
                self._cleanup_dead_followers(opp)
                if defender_died and attacker.hp > 0:
                    self.execute_compiled_branches(
                        attacker.card_data, trigger="strike_destroy",
                        owner=p, self_follower=attacker)
            # Step87 多次攻擊（attack_count，含雙重/三重）
            if (attacker.hp > 0
                    and getattr(attacker, "attacks_used", 1)
                    < getattr(attacker, "attack_count", 1)):
                attacker.extra_attack_used = True
                attacker.can_attack = True
                attacker.attacked_this_turn = False

        elif action == 157:
            self.cur_pp[p] += 1
            self.extra_pp_used[0 if self.turn <= 5 else 1] = True

        elif action == 158:
            self._fire_hand_triggers(p, "hand_end_of_turn")
            for f in list(self.boards[p]):
                self.execute_compiled_branches(f.card_data, trigger="end_of_turn", owner=p, self_follower=f)
                f.immune_turn = False
            for f in list(self.boards[opp]):
                self.execute_compiled_branches(f.card_data, trigger="opp_end_of_turn", owner=opp, self_follower=f)
            # Step72B：護符/紋章的回合結束觸發（原版只有從者）
            self._ensure_state()
            for entity in list(self.amulet_entities[p]):
                self.execute_compiled_branches(
                    entity["card"], trigger="end_of_turn", owner=p)
            for emblem in list(self.emblems[p]):
                self.execute_compiled_branches(
                    emblem, trigger="end_of_turn", owner=p)
            for entity in list(self.amulet_entities[opp]):
                self.execute_compiled_branches(
                    entity["card"], trigger="opp_end_of_turn",
                    owner=opp)
            for emblem in list(self.emblems[opp]):
                self.execute_compiled_branches(
                    emblem, trigger="opp_end_of_turn", owner=opp)
            for side in (p, opp):
                for f in self.boards[side]:
                    f.remove_temp_effects()
                self._cleanup_dead_followers(side)
            # Step26B 本回合減費到期：任一玩家回合結束皆清
            # 雙方 temp。until_end_of_turn 在對手回合中觸發
            # （謝幕曲/敵方回合效果）者於對手回合結束到期，
            # 不再保留至持有者下回合整回合（Step25 近似修正）。
            # end_of_turn/opp_end_of_turn 觸發在本步先執行，
            # 其授予的本回合減費同回合結束即到期。
            self._expire_cost_temp(p)
            self._expire_cost_temp(opp)

            self.combo_count[p] = 0
            self._ensure_state()
            self.rally_this_turn[p] = 0
            # Step87 上回合攻擊主戰者歷史 + 本回合事件重置
            self.prev_attacked_leader[p] = bool(
                self.attacked_leader_this_turn[p])
            self.attacked_leader_this_turn[p] = False
            self.amulet_acted_this_turn[p] = 0
            self.evidence_acted_this_turn[p] = 0
            self.active = opp
            if self.active == 0:
                self.turn += 1
            if self.max_pp[self.active] < 10:
                self.max_pp[self.active] += 1
            # Step23: reduce_opp_pp 的下回合鎖定在此生效並清除
            self.cur_pp[self.active] = max(
                0, self.max_pp[self.active]
                - self.pp_lock_next[self.active])
            self.pp_lock_next[self.active] = 0

            # Step75：新回合重置耗點進化次數；超進化免傷
            # 旗標依控制者回合刷新（編碼通道用，真相為
            # _is_invincible 衍生判定）
            self.evolved_this_turn[self.active] = False
            for f in self.boards[self.active]:
                f.can_attack = True
                f.can_face = True
                f.extra_attack_used = False
                f.attacks_used = 0
                f.entered_this_turn = False
                f.attacked_this_turn = False
                f.immune_turn = bool(getattr(
                    f, "super_evolved", False)
                    and not getattr(f, "silenced", False))

            if self.decks[self.active] and len(self.hands[self.active]) < MAX_HAND:
                # Step72B：回合抽牌同樣觸發 card_drawn
                self._draw_cards(self.active, 1)
            elif not self.decks[self.active]:
                self.hp[self.active] = 0

            # 回合開始（近似順序：PP 回復+抽牌後）：下回合減費
            # 生效、證據累積、策動待觸發、場上 start_of_turn/act、
            # 敵方 opp_start。
            # Step28A（Gemini #5）：抽乾牌庫判負（或回合結束效果
            # 已致死）後不再跑回合開始觸發，避免死者 start_of_turn
            # 直傷翻盤；終局 winner 由下方統一判定。
            a, o = self.active, 1 - self.active
            if self.hp[a] > 0 and self.hp[o] > 0:
                # Step87 每回合一次重置（持有者回合）+ 紋章倒數
                self.once_per_turn_used = {
                    k for k in self.once_per_turn_used
                    if k[0] != a}
                for emblem in list(self.emblems[a]):
                    if emblem.get("countdown") is not None:
                        emblem["countdown"] -= 1
                        if emblem["countdown"] <= 0:
                            self._expire_emblem(a, emblem)
                self._activate_next_cost(a)
                self.evidence_count[a] += 1
                pending, self.pending_act[a] = self.pending_act[a], []
                for act_card in pending:
                    # Step25B 策動：扣 act_cost PP、價值閘門；未觸發
                    # （PP 不足/不划算）或可重複者保留待下回合再試，
                    # 非重複且已觸發者消耗（護符本體未建模，近似）。
                    done = self._try_act(act_card, owner=a)
                    v2 = act_card.get("effects_v2") or {}
                    repeatable = any(
                        br.get("act_repeatable")
                        for br in v2.get("branches", [])
                        if br.get("trigger") == "act")
                    if done == 0 or repeatable:
                        self.pending_act[a].append(act_card)
                # Step72B 倒數護符：持有者回合開始倒數-1，
                # 歸零破壞並觸發謝幕曲、進墓地、移除策動佇列。
                for entity in list(self.amulet_entities[a]):
                    if entity.get("countdown") is None:
                        continue
                    entity["countdown"] -= 1
                    if entity["countdown"] > 0:
                        continue
                    self.amulet_entities[a].remove(entity)
                    self.amulet_count[a] = max(
                        0, self.amulet_count[a] - 1)
                    self.graveyard[a] += 1
                    self.graveyard_cards[a].append(entity["card"])
                    if entity["card"] in self.pending_act[a]:
                        self.pending_act[a].remove(entity["card"])
                    self.execute_compiled_branches(
                        entity["card"], trigger="last_words",
                        owner=a)
                for f in list(self.boards[a]):
                    if f.hp > 0:
                        self.execute_compiled_branches(
                            f.card_data, trigger="start_of_turn",
                            owner=a, self_follower=f)
                        self._try_act(f.card_data, owner=a, self_follower=f)
                # Step72B：護符/紋章回合開始觸發
                for entity in list(self.amulet_entities[a]):
                    self.execute_compiled_branches(
                        entity["card"], trigger="start_of_turn",
                        owner=a)
                for emblem in list(self.emblems[a]):
                    self.execute_compiled_branches(
                        emblem, trigger="start_of_turn", owner=a)
                for f in list(self.boards[o]):
                    if f.hp > 0:
                        self.execute_compiled_branches(
                            f.card_data, trigger="opp_start_of_turn",
                            owner=o, self_follower=f)
                for entity in list(self.amulet_entities[o]):
                    self.execute_compiled_branches(
                        entity["card"],
                        trigger="opp_start_of_turn", owner=o)
                for emblem in list(self.emblems[o]):
                    self.execute_compiled_branches(
                        emblem, trigger="opp_start_of_turn",
                        owner=o)

        if self.hp[0] <= 0 or self.hp[1] <= 0 or self.turn > 25:
            self.done = True
            # Step55 正反方對稱終局：同歸於盡（雙方血量<=0）
            # 與回合上限未分勝負皆和局（winner=-1，done=True
            # 區分未結束）；舊版同歸於盡判 player0 勝、超時
            # 判 player1 勝，獎勵不對稱且和局不存在。
            if self.hp[0] <= 0 and self.hp[1] <= 0:
                self.winner = -1
            elif self.hp[1] <= 0:
                self.winner = 0
            elif self.hp[0] <= 0:
                self.winner = 1
            else:  # turn > 25 未分勝負
                self.winner = -1
        return True

    def encode_structured_state(self, db: CardDatabase) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p, opp = self.active, 1 - self.active
        # Step 24: 單人模式血量 25 / 牌庫 45 超出訓練分布，
        # 比值夾在 [0,1] 避免 value 飽和至 -1（勝率顯示 0.0%）；
        # 一般對局數值不變，GLOBAL_DIM=18 契約不變。
        g_vec = np.array([
            self.turn / 15.0,
            min(1.0, max(0.0, self.hp[p] / 20.0)),
            min(1.0, max(0.0, self.hp[opp] / 20.0)),
            self.cur_pp[p] / 10.0,
            self.max_pp[p] / 10.0,
            self.ep[p] / 2.0,
            self.sep[p] / 2.0,
            len(self.hands[p]) / 9.0,
            len(self.hands[opp]) / 9.0,
            min(1.0, len(self.decks[p]) / 40.0),
            min(1.0, len(self.decks[opp]) / 40.0),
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
            # Step28C：手牌基準特徵快取（見 _HAND_FEATURE_CACHE
            # 說明）。命中時直接寫入列再覆寫即時費用，免
            # card_to_feature_vector 的快取鍵建構與向量複本；
            # 指紋不符/未命中走原路徑並更新快取。不同 db 物件
            # 分開快取（假 db/不同卡池不互相污染）。
            # 指紋不含 cost：vec[0] 隨即以即時費用覆寫。
            # Step29（Gemini 審查 Step28 #1）：指紋須涵蓋
            # card_to_feature_vector 實際讀取的全部輸入——effects
            # 內容（vec[9:16]）、effects_v2 的 keywords 與四旗標
            # （flags 以 v2 優先於卡片欄位）。只記 id(effects) 會
            # 漏掉同 dict 原地修改（compile/動態賦予）造成的
            # stale 向量。name/craft/card["flags"] 該函式不讀，
            # 不入指紋。
            _v2 = c.get("effects_v2") or {}
            fingerprint = (
                c.get("atk", 0), c.get("hp", 0),
                c.get("type"), tuple(c.get("keywords") or ()),
                # Step36：不 sorted——順序不同只會 cache miss
                # 重算，不會 stale；省每葉排序成本。
                tuple((c.get("effects") or {}).items()),
                tuple(_v2.get("keywords") or ()),
                tuple(bool(_v2.get(f, c.get(f, False))) for f in
                      ("untargetable", "immune_damage",
                       "cannot_attack", "double_attack")))
            cache_key = (id(db), id(c))
            hit = _HAND_FEATURE_CACHE.get(cache_key)
            if hit is not None and hit[0] is db and hit[1] is c \
                    and hit[2] == fingerprint:
                hand_mat[i] = hit[3]
            else:
                vec = db.card_to_feature_vector(c)
                if len(_HAND_FEATURE_CACHE) >= 16384:
                    _HAND_FEATURE_CACHE.clear()
                _HAND_FEATURE_CACHE[cache_key] = (
                    db, c, fingerprint, vec.copy())
                hand_mat[i] = vec
            hand_mat[i, 0] = self._effective_cost(c) / 10.0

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
