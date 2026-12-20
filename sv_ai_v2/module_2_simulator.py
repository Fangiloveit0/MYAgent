import copy
import zlib
import random
import re
import numpy as np
from config import (ACTION_SIZE, ENGAGE_ACTION_BASE,
                    FUSION_ACTION_BASE, ITEM_DIM, GLOBAL_DIM, MAX_HAND, MAX_BOARD,
                    class_identity_enabled, class_dropout_rate,
                    ROI_MAP, board_slot_boxes)
from module_1_database import CardDatabase
from token_stats import lookup_token
from effect_overrides import (apply_override,
                              find_override_by_name,
                              load_overrides)
from mulligan import mulligan_replace_indices
from card_vocab import card_index as _card_vocab_index
from effect_features import (board_category_channels,
                             branches_fingerprint,
                             has_enhance, has_fusion)

# Step111E/KI255：回合上限（訓練用人工上限，非官方規則——
# 官方無回合數上限，牌庫抽乾判負）。原 40 回合使回血/洗回
# 拖延牌組（如 Rabbit 主教）常在同血下被判和（實測主流
# 41-30-7）；40 張牌庫空過第 37 回合即抽乾，洗回>4 張才
# 拖過 40。提高至 60 讓官方抽乾規則自然分勝負，和局僅剩
# 雙方大量洗回且同血的極端局；步數上限同步 600->1000。
TURN_LIMIT = 60

# 線JW255：信仰開局實體（官方 specific_effect_type=4 原文：
# 「信仰值由0開始」+ 各自累積條件；牌組含對應卡時開局即在
# 領袖區，GameWith Faith 頁同載）。key=來源卡 card_id，
# value=(來源卡名, 累積觸發分支)。指定內 4 張（10354110
# 非指定不列，依 Nai 指定範圍定版）。
FAITH_SOURCES = {
    10614120: ("古老天槍‧賽瑟妮特", [
        {"trigger": "ally_evolved", "condition_type": "none",
         "actions": [{"action_type": "gain_faith", "value": 1}]}]),
    10624120: ("古老天劍‧伊朵梅塔", [
        {"trigger": "enhance_played", "condition_type": "none",
         "actions": [{"action_type": "gain_faith", "value": 1}]}]),
    10634120: ("古老天晶‧卡邇基登斯拉", [
        {"trigger": "ally_follower_entered",
         "condition_type": "none",
         "event_filter_name": "天晶的魔手",
         "actions": [{"action_type": "gain_faith", "value": 1}]}]),
    10664120: ("古老天書‧莉安托絲", [
        {"trigger": "ally_amulet_destroyed",
         "condition_type": "none",
         "actions": [{"action_type": "gain_faith", "value": 1}]}]),
}

# 線JW255：結晶（type2 護符形態）/激奏（type3 法術形態）
# 替代出牌形態。官方 API skill_text 不載關鍵字，形態與費用
# 在 specific_effect_card_info（cost=替代費用，2026-12-15
# 實抓 cht/ja/en 一致）。指定內共 10 張。PP 不足本體費用
# 且足替代費用時以替代形態打出（不動 ACTION 246：出牌槽
# t=0，替代效果皆無指定目標）。PP 足本體時能否自選替代
# 形態官方原文未查證，屬編碼語意變更，待 Nai 核准，未實作。
# value=(kind, alt_cost, countdown, branches)
def _crystallize(cd, name, atk, hp, engage=False):
    branches = [{"trigger": "last_words", "condition_type": "none",
                 "actions": [{"action_type": "summon_follower",
                              "value": atk, "secondary_value": 1,
                              "hp_value": hp, "side": "my",
                              "token_name": name}]}]
    if engage:
        branches.append(
            {"trigger": "act", "condition_type": "none",
             "act_cost": 1,
             "actions": [{"action_type": "adjust_countdown",
                          "target": "self", "value": -1}]})
    return ("crystallize", cd, branches)


ALT_FORMS = {
    10962120: (1,) + _crystallize(3, "奇蹟的月兔妖", 2, 1,
                                  engage=True),
    10662110: (1,) + _crystallize(3, "崇敬的塗抹者", 5, 3),
    10661110: (2,) + _crystallize(3, "崇奉的怯懦者", 4, 5),
    10952110: (2,) + _crystallize(4, "淵底上校", 4, 6),
    10663110: (1,) + _crystallize(3, "崇拜的聖騎士", 2, 4),
    10901110: (1, "accelerate", None, [
        {"trigger": "fanfare", "condition_type": "none",
         "actions": [{"action_type": "dmg_follower",
                      "target": "random_opp_follower",
                      "value": 2}]}]),
    10672110: (3, "accelerate", None, [
        {"trigger": "fanfare", "condition_type": "none",
         "actions": [{"action_type": "summon_follower",
                      "value": 2, "secondary_value": 2,
                      "hp_value": 1, "side": "my",
                      "token_name": "拙劣的人偶"}]}]),
    10671110: (2, "accelerate", None, [
        {"trigger": "fanfare", "condition_type": "none",
         "actions": [{"action_type": "summon_follower",
                      "value": 1, "secondary_value": 1,
                      "hp_value": 3, "side": "my",
                      "token_name": "粗劣的玩具"}]}]),
    10673110: (4, "accelerate", None, [
        {"trigger": "fanfare", "condition_type": "none",
         "actions": [{"action_type": "summon_follower",
                      "value": 3, "secondary_value": 1,
                      "hp_value": 4, "side": "my",
                      "token_name": "愚劣的兵器"}]}]),
    10844120: (3, "accelerate", None, [
        {"trigger": "fanfare", "condition_type": "none",
         "actions": [{"action_type": "ramp", "value": 1}]}]),
}
# ALT_FORMS 值正規化：(alt_cost, kind, countdown, branches)
ALT_FORMS = {k: (v[0], v[1], v[2], v[3])
             for k, v in ALT_FORMS.items()}
_ALT_FORM_NAMES = {
    "奇蹟的月兔妖": 10962120, "崇敬的塗抹者": 10662110,
    "崇奉的怯懦者": 10661110, "淵底上校": 10952110,
    "崇拜的聖騎士": 10663110,
    "邃古的獄卒": 10901110, "拙劣的人偶": 10672110,
    "粗劣的玩具": 10671110, "愚劣的兵器": 10673110,
    "金銀絢爛‧璐米歐兒＆雅爾貞特": 10844120,
}
_FAITH_NAMES = {v[0]: k for k, v in FAITH_SOURCES.items()}


def _card_source_id(card):
    for k in ("card_id", "id"):
        v = card.get(k)
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    name = str(card.get("name") or "")
    return _ALT_FORM_NAMES.get(name) or _FAITH_NAMES.get(name)

# 線D35：clone getattr 共享預設（僅讀/複製，勿原地改寫）
_EMPTY_SET = frozenset()
_EMPTY_DICT = {}

# Step111E：召喚用護符衍生物表（official_cht/ja 核對，分支內容
# 逐字照抄各卡本體覆寫；召喚不觸發入場曲，故只含常駐／謝幕曲
# 等觸發分支）。戰慄的海賊旗 90021210：倒數7；使用法術時倒數-1；
# 謝幕曲給予敵方主戰者2點傷害。新約‧黑之章 90074220：倒數1；
# 謝幕曲敵主戰者1傷，召喚白之章；新約‧白之章 90074210：倒數1；
# 謝幕曲回復自己主戰者1，召喚黑之章。月影指環 90064210：倒數1，
# 光紋；自己回合結束時己方護符≥3，全敵從者＋敵主戰者3傷。
AMULET_SUMMON_MAP = {
    "戰慄的海賊旗": {
        "countdown": 7,
        "effects_v2": {
            "target_mode": "none", "keywords": [], "branches": [
                {"trigger": "spell_played", "condition_type": "none",
                 "actions": [{"action_type": "adjust_countdown",
                              "target": "self", "value": -1}]},
                {"trigger": "last_words", "condition_type": "none",
                 "actions": [{"action_type": "dmg_face",
                              "target": "opp_leader", "value": 2}]}]}},
    "新約‧黑之章": {
        "countdown": 1, "cost": 3,
        "effects_v2": {
            "target_mode": "none", "keywords": [], "branches": [
                {"trigger": "last_words", "condition_type": "none",
                 "actions": [
                     {"action_type": "dmg_face",
                      "target": "opp_leader", "value": 1},
                     {"action_type": "summon_follower",
                      "filter_type": "amulet", "hp_value": 0,
                      "secondary_value": 1, "side": "my",
                      "token_name": "新約‧白之章", "value": 0}]}]}},
    "新約‧白之章": {
        "countdown": 1, "cost": 3,
        "effects_v2": {
            "target_mode": "none", "keywords": [], "branches": [
                {"trigger": "last_words", "condition_type": "none",
                 "actions": [
                     {"action_type": "heal",
                      "target": "my_leader", "value": 1},
                     {"action_type": "summon_follower",
                      "filter_type": "amulet", "hp_value": 0,
                      "secondary_value": 1, "side": "my",
                      "token_name": "新約‧黑之章", "value": 0}]}]}},
    "月影指環": {
        "countdown": 1,
        "effects_v2": {
            "target_mode": "none", "keywords": ["light_rune"],
            "branches": [
                {"trigger": "end_of_turn",
                 "condition_metric": "my_amulet_count",
                 "condition_op": ">=", "condition_threshold": 3,
                 "condition_type": "threshold",
                 "actions": [
                     {"action_type": "dmg_all_opp",
                      "target": "all_opp_followers", "value": 3},
                     {"action_type": "dmg_face",
                      "target": "opp_leader", "value": 3}]}]}},
}


# 線N254：具名生成/召喚護符本體 effects 查表快取（mtime 失效）。
# 原 summon amulet 只認 AMULET_SUMMON_MAP 4 張、_generated_card
# 護符只認神域的物證，其餘具名護符（魔女的鍊金釜/海蝕三叉戟/
# 理想鄉‧尼坎赫亞等策動護符）生成後 branches=[]、target_mode
# 遺失，legal_mask 永遠不給策動槽。override 本體條目即身分來源。
_AMULET_OVERRIDE_CACHE = {"mtime": None, "index": {}}


def _override_amulet_effects(name):
    """依卡名查 override 本體 effects（deepcopy），無則 None。"""
    if not name:
        return None
    import os as _os
    from effect_overrides import OVERRIDES_PATH, normalize_name
    try:
        mtime = _os.path.getmtime(OVERRIDES_PATH)
    except OSError:
        return None
    if _AMULET_OVERRIDE_CACHE["mtime"] != mtime:
        index = {}
        for entry in load_overrides():
            if entry.get("mode", "replace") != "replace":
                continue
            for n in entry.get("names") or []:
                index.setdefault(normalize_name(n), entry)
        _AMULET_OVERRIDE_CACHE.update(mtime=mtime, index=index)
    entry = _AMULET_OVERRIDE_CACHE["index"].get(normalize_name(name))
    if entry is None:
        return None
    effects = copy.deepcopy(entry.get("effects") or {})
    effects.setdefault("target_mode", "none")
    effects.setdefault("keywords", [])
    effects.setdefault("is_earth_sigil", False)
    effects.setdefault("branches", [])
    return effects

# Step 17：咒術增幅機制判定快取。_effective_cost 在 legal mask /
# encode 熱路徑反覆呼叫，原本每次掃 effects_v2 branches。
# 線B34：以 id(branches) 為鍵並保存 branches 參照防 id 重用
# （clone 共享 branches 定義、卡 dict 為複本）；branches
# 視為靜態（compile 重跑會產生新 list 物件）。
_SPELLBOOST_MECHANIC_CACHE: dict = {}
# Step22：靜態費用修正（cost_reduce_self/set_cost_self）掃描快取，
# 同上以 id(branches) 為鍵並保存參照防重用。
_COST_STATIC_CACHE: dict = {}
# 線LS255：爆能段門檻清單快取（鍵同上 id(branches)，
# branches 唯讀共享；_play_cost_preview 每 mask/step
# 逐手牌重掃 branches 找 enhance 段）。
_ENHANCE_TIERS_CACHE: dict = {}


def _cost_int(v) -> int:
    """線C33：費用欄位安全 int（原 _effective_cost 內 _ci，
    提升模組級免每呼叫建 closure；int 型別快路徑，
    bool/其他型別走原 int(v or 0) 語意）。"""
    if type(v) is int:
        return v
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0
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
# Step108A：_fanfare_target_filters 每呼叫重建的 target_mode ->
# 指定目標集合對照表（舊版每次建 5 個 set）；集合只讀作
# `in` 判定，改為模組常數 frozenset，語意不變。
_FANFARE_TARGET_WANT = {
    "opp_follower": frozenset({"chosen_opp_follower"}),
    "my_follower": frozenset({"chosen_my_follower",
                              "chosen_other_my_follower"}),
    # 線H10：任意從者指定（覆寫 target_mode 無此選項，
    # 由 fanfare chosen_any_follower 推導；槽位沿用
    # 敵 t=2..6 / 我 t=8..12 從者索引，不含護符）
    "any_follower": frozenset({"chosen_any_follower",
                               "chosen_other_any_follower",
                               "chosen_opp_follower",
                               "chosen_my_follower",
                               "chosen_other_my_follower"}),
    # Step102A：戰場卡片指定（target_mode 見
    # compile_effects_llm._target_mode_of；acts 用
    # chosen_*_card，legacy 沿用同向從者動作集，
    # any_card 兩向皆可）。
    "opp_card": frozenset({"chosen_opp_card", "chosen_any_card"}),
    "my_card": frozenset({"chosen_my_card", "chosen_any_card"}),
    "any_card": frozenset({"chosen_any_card", "chosen_opp_card",
                           "chosen_my_card"})}
# 線B34：mask 熱路徑常數/小函數模組化（原每呼叫重建 dict/set/
# closure）。內容與原內聯版本逐字相同，僅消除重建與屬性查找。
_CHOSEN_MODE_MAP = {
    "chosen_opp_follower": "opp_follower",
    "chosen_my_follower": "my_follower",
    "chosen_other_my_follower": "my_follower",
    "chosen_any_follower": "any_follower",
    "chosen_other_any_follower": "any_follower",
    "chosen_opp_card": "opp_card",
    "chosen_my_card": "my_card",
    "chosen_any_card": "any_card",
}
_CARD_TYPE_MAP = {
    "follower": "follower", "從者": "follower",
    "amulet": "amulet", "護符": "amulet",
    "countdown_amulet": "amulet", "倒數護符": "amulet",
    "spell": "spell", "法術": "spell",
}
_CARD_TYPE_NUM = {1: "follower", 2: "amulet", 3: "amulet",
                  4: "spell"}
_ENGAGE_PARTIAL_COST_ACTS = frozenset({
    "discard_hand", "shuffle_hand_to_deck", "swap_hands",
    "fuse", "cost_increase_hand", "set_cost_hand"})


def _cost_int(v) -> int:
    """費用/減費欄位安全解析（原 _effective_cost 內 closure）。

    線BE255：exact int 快路徑（encode/mask 熱路徑每卡多次
    呼叫，多數欄位為 int 或缺欄位預設 0）；bool 為 int
    子類別、type 非 int，仍走原路徑（int(True or 0)=1
    不變），其餘型別語意逐字相同。
    """
    if type(v) is int:
        return v
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _filter_int(value) -> int:
    """filter_cost 欄位安全解析（原 SVHeadlessEnv._filter_int）。"""
    if isinstance(value, bool) or value is None:
        return -1
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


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
        # Step207：超進化系統特性（自己回合免傷/不被能力破壞/
        # 追擊）是否生效。沉默只失去當下能力：先沉默後超進化
        # 仍生效，先超進化後沉默才失去——以獨立旗標區分順序，
        # 原 _is_invincible 看 silenced 無法區分。
        "super_traits_active",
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
        "silence_gen",  # 線U254 沉默世代（進化分支結算中再沉默判定）
        "attacked_this_turn",  # Step74 攻擊刷新防護
        # 線A226：進場當回合進化授予的攻擊敵從者權
        # （進化系統規則，非疾馳/突進關鍵字；沉默或
        # 移除疾馳/突進不抹掉，複製/奪取不繼承）
        "evo_attack_this_turn",
        "acted_this_turn",  # Step203 策動每回合限1次（Step202 漏 slots 致回合切換崩潰）
        "cannot_evolve",  # Step75 不能進化
        # Step87：多次攻擊/無視守護/光紋/攻擊次數計數
        "attack_count", "attacks_used", "ignore_ward", "light_rune",
        # Step103 A1：三回攻擊旗標；到敵方回合結束為止的
        # 暫時關鍵字清單（until_end_of_opponent_turn，如
        # 10821120 夏莉授予的 cannot_attack）
        "triple_attack", "temp_keywords_opp_end",
        "temp_keywords_next_end",  # 線C11 until_next_turn_end
        # Step99 D1：被標記消失（10704110）——於持有者回合
        # 結束時消失；同時帶無法攻擊（cannot_attack 另見
        # mark_vanish，不經 temp_keywords）
        "vanish_at_own_turn_end",
        # Step99E：動態授予的分支效果（10953310 驅趕死神授予
        # 謝幕曲）。list[branch dict]，存於從者實體而非
        # card_data——授予只屬於此實例：變身/返回手牌/奪取
        # 後的新實例不繼承；離場即隨實例消失；clone 深複製
        # 跟隨（搜尋分支一致）；沉默清除（見 silence）。
        "granted_branches",
        # Step154：傷害上限 (門檻, 轉變值) 或 None（巨化熊
        # 受到4點以上傷害轉變為3點）；沉默清除、clone 跟隨。
        "damage_cap",
        # Step156：離開戰場時消失（90051130 怨靈）——破壞/
        # 返回手牌時改為消失：不進墓地、不觸發謝幕曲、
        # 不入亡者召還池，改發消失觸發。沉默清除。
        "vanish_on_leave",
        # Step166：常駐授予關鍵字清單（apply_keyword 無 duration
        # 者，含進化形態 evo_keywords）。暫時授予到期時 innate
        # 判定須含此清單，否則「常駐守護＋本回合守護」到期會
        # 誤清常駐守護（原 innate 只看卡面 keywords）。
        "perm_keywords", "lost_keywords",
        # Step184：「每自己回合限1次」已發動分支集合
        # {(trigger, sequence_index, branch_index)}，存於
        # 從者實例——兩張同名複本共用 card_data/effects_v2
        # 模板時各自限1次（舊版以卡名+id(br) 為鍵，同名
        # 複本互相擋下）；clone 複製跟隨、持有者回合開始
        # 清空、新實例（複製/變身/回手重打）重新計算。
        "once_used_branches",
        # 線AD254：暫時奪取歸還方（None=非暫奪；回合結束
        # 仍在奪取方場上時歸還此方，狀態保留同實例）
        "temp_steal_return_to",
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
        self.super_traits_active = self.super_evolved and not bool(
            card.get("silenced", False))
        # Step75：超進化者視為已進化（原不一致狀態可再進化）
        self.evolved = bool(card.get("evolved", False)) \
            or self.super_evolved
        self.cannot_evolve = bool(
            (card.get("effects_v2") or {}).get(
                "cannot_evolve", card.get("cannot_evolve", False)))
        self.sevo_face = int(card.get("effects", {}).get("sevo_face", 0))
        self.immune_turn = False
        v2 = card.get("effects_v2") or {}
        # 線B：偽關鍵字寫在 keywords 清單亦須生效（cannot_attack
        # 為 validator 允許寫法，原只看頂層旗標而靜默無效；
        # ignore_ward/cannot_be_attacked 等同例）
        self.untargetable = bool(v2.get("untargetable", card.get("untargetable", False))) or "untargetable" in kw
        self.immune_damage = bool(v2.get("immune_damage", card.get("immune_damage", False))) or "immune_damage" in kw
        self.cannot_attack = bool(v2.get("cannot_attack", card.get("cannot_attack", False))) or "cannot_attack" in kw
        self.double_attack = bool(v2.get("double_attack", card.get("double_attack", False)))
        # Step91：keywords 列表的 double_attack 亦視為常駐（與
        # validator _KEYWORDS 一致；否則 keywords 寫入會靜默無效）。
        if "double_attack" in kw:
            self.double_attack = True
        # Step103 A1：triple_attack 同例（常駐身分目前無卡使用，
        # 授予路徑經 apply_keyword；_snapshot_vanished 合併
        # temp_keywords 後以新實例重建時亦經此分支）。
        self.triple_attack = bool(v2.get(
            "triple_attack", card.get("triple_attack", False)))
        if "triple_attack" in kw:
            self.triple_attack = True
        self.barrier = "barrier" in kw or "barrier" in (v2.get("keywords") or [])
        self.cannot_be_attacked = bool(v2.get(
            "cannot_be_attacked", card.get("cannot_be_attacked", False))) or "cannot_be_attacked" in kw
        self.cannot_be_destroyed_by_effects = bool(v2.get(
            "cannot_be_destroyed_by_effects",
            card.get("cannot_be_destroyed_by_effects", False))) or "cannot_be_destroyed_by_effects" in kw
        self.must_be_targeted = bool(v2.get(
            "must_be_targeted", card.get("must_be_targeted", False))) or "must_be_targeted" in kw
        # Step154：傷害上限常駐（effects_v2.damage_cap_threshold
        # /damage_cap_value；門檻<=0 或缺欄位 = 無上限）。
        _dc_t = int(v2.get("damage_cap_threshold",
                           card.get("damage_cap_threshold", 0)) or 0)
        _dc_v = int(v2.get("damage_cap_value",
                           card.get("damage_cap_value", 0)) or 0)
        self.damage_cap = (_dc_t, _dc_v) if _dc_t > 0 else None
        # Step156：離場消失常駐（effects_v2.vanish_on_leave）
        self.vanish_on_leave = bool(v2.get(
            "vanish_on_leave", card.get("vanish_on_leave", False)))
        self.extra_attack_used = False
        self.silenced = bool(card.get("silenced", False))
        self.silence_gen = 0
        self.temp_silence_state = None
        self.entered_this_turn = bool(summon_sick)
        self.temp_keywords = []
        self.perm_keywords = []
        self.lost_keywords = []  # Step199：卡面常駐已失去
        self.once_used_branches = set()  # Step184
        self.temp_steal_return_to = None  # 線AD254
        self.temp_buffs = []
        # Step103 A1：到敵方回合結束為止的暫時關鍵字（見 apply_keyword）
        self.temp_keywords_opp_end = []
        self.temp_keywords_next_end = []
        self.entered_recorded = False
        self.attacked_this_turn = False
        self.evo_attack_this_turn = False
        self.acted_this_turn = False
        # Step87
        self.attack_count = max(1, int(
            v2.get("attack_count", card.get("attack_count", 1)) or 1))
        if self.double_attack and self.attack_count < 2:
            self.attack_count = 2
        # Step103 A1：三回攻擊者每回合可攻擊 3 次
        if self.triple_attack and self.attack_count < 3:
            self.attack_count = 3
        # Step99 D1：標記消失預設關（常駐身分不帶此旗標；
        # mark_vanish 動作開啟，回合結束由 step() 執行消失）
        self.vanish_at_own_turn_end = False
        # Step99E：動態授予分支預設空（見 __slots__ 說明）
        self.granted_branches = []
        self.attacks_used = 0
        self.ignore_ward = bool(v2.get(
            "ignore_ward", card.get("ignore_ward", False))) or "ignore_ward" in kw
        self.light_rune = bool(v2.get("light_rune")
                               or "light_rune" in kw)
        if self.silenced:
            self.ignore_ward = False
            self.light_rune = False
            self.attack_count = 1

        if "storm" in kw and not self.silenced:
            self.can_attack, self.can_face = True, True
        elif "rush" in kw and not self.silenced:
            # 線F12：突進僅進場當回合不可打臉；非召喚失調
            # （已在場/感知快照）建立者 entered_this_turn=False，
            # 原 can_face=False 使其連攻擊動作皆無（mask 打臉
            # 需 can_face、無敵從者時全空）。
            self.can_attack = True
            self.can_face = not summon_sick
        else:
            self.can_attack = not summon_sick
            self.can_face = not summon_sick
        if self.silenced:
            self.ward = self.bane = self.drain = False
            self.ambush = self.intimidate = self.barrier = False
            self.untargetable = self.immune_damage = False
            self.cannot_attack = self.double_attack = \
                self.triple_attack = False
            self.cannot_be_attacked = False
            self.cannot_be_destroyed_by_effects = False
            self.must_be_targeted = False
            self.damage_cap = None
            self.sevo_face = 0
            # 線F13：沉默失去所有能力含不能進化限制
            # （同 cannot_attack 解除）；immune_turn 亦清。
            self.cannot_evolve = False
            self.immune_turn = False
            # Step168：與 silence() 一致，沉默者離場消失亦失去
            self.vanish_on_leave = False

    def _restore_storm_face(self):
        """Step194：已攻擊後授予疾馳、再授予多次攻擊時，
        恢復攻擊權須同步恢復打臉權（授予順序不應影響）。"""
        # 線E15：沉默後新授予的疾馳仍生效（silence 明示），
        # 原 silenced 一律擋下使授予後再獲雙重攻擊不恢復
        # 打臉；卡面疾馳則須未沉默且未被移除。
        _granted = list(getattr(self, "perm_keywords", []) or []) \
            + list(getattr(self, "temp_keywords", []) or []) \
            + list(getattr(
                self, "temp_keywords_opp_end", []) or []) \
            + list(getattr(
                self, "temp_keywords_next_end", []) or [])
        _innate = list(self.card_data.get("keywords") or []) \
            + list((self.card_data.get("effects_v2") or {}).get(
                "keywords") or [])
        if "storm" in _granted or (
                "storm" in _innate
                and not getattr(self, "silenced", False)
                and "storm" not in getattr(
                    self, "lost_keywords", [])):
            self.can_face = True

    def _innate_attack_count(self, exclude: str = "") -> int:
        """線E17：常駐攻擊次數 baseline（E16 呼叫端已入
        main 但方法漏合併，移除/到期雙重攻擊直接崩潰）。
        卡面 attack_count 與常駐 double/triple 關鍵字取
        最大；exclude 為正被移除者不計；已失去/沉默不計
        關鍵字（attack_count 欄位本身即常駐表示保留）。"""
        card = getattr(self, "card_data", None) or {}
        v2 = card.get("effects_v2") or {}
        try:
            base = int(v2.get("attack_count",
                              card.get("attack_count", 1)) or 1)
        except (TypeError, ValueError):
            base = 1
        if not getattr(self, "silenced", False):
            kw = set(card.get("keywords") or []) | set(
                v2.get("keywords") or [])
            kw -= set(getattr(self, "lost_keywords", []) or [])
            if v2.get("double_attack") or card.get("double_attack"):
                kw.add("double_attack")
            if v2.get("triple_attack") or card.get("triple_attack"):
                kw.add("triple_attack")
            if "double_attack" in kw and exclude != "double_attack":
                base = max(base, 2)
            if "triple_attack" in kw and exclude != "triple_attack":
                base = max(base, 3)
            # 進化形態常駐授予登記
            perm = set(getattr(self, "perm_keywords", []) or [])
            if "double_attack" in perm and exclude != "double_attack":
                base = max(base, 2)
            if "triple_attack" in perm and exclude != "triple_attack":
                base = max(base, 3)
        return max(1, base)

    def _storm_rush_state(self):
        """線D226：目前有效疾馳/突進（卡面+進化形態須未沉默
        且未失去；常駐/暫時授予含沉默後新授予者皆生效）。
        奪取/複製等新進場攻擊權判定共用。"""
        card = getattr(self, "card_data", None) or {}
        v2 = card.get("effects_v2") or {}
        eff = set()
        if not getattr(self, "silenced", False):
            eff |= set(card.get("keywords") or [])
            eff |= set(v2.get("keywords") or [])
            if getattr(self, "evolved", False):
                eff |= set(v2.get("evo_keywords") or [])
        for lst in ("perm_keywords", "temp_keywords",
                    "temp_keywords_opp_end",
                    "temp_keywords_next_end"):
            eff |= set(getattr(self, lst, []) or [])
        eff -= set(getattr(self, "lost_keywords", []) or [])
        return "storm" in eff, "rush" in eff

    def apply_keyword(self, kw: str, duration: str = ""):
        # Step166：無 duration＝常駐授予，登記 perm_keywords
        # 供暫時授予到期判定（見 remove_temp_effects）。
        if duration in ("", "permanent"):
            # Step199：permanent 亦常駐登記；常駐授予清除
            # 「已失去」記錄（重新獲得）
            _lost = getattr(self, "lost_keywords", None)
            if _lost and kw in _lost:
                _lost.remove(kw)
            _perm = getattr(self, "perm_keywords", None)
            if _perm is None:
                self.perm_keywords = _perm = []
            if kw not in _perm:
                _perm.append(kw)
        if duration == "until_next_turn_end":
            # 線C11：直到下個自己回合結束（原未登記變永久）。
            # 先撐過一次持有者回合結束，轉 opp 清單於下一次
            # 持有者回合結束到期（remove_temp_effects）。
            _nx = getattr(self, "temp_keywords_next_end", None)
            if _nx is None:
                self.temp_keywords_next_end = _nx = []
            _nx.append(kw)
        elif duration not in ("", "permanent",
                              "until_end_of_opponent_turn",
                              "until_opp_end_of_turn"):
            # 線C11：until_end_of_turn 與未知 duration 保守
            # 視本回合（同費用修正未知 duration 前例），
            # 原未知字串變永久授予高估。
            self.temp_keywords.append(kw)
        elif duration in ("until_end_of_opponent_turn",
                          "until_opp_end_of_turn"):
            # Step103 A1：到敵方回合結束為止的授予（如 10821120
            # 夏莉）。不進 temp_keywords——step() 每回合結束皆
            # 清雙方 temp，進 temp 會在授予者回合結束即到期，
            # 敵方回合仍可攻擊；另記 opp 清單，只在目標持有者
            # 回合結束時到期（見 remove_temp_effects）。
            self.temp_keywords_opp_end.append(kw)
        if kw == "storm":
            # Step211：多次攻擊進行中（strike 觸發）授予疾馳，
            # 尚有剩餘攻擊次數時第二下可打臉（授予時機不應
            # 影響；同 Step198 順序相依修正）。
            # 線A9：恢復攻擊權只看預算——attacked_this_turn
            # 被額外攻擊重置清除，雙重攻擊打1次後被移除/
            # 沉默（預算已耗盡）再授予疾馳原會復活攻擊。
            if getattr(self, "attacks_used", 0) \
                    < getattr(self, "attack_count", 1):
                self.can_attack = True
                self.can_face = True
        elif kw == "rush":
            if getattr(self, "attacks_used", 0) \
                    < getattr(self, "attack_count", 1):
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
            # Step111C：多次攻擊授予須恢復剩餘攻擊次數——
            # 已攻擊過且預算仍有剩餘時（如先攻 1 次後超進化
            # 的 10654110：attacks_used=1 < attack_count=3），
            # 恢復 can_attack，否則剩餘次數永久遺失。僅限已
            # 攻擊過者：召喚失調者 attacked_this_turn 為 False，
            # 不誤授突進。
            # 線A9：額外攻擊重置 attacked_this_turn 後被
            # 移除/沉默再授予，attacks_used>0 亦須恢復，
            # 否則剩餘預算永久遺失；召喚失調 used=0 不誤授。
            if (getattr(self, "attacked_this_turn", False)
                    or getattr(self, "attacks_used", 0) > 0) \
                    and getattr(self, "attacks_used", 0) \
                    < getattr(self, "attack_count", 1):
                self.can_attack = True
                self.attacked_this_turn = False
                # 線E16：extra_attack_used 表示「只剩最後
                # 1 次」，授予後仍剩 >=2 次時不得標記，
                # 否則特徵編碼誤報無額外攻擊。
                self.extra_attack_used = (
                    getattr(self, "attacks_used", 0)
                    >= getattr(self, "attack_count", 1) - 1)
                self._restore_storm_face()
        elif kw == "triple_attack":
            # Step103 A1：三回攻擊（10654110 超進化時授予）
            self.triple_attack = True
            self.attack_count = max(
                3, getattr(self, "attack_count", 1))
            # Step111C：同上（見 double_attack 分支）。
            # 線A9：額外攻擊重置 attacked_this_turn 後被
            # 移除/沉默再授予，attacks_used>0 亦須恢復，
            # 否則剩餘預算永久遺失；召喚失調 used=0 不誤授。
            if (getattr(self, "attacked_this_turn", False)
                    or getattr(self, "attacks_used", 0) > 0) \
                    and getattr(self, "attacks_used", 0) \
                    < getattr(self, "attack_count", 1):
                self.can_attack = True
                self.attacked_this_turn = False
                # 線E16：extra_attack_used 表示「只剩最後
                # 1 次」，授予後仍剩 >=2 次時不得標記，
                # 否則特徵編碼誤報無額外攻擊。
                self.extra_attack_used = (
                    getattr(self, "attacks_used", 0)
                    >= getattr(self, "attack_count", 1) - 1)
                self._restore_storm_face()
        elif kw == "light_rune":
            self.light_rune = True
        elif kw == "ignore_ward":
            self.ignore_ward = True

    def lose_ambush(self):
        """Step166：潛行因攻擊/能力傷害解除，常駐授予登記
        同步移除（之後暫時授予潛行到期須正常清除）。"""
        self.ambush = False
        if "ambush" in getattr(self, "perm_keywords", []):
            self.perm_keywords.remove("ambush")
        # Step199：卡面常駐潛行失去後，暫時授予到期須清除
        _lost = getattr(self, "lost_keywords", None)
        if _lost is None:
            self.lost_keywords = _lost = []
        if "ambush" not in _lost:
            _lost.append("ambush")

    def remove_keyword(self, kw: str):
        """Step70 移除關鍵字（守護/必殺/吸血/潛行/威懾/障壁等）。"""
        # Step166：明確移除同時清常駐授予登記，之後暫時授予
        # 到期不得因舊登記誤保留。
        if kw in getattr(self, "perm_keywords", []):
            self.perm_keywords.remove(kw)
        # Step199：記錄常駐關鍵字已失去，暫時再授予到期清除
        _lost = getattr(self, "lost_keywords", None)
        if _lost is None:
            self.lost_keywords = _lost = []
        if kw not in _lost:
            _lost.append(kw)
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
            # 線E16：無此旗標者移除不得誤降常駐
            # attack_count=2（次數本身即能力表示）；
            # 有旗標者還原至排除雙重後的常駐 baseline。
            _had = getattr(self, "double_attack", False)
            self.double_attack = False
            if _had and getattr(self, "attack_count", 1) == 2:
                self.attack_count = max(
                    1, self._innate_attack_count("double_attack"))
            # Step203：已攻擊次數達新上限即無攻擊權
            if int(getattr(self, "attacks_used", 0) or 0) >= \
                    int(getattr(self, "attack_count", 1) or 1):
                self.can_attack = False
        elif kw == "triple_attack":
            # Step103 A1：失去三回攻擊；attack_count 為 3 時
            # 還原為 2（仍有 double_attack）或 1
            _had = getattr(self, "triple_attack", False)
            self.triple_attack = False
            if _had and getattr(self, "attack_count", 1) == 3:
                self.attack_count = max(
                    self._innate_attack_count("triple_attack"),
                    2 if getattr(self, "double_attack", False)
                    else 1)
            if int(getattr(self, "attacks_used", 0) or 0) >= \
                    int(getattr(self, "attack_count", 1) or 1):
                self.can_attack = False
        elif kw == "light_rune":
            self.light_rune = False
        elif kw == "ignore_ward":
            self.ignore_ward = False
        elif kw == "storm":
            # Step193：非本回合進場者失去疾馳仍可正常攻擊
            # 主戰者（與 silence() 同例）；僅本回合進場者
            # 失去疾馳後不可打臉。
            if getattr(self, "entered_this_turn", False):
                self.can_face = False
            # Step72B：本回合進場且無突進時，失去疾馳即
            # 不能攻擊（原版仍可攻擊從者）。
            card = getattr(self, "card_data", None) or {}
            # 線E15：沉默者卡面突進不算、已移除的突進不算
            # （原 innate 全算，常駐疾馳+突進先移除突進再
            # 移除疾馳仍可攻擊）；until_next_turn_end 授予
            # 的突進原漏看，移除疾馳誤失攻擊權。
            innate = set() if getattr(
                self, "silenced", False) else (
                set(card.get("keywords") or []) | set(
                    (card.get("effects_v2") or {}).get(
                        "keywords") or []))
            # Step166：常駐授予的突進亦算在身（移除疾馳後
            # 仍可攻擊從者）；進化形態關鍵字經 _apply_evo_form
            # 常駐授予登記，同在此列。
            innate.update(getattr(self, "perm_keywords", []))
            innate -= set(getattr(self, "lost_keywords", []))
            # 線E21：本回合進化者失去疾馳仍可攻擊從者
            # （進化攻擊權非疾馳授予，原誤清）。
            if getattr(self, "entered_this_turn", False) \
                    and not getattr(
                        self, "evo_attack_this_turn", False) \
                    and "rush" not in innate \
                    and "rush" not in getattr(
                        self, "temp_keywords", []) \
                    and "rush" not in getattr(
                        self, "temp_keywords_opp_end", []) \
                    and "rush" not in getattr(
                        self, "temp_keywords_next_end", []):
                self.can_attack = False
        elif kw == "rush":
            # Step72B：本回合進場且無疾馳（can_face）時，
            # 失去突進即不能攻擊。
            _storm_left = self.can_face or "storm" in getattr(
                self, "temp_keywords", []) or "storm" in getattr(
                self, "temp_keywords_opp_end", []) or "storm" in getattr(
                self, "temp_keywords_next_end", []) or "storm" in getattr(
                self, "perm_keywords", [])
            if getattr(self, "entered_this_turn", False) \
                    and not getattr(
                        self, "evo_attack_this_turn", False) \
                    and not _storm_left:
                self.can_attack = False
        self.temp_keywords = [k for k in getattr(
            self, "temp_keywords", []) if k != kw]
        # Step103 A1：opp 清單同步移除（與 temp_keywords 同例）
        self.temp_keywords_opp_end = [k for k in getattr(
            self, "temp_keywords_opp_end", []) if k != kw]
        self.temp_keywords_next_end = [k for k in getattr(
            self, "temp_keywords_next_end", []) if k != kw]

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
        # 線H19：until_opp_end_of_turn／until_next_turn_end
        # 沉默原未登記快照變永久（compile「直到敵方回合
        # 結束為止失去所有能力」）；比照關鍵字三軌以
        # _track 記到期軌（any=任一回合結束、opp=持有者
        # 回合結束、next=撐過一次持有者結束後轉 opp）。
        _track = {
            "until_end_of_turn": "any",
            "until_opp_end_of_turn": "opp",
            "until_end_of_opponent_turn": "opp",
            "until_next_turn_end": "next",
        }.get(duration)
        if _track is None:
            # Step74：永久沉默取消暫時沉默到期還原
            self.temp_silence_state = None
        elif self.silenced and getattr(
                self, "temp_silence_state", None):
            # 已暫時沉默再受更長期間沉默：保留原快照，
            # 到期軌取較長者（any<opp<next）。
            _rank = {"any": 0, "opp": 1, "next": 2}
            _cur = self.temp_silence_state.get("_track", "any")
            if _rank[_track] > _rank.get(_cur, 0):
                self.temp_silence_state["_track"] = _track
        if _track is not None and not self.silenced:
            self.temp_silence_state = {
                k: getattr(self, k) for k in (
                    "ward", "bane", "drain", "ambush", "intimidate",
                    "barrier", "untargetable", "immune_damage",
                    "cannot_attack", "double_attack", "triple_attack",
                    "cannot_be_attacked",
                    "cannot_be_destroyed_by_effects",
                    "must_be_targeted", "damage_cap", "sevo_face",
                    "vanish_on_leave",
                    # Step168：ignore_ward/light_rune 沉默時一併
                    # 清除，快照原漏此二欄，到期永久遺失。
                    "ignore_ward", "light_rune",
                    "super_traits_active", "cannot_evolve",
                    "immune_turn",
                    "can_attack", "can_face")}
            # Step168：attack_count 沉默時歸 1，快照原未存，
            # 到期 double/triple_attack 還原但 attack_count
            # 仍 1，次回合實際只能攻擊 1 次（狀態不一致）。
            self.temp_silence_state["attack_count"] = int(
                getattr(self, "attack_count", 1) or 1)
            self.temp_silence_state["temp_keywords"] = list(
                self.temp_keywords)
            # Step103 A1：暫時沉默快照 opp 清單（到期由
            # remove_temp_effects 還原，與 temp_keywords 同例）
            self.temp_silence_state["temp_keywords_opp_end"] = list(
                self.temp_keywords_opp_end)
            self.temp_silence_state["temp_keywords_next_end"] = list(
                getattr(self, "temp_keywords_next_end", []))
            # Step99E：暫時沉默快照授予分支（到期由
            # remove_temp_effects 還原，與 temp_keywords 同例；
            # 永久沉默不快照，授予永久失去）。
            self.temp_silence_state["granted_branches"] = copy.deepcopy(
                getattr(self, "granted_branches", []))
            # Step166：暫時沉默快照常駐授予清單，到期還原
            self.temp_silence_state["perm_keywords"] = list(
                getattr(self, "perm_keywords", []))
            self.temp_silence_state["lost_keywords"] = list(
                getattr(self, "lost_keywords", []))
            self.temp_silence_state["_track"] = _track
        self.silenced = True
        self.silence_gen = int(getattr(
            self, "silence_gen", 0) or 0) + 1  # 線U254
        self.ward = self.bane = self.drain = False
        self.ambush = self.intimidate = self.barrier = False
        self.untargetable = self.immune_damage = False
        self.cannot_attack = self.double_attack = \
            self.triple_attack = False
        self.cannot_be_attacked = False
        self.cannot_be_destroyed_by_effects = False
        self.must_be_targeted = False
        self.damage_cap = None
        self.vanish_on_leave = False
        self.sevo_face = 0
        self.ignore_ward = False
        self.light_rune = False
        self.super_traits_active = False  # Step207
        # 線F13：不能進化屬能力限制，沉默一併解除
        # （暫時沉默由快照還原）；immune_turn 同步清，
        # 否則特徵編碼仍報免傷與 super_traits 不一致。
        self.cannot_evolve = False
        self.immune_turn = False
        self.attack_count = 1
        self.temp_keywords = []
        # Step103 A1：沉默清除 opp 清單（授予屬後天能力；暫時
        # 沉默者到期由快照還原，與 temp_keywords 同例）
        self.temp_keywords_opp_end = []
        self.temp_keywords_next_end = []
        # Step99E：沉默失去所有能力——動態授予的分支（謝幕曲）
        # 一併清除（授予屬後天能力，非卡片印刷效果；原
        # card_data 不改，返回手牌後以原卡重建即無授予）。
        self.granted_branches = []
        # Step166：沉默失去常駐授予（暫時沉默由快照還原）
        self.perm_keywords = []
        self.lost_keywords = []
        if getattr(self, "entered_this_turn", False):
            # 線A226：進場當回合已進化者，進化授予的攻擊
            # 敵從者權不因沉默消失（僅不可打臉）；預算
            # 已耗盡（雙重被沉默歸1次）不復活。
            self.can_attack = bool(
                getattr(self, "evo_attack_this_turn", False)
                and int(getattr(self, "attacks_used", 0) or 0)
                < int(getattr(self, "attack_count", 1) or 1))
            self.can_face = False
        elif int(getattr(self, "attacks_used", 0) or 0) >= 1:
            # Step203：已攻擊後被沉默（失去雙重攻擊）
            # 不得再攻擊第二次。
            self.can_attack = False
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
        # Step212D：複製體 card_data 獨立複本（原共用 dict，
        # 一方費用/身材/關鍵字改寫污染原體與搜尋分支）
        _cd = dict(self.card_data or {})
        if isinstance(_cd.get("keywords"), list):
            _cd["keywords"] = list(_cd["keywords"])
        if isinstance(_cd.get("effects_v2"), dict):
            _v2 = dict(_cd["effects_v2"])
            if isinstance(_v2.get("keywords"), list):
                _v2["keywords"] = list(_v2["keywords"])
            _cd["effects_v2"] = _v2
        f.card_data = _cd
        # Step28C：正常 Follower 直接欄位存取（免 13 次 getattr）；
        # 手刻缺欄位者 AttributeError 後走原 getattr 預設路徑。
        try:
            f.ambush = self.ambush
            f.intimidate = self.intimidate
            f.evolved = self.evolved
            f.super_evolved = self.super_evolved
            f.super_traits_active = self.super_traits_active
            f.untargetable = self.untargetable
            f.immune_damage = self.immune_damage
            f.cannot_attack = self.cannot_attack
            f.double_attack = self.double_attack
            f.triple_attack = self.triple_attack
            f.extra_attack_used = self.extra_attack_used
            f.temp_keywords = list(self.temp_keywords)
            f.perm_keywords = list(self.perm_keywords)
            f.lost_keywords = list(self.lost_keywords)
            f.once_used_branches = set(self.once_used_branches)
            # Step103 A1：opp 清單跟隨複製
            f.temp_keywords_opp_end = list(
                self.temp_keywords_opp_end)
            f.temp_keywords_next_end = list(
                self.temp_keywords_next_end)
            f.temp_buffs = list(self.temp_buffs)
            f.barrier = self.barrier
            f.cannot_be_attacked = self.cannot_be_attacked
            f.cannot_be_destroyed_by_effects = \
                self.cannot_be_destroyed_by_effects
            f.must_be_targeted = self.must_be_targeted
            f.damage_cap = self.damage_cap
            f.vanish_on_leave = self.vanish_on_leave
            f.entered_recorded = self.entered_recorded
            f.silenced = self.silenced
            f.silence_gen = self.silence_gen
            f.entered_this_turn = self.entered_this_turn
            f.attacked_this_turn = self.attacked_this_turn
            f.evo_attack_this_turn = self.evo_attack_this_turn
            f.acted_this_turn = self.acted_this_turn
            f.cannot_evolve = self.cannot_evolve
            f.attack_count = self.attack_count
            f.attacks_used = self.attacks_used
            f.ignore_ward = self.ignore_ward
            f.light_rune = self.light_rune
            f.vanish_at_own_turn_end = self.vanish_at_own_turn_end
            f.temp_steal_return_to = self.temp_steal_return_to
            # Step99E：授予分支深複製跟隨（分支 dict 含 actions
            # 巢狀 list；淺複製會使兩分支共用同一 dict，
            # 一方授予/沉默改寫污染另一方）。
            # Step108A：空清單免 deepcopy（deepcopy([]) 與 []
            # 皆為全新空清單，語意相同）；絕大多數從者無授予
            # 分支，逐從者 clone 省一次 deepcopy 分派。
            _gb = self.granted_branches
            f.granted_branches = copy.deepcopy(_gb) if _gb else []
            f.temp_silence_state = (
                {**self.temp_silence_state,
                 "temp_keywords": list(
                     self.temp_silence_state.get(
                         "temp_keywords", [])),
                 # Step103 A1：快照內的 opp 清單亦複製
                 "temp_keywords_opp_end": list(
                     self.temp_silence_state.get(
                         "temp_keywords_opp_end", [])),
                 "temp_keywords_next_end": list(
                     self.temp_silence_state.get(
                         "temp_keywords_next_end", [])),
                 # Step99E：快照內的授予分支亦深複製（否則
                 # 兩分支共用同一 list，到期還原互相污染）
                 "granted_branches": copy.deepcopy(
                     self.temp_silence_state.get(
                         "granted_branches", [])),
                 "perm_keywords": list(
                     self.temp_silence_state.get(
                         "perm_keywords", [])),
                 "lost_keywords": list(
                     self.temp_silence_state.get(
                         "lost_keywords", []))}
                if self.temp_silence_state else None)
        except AttributeError:
            f.ambush = getattr(self, "ambush", False)
            f.intimidate = getattr(self, "intimidate", False)
            f.evolved = getattr(self, "evolved", False)
            f.super_evolved = getattr(self, "super_evolved", False)
            f.super_traits_active = getattr(
                self, "super_traits_active",
                f.super_evolved
                and not getattr(self, "silenced", False))
            f.untargetable = getattr(self, "untargetable", False)
            f.immune_damage = getattr(self, "immune_damage", False)
            f.cannot_attack = getattr(self, "cannot_attack", False)
            f.double_attack = getattr(self, "double_attack", False)
            f.triple_attack = getattr(self, "triple_attack", False)
            f.extra_attack_used = getattr(
                self, "extra_attack_used", False)
            f.temp_keywords = list(getattr(self, "temp_keywords", []))
            f.perm_keywords = list(getattr(
                self, "perm_keywords", []))
            f.lost_keywords = list(getattr(
                self, "lost_keywords", []))
            f.once_used_branches = set(getattr(
                self, "once_used_branches", set()))
            f.temp_keywords_opp_end = list(getattr(
                self, "temp_keywords_opp_end", []))
            f.temp_keywords_next_end = list(getattr(
                self, "temp_keywords_next_end", []))
            f.temp_buffs = list(getattr(self, "temp_buffs", []))
            f.barrier = getattr(self, "barrier", False)
            f.cannot_be_attacked = getattr(
                self, "cannot_be_attacked", False)
            f.cannot_be_destroyed_by_effects = getattr(
                self, "cannot_be_destroyed_by_effects", False)
            f.must_be_targeted = getattr(self, "must_be_targeted", False)
            f.damage_cap = getattr(self, "damage_cap", None)
            f.vanish_on_leave = getattr(
                self, "vanish_on_leave", False)
            f.entered_recorded = getattr(
                self, "entered_recorded", False)
            f.silenced = getattr(self, "silenced", False)
            f.silence_gen = int(getattr(
                self, "silence_gen", 0) or 0)
            f.entered_this_turn = getattr(
                self, "entered_this_turn", False)
            f.attacked_this_turn = getattr(
                self, "attacked_this_turn", False)
            f.evo_attack_this_turn = getattr(
                self, "evo_attack_this_turn", False)
            f.acted_this_turn = getattr(
                self, "acted_this_turn", False)
            f.cannot_evolve = getattr(
                self, "cannot_evolve", False)
            f.attack_count = getattr(self, "attack_count", 1)
            f.attacks_used = getattr(self, "attacks_used", 0)
            f.ignore_ward = getattr(self, "ignore_ward", False)
            f.light_rune = getattr(self, "light_rune", False)
            f.vanish_at_own_turn_end = getattr(
                self, "vanish_at_own_turn_end", False)
            f.temp_steal_return_to = getattr(
                self, "temp_steal_return_to", None)
            # Step108A：同 try 分支，空清單免 deepcopy。
            _gb = getattr(self, "granted_branches", [])
            f.granted_branches = copy.deepcopy(_gb) if _gb else []
            _tss = getattr(self, "temp_silence_state", None)
            f.temp_silence_state = (
                {**_tss, "temp_keywords": list(
                    _tss.get("temp_keywords", [])),
                 # Step103 A1：快照內的 opp 清單亦複製
                 "temp_keywords_opp_end": list(
                     _tss.get("temp_keywords_opp_end", [])),
                 "temp_keywords_next_end": list(
                     _tss.get("temp_keywords_next_end", [])),
                 # Step99E：見 try 分支同註解
                 "granted_branches": copy.deepcopy(
                     _tss.get("granted_branches", [])),
                 "perm_keywords": list(
                     _tss.get("perm_keywords", [])),
                 "lost_keywords": list(
                     _tss.get("lost_keywords", []))}
                if _tss else None)
        return f

    def remove_temp_effects(self, own_turn_end: bool = False):
        """回合結束移除 until_end_of_turn 增益/關鍵字（Step22）。

        Step28A（Gemini #2）：暫時 storm/rush 亦須到期（原版漏
        清，can_face/can_attack 永久殘留並污染特徵通道 4/5）；
        卡片本體常駐關鍵字不被暫時賦予的到期清除。暫時增益
        反向扣除，HP 可因此歸零由呼叫端 cleanup。

        Step103 A1：own_turn_end=True 表示結束的是此從者持有
        者的回合（step() 傳入 side == p）。until_end_of_turn
        授予任一回合結束皆到期（舊行為）；到敵方回合結束為止
        的授予（temp_keywords_opp_end，如 10821120 夏莉）只在
        持有者回合結束時到期——授予者回合結束不清，否則敵方
        回合仍可攻擊。
        """
        _keep = []
        for _tb in getattr(self, "temp_buffs", []):
            # 線B9：到敵方回合結束為止的 stat 增益只在
            # 持有者回合結束到期（同 temp_keywords_opp_end）
            if len(_tb) > 3 and _tb[3] == "next":
                # 線C11：until_next_turn_end stat 增益先撐過
                # 一次持有者回合結束，轉 True 於下一次到期；
                # 非持有者回合結束原樣保留。
                _keep.append(_tb[:3] + (True,)
                             if own_turn_end else _tb)
                continue
            if len(_tb) > 3 and _tb[3] is not None and \
                    bool(_tb[3]) != bool(own_turn_end):
                _keep.append(_tb)
                continue
            atk, hp = _tb[0], _tb[1]
            _mhp = _tb[2] if len(_tb) > 2 else hp
            self.atk = max(0, self.atk - atk)
            self.hp -= hp
            self.max_hp = max(1, self.max_hp - _mhp)
        self.temp_buffs = _keep
        card = getattr(self, "card_data", None) or {}
        innate = set() if getattr(self, "silenced", False) else \
            set(card.get("keywords") or [])
        if not getattr(self, "silenced", False):
            innate.update((card.get("effects_v2") or {}).get(
                "keywords") or [])
        # Step166：常駐授予（效果授予/進化形態）不被暫時
        # 授予到期清除——原 innate 只看卡面，「常駐守護
        # 後再獲本回合守護」到期誤失守護，雙重攻擊/不能
        # 攻擊等偽關鍵字同例。線E15：沉默後新授予的常駐
        # 關鍵字同理（原 silenced 時 perm 全不算，暫時守護
        # 到期誤清沉默後授予的常駐守護）。
        innate.update(getattr(self, "perm_keywords", []))
        # Step199：卡面常駐已失去者不算 innate
        innate -= set(getattr(self, "lost_keywords", []))

        _expiring = {k for k in getattr(
            self, "temp_keywords", [])
            if k not in getattr(
                self, "temp_keywords_opp_end", [])
            and k not in getattr(
                self, "temp_keywords_next_end", [])}
        if own_turn_end:
            _expiring.update(getattr(
                self, "temp_keywords_opp_end", []))

        def _remaining(kw):
            return kw in innate or (
                kw not in _expiring and (
                    kw in getattr(self, "temp_keywords", [])
                    or kw in getattr(
                        self, "temp_keywords_opp_end", [])
                    or kw in getattr(
                        self, "temp_keywords_next_end", [])))

        def _expire(kw):
            # Step103 A1：單一暫時關鍵字到期（原迴圈體抽出，
            # temp 與 opp 兩清單共用；行為與舊版逐字相同）。
            if kw in innate:
                return
            # 線E21：暫時疾馳/突進到期只影響本回合進場者
            # （已在場者攻擊/打臉權非授予而來，原誤清
            # can_attack/can_face）；本回合進化者到期仍可
            # 攻擊從者。
            _sick = getattr(self, "entered_this_turn", False)
            if kw == "storm":
                if _sick and not _remaining("storm"):
                    self.can_face = False
                if _sick and not getattr(
                        self, "evo_attack_this_turn", False) \
                        and not _remaining("rush") \
                        and not _remaining("storm"):
                    self.can_attack = False
            elif kw == "rush":
                if _sick and not getattr(
                        self, "evo_attack_this_turn", False) \
                        and not _remaining("storm") \
                        and not _remaining("rush"):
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
                        "must_be_targeted", "double_attack",
                        "triple_attack", "ignore_ward",
                        "light_rune"):
                # 偽關鍵字暫時授予到期；卡片本體常駐旗標保留
                v2 = card.get("effects_v2") or {}
                if kw in getattr(self, "lost_keywords", []) or \
                        not (v2.get(kw) or card.get(kw)):
                    setattr(self, kw, False)
                    # Step91：暫時 double_attack 到期須同步還原
                    # attack_count（90034350 宏大的回歸為
                    # until_end_of_turn 授予；否則下回合仍可攻擊
                    # 2 次）。常駐 attack_count>=2 者保留。
                    if kw == "double_attack" and getattr(
                            self, "attack_count", 1) == 2:
                        # 線E16：還原常駐 baseline（常駐
                        # attack_count=2 不誤降為 1）
                        self.attack_count = max(
                            1, self._innate_attack_count())
                    # Step103 A1：暫時 triple_attack 到期同例
                    # 還原 attack_count（10654110 超進化授予；
                    # 否則下回合仍可攻擊 3 次）。常駐
                    # attack_count>=3 者保留；仍有 double_attack
                    # 時還原為 2，否則為 1。與 double_attack
                    # 同回合到期時順序無關：triple 先到期 3→2
                    # 再 double 到期 2→1，或 double 先到期
                    # （attack_count==3 不動作）再 triple 到期
                    # 3→1（double 已清），終值皆為 1。
                    if kw == "triple_attack" and getattr(
                            self, "attack_count", 1) == 3:
                        # 線E16：同上（常駐 2 次者暫時三重
                        # 到期還原 2，非誤降 1）
                        self.attack_count = max(
                            self._innate_attack_count(),
                            2 if getattr(
                                self, "double_attack", False)
                            else 1)
        for kw in getattr(self, "temp_keywords", []):
            # Step166：同一關鍵字另有「到敵方回合結束」授予
            # 仍生效時，本回合授予到期不清（先本回合後敵方
            # 回合授予的順序原會誤清；持有者回合結束時下方
            # opp 清單到期才清）。
            if kw in getattr(self, "temp_keywords_opp_end", []) \
                    or kw in getattr(
                        self, "temp_keywords_next_end", []):
                continue
            _expire(kw)
        self.temp_keywords = []
        # Step103 A1：到敵方回合結束為止的授予，只在持有者
        # 回合結束時到期；非持有者回合結束時保留清單。
        if own_turn_end:
            for kw in getattr(self, "temp_keywords_opp_end", []):
                if kw not in getattr(
                        self, "temp_keywords_next_end", []):
                    _expire(kw)
            # 線C11：next 清單轉入 opp 清單，下一次持有者
            # 回合結束到期（本次不清除）。
            self.temp_keywords_opp_end = list(getattr(
                self, "temp_keywords_next_end", []))
            self.temp_keywords_next_end = []
        # Step72B：暫時沉默到期恢復能力快照
        # 線H19：依 _track 判定本回合結束是否到期（同
        # temp_keywords 三軌）；next 先轉 opp 撐過本次
        # 持有者結束，opp 非持有者結束保留。
        state = getattr(self, "temp_silence_state", None)
        if state and state.get("_track", "any") == "next":
            if own_turn_end:
                state["_track"] = "opp"
            state = None
        elif state and state.get("_track", "any") == "opp" \
                and not own_turn_end:
            state = None
        if state:
            self.temp_silence_state = None
            self.silenced = False
            # 線D226：沉默期間的失去（攻擊解除潛行、移除關鍵字）
            # 不被快照復活；期間再授予者（任一授予清單在身）保留。
            _lost_now = set(getattr(self, "lost_keywords", [])
                            or [])
            _count_now = int(getattr(
                self, "attack_count", 1) or 1)
            _granted_now = set()
            for _lst in ("perm_keywords", "temp_keywords",
                         "temp_keywords_opp_end",
                         "temp_keywords_next_end"):
                _granted_now |= set(getattr(self, _lst, []) or [])
            for k, v in state.items():
                if k == "_track":
                    continue
                elif k == "temp_keywords":
                    # Step74：暫時關鍵字清單還原（原遺失變永久）
                    self.temp_keywords = list(v)
                elif k == "temp_keywords_opp_end":
                    # Step103 A1：opp 清單還原（與 temp_keywords 同例）
                    # 線H20：沉默期間新授予的 opp_end 關鍵字須
                    # 合併保留（同 next_end）；原覆寫使清單遺失、
                    # 旗標殘留變永久（如吸血永不到期）。
                    self.temp_keywords_opp_end = list(v) + [
                        kw for kw in getattr(
                            self, "temp_keywords_opp_end", [])
                        if kw not in v]
                elif k == "temp_keywords_next_end":
                    self.temp_keywords_next_end = list(v) + [
                        kw for kw in getattr(
                            self, "temp_keywords_next_end", [])
                        if kw not in v]
                elif k == "granted_branches":
                    # Step99E：暫時沉默到期還原授予分支（與
                    # temp_keywords 同例；永久沉默無快照，
                    # 此處不執行，授予保持清除）。
                    # 線B5：沉默期間新授予分支不被快照覆寫
                    _cur = getattr(self, "granted_branches", [])
                    self.granted_branches = copy.deepcopy(v) + [
                        b for b in _cur if b not in v]
                elif k == "perm_keywords":
                    # Step166：暫時沉默到期還原常駐授予清單
                    # 線B5：沉默期間新常駐授予（障壁/免傷等）
                    # 登記須保留，否則之後暫時授予到期誤清。
                    # 線D226：沉默期間已移除的常駐授予不復活登記
                    self.perm_keywords = [
                        kw for kw in v
                        if kw not in _lost_now or kw in getattr(
                            self, "perm_keywords", [])] + [
                        kw for kw in getattr(
                            self, "perm_keywords", [])
                        if kw not in v]
                elif k == "lost_keywords":
                    self.lost_keywords = list(v) + [
                        kw for kw in getattr(
                            self, "lost_keywords", [])
                        if kw not in v]
                elif k == "damage_cap":
                    # Step154：上限 tuple 還原（bool 化會毀值）
                    self.damage_cap = v or getattr(
                        self, "damage_cap", None)
                elif k == "attack_count":
                    # Step168：攻擊次數還原（bool 化會毀值）；
                    # 沉默期間新授予 double/triple 者取較大值，
                    # 不被快照覆寫（同 Step74 新授予保留原則）。
                    self.attack_count = max(
                        int(v or 1),
                        int(getattr(self, "attack_count", 1) or 1))
                    # 線D226：沉默期間移除雙重/三重者，快照次數
                    # 不復活（上限取排除已失去者的常駐 baseline
                    # 與現值較大者，期間新授予次數保留）。
                    _lost_multi = {
                        kw for kw in ("double_attack",
                                      "triple_attack")
                        if kw in _lost_now
                        and kw not in _granted_now}
                    if _lost_multi:
                        self.attack_count = min(
                            self.attack_count,
                            max(self._innate_attack_count(
                                    _lost_multi),
                                _count_now))
                elif k in ("can_attack", "can_face"):
                    setattr(self, k, bool(
                        v and not getattr(
                            self, "attacked_this_turn", False)))
                elif k in _lost_now and k not in _granted_now:
                    # 線D226：沉默期間已失去的關鍵字不復活
                    setattr(self, k, False)
                else:
                    # Step74：沉默期間新授予者不被快照覆寫
                    setattr(self, k, bool(v or getattr(self, k, False)))
            # Step199：快照還原的 until_end_of_turn 關鍵字與
            # 沉默同回合到期——還原後立即到期，否則多活一回合。
            # innate 以還原後狀態重算（常駐授予不誤清）。
            innate = set(card.get("keywords") or []) | set(
                (card.get("effects_v2") or {}).get("keywords") or [])
            innate.update(getattr(self, "perm_keywords", []))
            innate -= set(getattr(self, "lost_keywords", []))
            for kw in list(getattr(self, "temp_keywords", [])):
                if kw not in getattr(
                        self, "temp_keywords_opp_end", []) \
                        and kw not in getattr(
                            self, "temp_keywords_next_end", []):
                    _expire(kw)
            self.temp_keywords = []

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
        # 線C33：原 getattr 預設欄位一併直接存取（缺欄位走
        # except 逐欄預設，數值與原版逐位相同）；int 型別
        # 夾值改條件式（非 int 仍走 min/max，NaN 等邊界不變）。
        try:
            ambush, intimidate = self.ambush, self.intimidate
            evolved, super_evolved = self.evolved, self.super_evolved
            # Step103 A1：triple_attack 亦可再次攻擊（與 double_attack
            # 同通道位元；attack_count 實際次數由攻擊流程控制）
            # 線E16：常駐 attack_count>=2 無旗標亦算；
            # 剩餘 >=2 次才標記（打掉 1 次的三重仍有
            # 額外攻擊，extra_attack_used 同步此語意）。
            _ac = self.attack_count
            double_ready = ((self.double_attack
                             or self.triple_attack
                             or _ac >= 2)
                            and not self.extra_attack_used
                            and _ac - self.attacks_used >= 2)
            untargetable = self.untargetable
            cannot_attack = self.cannot_attack
            immune_damage = self.immune_damage
            barrier = self.barrier
            acted = self.acted_this_turn
            light_rune = self.light_rune
            silenced = self.silenced
            entered = self.entered_this_turn
        except AttributeError:
            ambush = getattr(self, "ambush", False)
            intimidate = getattr(self, "intimidate", False)
            evolved = getattr(self, "evolved", False)
            super_evolved = getattr(self, "super_evolved", False)
            double_ready = ((getattr(self, "double_attack", False)
                             or getattr(self, "triple_attack", False)
                             or getattr(self, "attack_count", 1) >= 2)
                            and not getattr(
                                self, "extra_attack_used", False)
                            and getattr(self, "attack_count", 1)
                            - getattr(self, "attacks_used", 0) >= 2)
            untargetable = getattr(self, "untargetable", False)
            cannot_attack = getattr(self, "cannot_attack", False)
            immune_damage = getattr(self, "immune_damage", False)
            barrier = getattr(self, "barrier", False)
            acted = getattr(self, "acted_this_turn", False)
            light_rune = getattr(self, "light_rune", False)
            silenced = getattr(self, "silenced", False)
            entered = getattr(self, "entered_this_turn", False)
        _cost = int((self.card_data or {}).get("cost", 0) or 0)
        # Step331：board 從者列閒置通道 18/19 放效果類別
        # 語意位（與 hand 同一組 14 位各半）；沉默時效果
        # 已失去，歸零。16/17 為斬殺比/距離（encode 覆寫）。
        _cat18, _cat19 = ((0.0, 0.0) if silenced else
                          board_category_channels(self.card_data))
        _atk, _hp = self.atk, self.hp
        _sevo = self.sevo_face
        vec[:] = (
            (0 if _cost < 0 else 10 if _cost > 10 else _cost) / 10.0,
            ((0 if _atk < 0 else 15 if _atk > 15 else _atk)
             if type(_atk) is int
             else min(15, max(0, _atk))) / 12.0,
            ((0 if _hp < 0 else 15 if _hp > 15 else _hp)
             if type(_hp) is int
             else min(15, max(0, _hp))) / 12.0,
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
            (1.0 - max(0, _hp) / self.max_hp
             if self.max_hp > 0 and _hp < self.max_hp else 0.0),
            # Step70 障壁以免傷通道 0.5 表示（形狀不變）
            (1.0 if (self.immune_turn or immune_damage)
             else 0.5 if barrier else 0.0),
            ((0 if _sevo < 0 else 5 if _sevo > 5 else _sevo)
             if type(_sevo) is int
             else min(5, max(0, _sevo))) / 5.0,
            0.0, 0.0, _cat18, _cat19,
            float(acted),
            float(light_rune),
            float(silenced),
            float(entered),
        )

    def to_feature_vector(self) -> np.ndarray:
        vec = np.zeros(ITEM_DIM, dtype=np.float32)
        self.write_feature_vector(vec)
        return vec


# 線F10：_metric 已知量測名（未知 metric 條件不發動）
_KNOWN_METRICS = frozenset({
    "my_hp", "opp_hp", "my_hand", "my_hand_count",
    "opp_hand", "opp_hand_count", "my_board", "my_board_count",
    "opp_board", "opp_board_count", "all_board_count", "my_graveyard",
    "opp_graveyard", "earth_sigils", "opp_earth_sigils", "combo_count", "evidence_count",
    "rally_count", "rally_this_turn", "drawn_this_turn", "fusion_count",
    "fusion_cost_sum", "self_fusion_cost_sum", "self_fusion_kind_count", "destroyed_shikigami_atk_sum_turn",
    "destroyed_shikigami_hp_sum_turn", "max_pp", "turn", "opp_ward",
    "my_ward", "my_light_rune", "opp_light_rune",
    "my_intimidate", "opp_intimidate",
    "my_ambush", "opp_ambush",
    "my_bane", "opp_bane", "my_drain", "opp_drain",
    "my_storm", "opp_storm", "my_rush", "opp_rush",
    "my_other_same_name_entered_count", "my_other_board", "my_amulet_count",
    "amulet_count", "opp_amulet_count", "faith_count", "skybound_count",
    "my_hand_spell", "my_hand_follower", "my_hand_amulet_count", "my_deck",
    "opp_deck", "my_hand_neutral_count", "deck_no_duplicates", "self_evolved",
    "self_super_evolved", "evolve_unlocked", "super_evolve_unlocked", "my_super_evolved_on_board",
    "hp_missing", "spellboost_count", "self_atk", "self_hp",
    "self_atk_minus_hp", "self_cost", "artifact_kinds_entered", "prev_turn_attacked_leader",
    "my_evolved_board_count", "my_board_cost_ge5_count", "my_board_original_cost_ge5_count", "evidence_acted_this_turn",
    "amulet_acted_this_turn", "last_discarded_count", "board_count_diff", "hp_lead",
    "last_shuffled_count", "used_costs_covered_count", "opp_hp_missing", "combo_plus_one",
    "fused_count", "my_last_words_board_count", "field_other_same_cost_as_context", "my_emblem_count", "opp_emblem_count",
    # 線A27：敵我超進化狀態/場上、生命手牌場面差、敵手牌類型、
    # 其他護符、目前PP（compile 條件三輪）
    "opp_super_evolved_state", "my_super_evolved_state",
    "opp_super_evolved_on_board", "hand_lead", "board_lead",
    "opp_hand_spell", "opp_hand_follower", "opp_hand_amulet_count",
    "my_other_amulet_count", "cur_pp", "opp_cur_pp",
    # 線C25：敵方PP最大值/進化・中立在場/滿場格數（compile 條件四輪）
    "opp_max_pp", "opp_evolved_board_count",
    "my_neutral_board_count", "opp_neutral_board_count",
    "my_board_slots", "opp_board_slots",
    # 線H25：進化點/超進化點剩餘（compile 條件）
    "my_ep", "my_sep", "opp_ep", "opp_sep",
    # 線C36：敵方信仰/連擊計數（原無 metric，compile 誤讀自己）
    "opp_faith_count", "opp_combo_count",
    # 線X254：敵方連携/敵方本回合連携（原無 metric，compile 誤讀自己）
    "opp_rally_count", "opp_rally_this_turn",
    # 線JQ255：同消費最大張數/最近抽牌費用/最近捨法術數/牌堆消失數
    "hand_same_cost_max_count", "last_drawn_cost",
    "last_discarded_spell_count", "last_banished_deck_count",
    "hand_top3_original_cost_diff",  # 線JS2b
})


def _soft_tail(value, scale):
    """Step331 縮放尾巴軟飽和：value<=scale 時與舊線性
    除法逐字相同（正常分布不變），超過後以指數尾巴
    壓縮至 scale 處 1.0、上限 1.25，保留尾巴區分度
    又不讓 turn=60 衝到 4.0 主導輸入。"""
    x = float(value or 0)
    if x <= scale:
        return x / scale
    import math as _math
    return 1.0 + 0.25 * (1.0 - _math.exp(-(x - scale) / scale))


def _amulet_identity_features(card) -> tuple:
    """護符身分/謝幕預覽/策動可用度（線KW255，不擴 ITEM24）。

    21: 卡id（缺則卡名）crc32 雜湊正規化，同卡恆同值。
    22: 謝幕曲預覽類別 召喚.8/抽牌.6/其他.5/傷害.4/回復.2/無0。
    23: 策動分支可用度，有策動 1/(1+費用)（費用未知 .5），無 0。
    """
    card = card or {}
    key = str(card.get("id") or card.get("card_id")
              or card.get("name") or "")
    ident = (zlib.crc32(key.encode("utf-8")) % 1000) / 1000.0 if key else 0.0
    preview = 0.0
    engage = 0.0
    branches = ((card.get("effects_v2") or {}).get("branches") or [])
    for b in branches:
        if not isinstance(b, dict):
            continue
        trig = b.get("trigger")
        if trig == "act":
            try:
                c = float(b.get("cost", b.get("engage_cost", 1)) or 0)
            except (TypeError, ValueError):
                c = 1.0
            engage = max(engage, 1.0 / (1.0 + max(0.0, c)))
        elif trig == "last_words":
            acts = b.get("actions") or []
            kinds = {a.get("type") or a.get("action") or ""
                     for a in acts if isinstance(a, dict)}
            if kinds & {"summon", "summon_follower", "summon_amulet"}:
                preview = max(preview, 0.8)
            elif kinds & {"draw", "draw_cards"}:
                preview = max(preview, 0.6)
            elif kinds & {"damage", "deal_damage"}:
                preview = max(preview, 0.4)
            elif kinds & {"heal", "restore_hp"}:
                preview = max(preview, 0.2)
            elif acts:
                preview = max(preview, 0.5)
    return (ident, preview, engage)


class SVHeadlessEnv:
    """無 UI 極速對戰模擬器：支援連擊、土印、死靈術、增幅與超進化分支"""
    __slots__ = (
        "turn", "active", "first_player", "hp", "max_pp", "cur_pp", "ep", "sep", "extra_pp_used",
        # Step340 職業身分：player_class=[class_id或0,同]、
        # class_masked=[對手遮蔽unknown與否x2]（None未決定）
        "player_class", "class_masked",
        "combo_count", "earth_sigils", "graveyard", "has_super_evolved",
        "hands", "decks", "boards", "done", "winner",
        # Step111E：本 step 內首次致死方（0/1），未致死為 None。
        # 終局以首次致死方判負（官方 Q&A：依序傷害先致死者先敗、
        # 同時傷害行動方敗；見 REPORT_E.md W2/W3/W4）。
        "_first_lethal", "_deck_out",
        "last_illegal_action", "illegal_count",
        # Step22: rng（隨機目標/棄牌，determinized 語意：clone 複製
        # rng 狀態，同一搜尋分支的隨機結果一致）、WB 計數器與
        # 策動待觸發佇列、主戰者生命上限。預設值皆為舊行為。
        "rng", "max_hp_leader", "leader_barrier",
        "evidence_count", "rally_count",
        "fusion_count", "fusion_cost_sum", "pending_act", "_trigger_depth",
        # Step23 Gemini 修正欄位（Step25E 自 step23 移植）
        "pp_lock_next", "rally_this_turn", "drawn_this_turn",
        # Step70 信仰/護符計數/墓地身分/進化次數
        "faith_count", "faith_peak", "faith_completions",
        "amulet_count", "graveyard_cards",
        # Step136：本局已被破壞的從者池（亡者召還專用；
        # 與 graveyard_cards 墓地身分分開，捨棄/融合/燒牌
        # 進墓地者不在此池）
        "destroyed_followers",
        # Step167：本局已被破壞的卡片池（從者+護符，
        # copy/summon_from_destroyed 專用；捨棄/融合/燒牌/
        # 已使用法術/放逐/消失/回手不入池）
        "destroyed_cards", "burned_cards",
        "evolve_count",
        # Step71：每方本場已進場卡名累計（離場仍保留）
        "entered_name_counts",
        # Step71：開局留換各方實際換掉張數（回放/診斷）
        "mulligan_replaced", "mulligan_detail",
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
        "_in_discarded_trigger",
        # Step99 D1：最近一次洗手回牌堆張數（10932120）
        "last_shuffled_count",
        "once_per_turn_used", "_last_summoned", "_last_added_hand",
        "_summoned_this_resolution", "_deferred_damaged",
        # Step171：進場紀錄（回放標示入場來源，如亡者召還）
        "_entered_log", "_vanished_log", "_pending_vanish",
        "_last_vanished_opp_follower",
        # Step99E：最近一次 _draw_cards 實際抽到的卡（_last_drawn，
        # 供 draw_then_summon_drawn 判定；clone 清空，與
        # _last_added_hand 同一生命週期模式）與本局各方已使用
        # 卡片的原始消費集合（used_costs[side]=set[int]，供
        # used_costs_cover_1_to_8 條件；clone 複製集合）。
        "_last_drawn", "used_costs",
        "_in_hand_trigger", "_seq_state", "_ctx_card",
        # Step99A：本回合被破壞的式神從者原始攻/血合計
        # （90034120）與本 trigger 內指定目標是否為自己護符
        # （10663210/10664110）的旗標。
        "destroyed_shikigami_atk_sum_turn",
        "destroyed_shikigami_hp_sum_turn",
        "_last_target_is_my_amulet",
        # Step103B：最近一次 ally_attack 是否打從者（10864110
        # 躍進的姊妹紋章 event_target_is_follower 讀取；step()
        # 攻擊流程於分派 ally_attack 前設定，clone 歸零）。
        "_last_attack_vs_follower",
        # 線JQ255
        "last_drawn_cost", "last_discarded_spell_count",
        "last_banished_deck_count", "_random_unactivated_used",
    )

    def __init__(self, deck0: list = None, deck1: list = None,
                 seed: int = None):
        self.turn = 1
        self.active = 0
        # 第一層 Batch A：先攻座位解耦。預設 0＝訓練/沙盒
        # 語意（先攻恆 seat0）完全不變；live 快照我方後攻時
        # 寫入 1（我方 seat0 為後攻、對手 seat1 為先攻）。
        self.first_player = 0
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
        # 線AL254：主戰者屏障（GameWith 屏障定義含主戰者：
        # 下一次傷害變0後失去、不可疊加）。現行覆寫無授予
        # 卡，狀態先承載供 gain_keyword target=leader 使用；
        # 觀測編碼未含（契約32不動，整合時留意）。
        self.leader_barrier = [False, False]
        # Step136：證據是場上證據護符攜帶的證據數，不是
        # 每回合累積的計數器；開局場上無證據護符，故為 0。
        # evidence_count 僅為場上實體的同步快取（感知快照
        # 無實體身分時可作估計值保留，見 _sync_evidence_count）。
        self.evidence_count = [0, 0]
        self.rally_count = [0, 0]
        self.rally_this_turn = [0, 0]
        self.drawn_this_turn = [0, 0]  # Step145 貪婪
        self.fusion_count = [0, 0]
        # Step91：融合素材消費合計（90072110 進攻的創造物變身條件）
        self.fusion_cost_sum = [0, 0]
        self.pp_lock_next = [0, 0]
        self.faith_count = [0, 0]
        # Step360 信仰儀器（metrics-only）：峰值/完成次數
        self.faith_peak = [0, 0]
        self.faith_completions = [0, 0]
        self.amulet_count = [0, 0]
        self.graveyard_cards = [[], []]
        self.destroyed_followers = [[], []]
        self.destroyed_cards = [[], []]
        self.burned_cards = [[], []]  # Step196 燒牌區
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
        self._in_discarded_trigger = False
        # Step99 D1：最近一次 shuffle_hand_to_deck 實際洗回
        # 張數（仿 last_discarded_count；draw 以 value_source
        # 讀取，見 _metric）
        self.last_shuffled_count = [0, 0]
        self.last_drawn_cost = [0, 0]  # 線JQ255
        self.last_discarded_spell_count = [0, 0]
        self.last_banished_deck_count = [0, 0]
        self._random_unactivated_used = {}
        # Step99A：本回合被破壞的式神從者原始攻/血合計
        # （90034120；回合開始歸零，見 step() action 158）
        self.destroyed_shikigami_atk_sum_turn = [0, 0]
        self.destroyed_shikigami_hp_sum_turn = [0, 0]
        # Step99A：本 trigger 內先前破壞動作指定的目標是否
        # 為自己的護符卡（10663210/10664110 獎勵分支讀取；
        # execute_compiled_branches 入口清零、出口還原）
        self._last_target_is_my_amulet = [False, False]
        # Step103B：最近一次 ally_attack 的目標是否為從者
        # （10864110 躍進的姊妹紋章 event_target_is_follower
        # 讀取；step() 攻擊流程於分派前設定，見 _fire_board_triggers
        # 前的賦值；clone 歸零，與 _last_target_is_my_amulet 同例）
        self._last_attack_vs_follower = False
        self.once_per_turn_used = set()
        self._last_summoned = []
        self._last_added_hand = []
        # Step153：本次 execute_compiled_branches 結算內全部
        # 進場者（just_summoned_all 目標用）；結算外為 None。
        self._summoned_this_resolution = None
        self._deferred_damaged = None  # Step199
        self._entered_log = []
        self._vanished_log = []
        self._pending_vanish = []
        # Step99E：最近一次抽牌記錄（見 __slots__）與已使用
        # 原始消費集合（見 __slots__；step() 出牌路徑記錄）。
        self._last_drawn = []
        self.used_costs = [set(), set()]
        # Step99 D2：最後消失的敵方從者快照（見 _snapshot_vanished；
        # banish 時寫入、opp_card_vanished 分支同步讀取、clone 清空，
        # 與 _last_summoned / _last_added_hand 同一生命週期模式）
        self._last_vanished_opp_follower = None
        self._in_hand_trigger = False
        self._seq_state = {}
        self._ctx_card = None
        self.decks = [list(deck0 or []), list(deck1 or [])]
        # Step340：職業由牌組多數非中立 class_id 推斷
        # （1-7；無/全中立=0 unknown），live 快照另行寫入。
        def _infer_class(cards):
            counts = {}
            for _c in cards:
                try:
                    _cid = int((_c or {}).get("class_id") or 0)
                except (TypeError, ValueError, AttributeError):
                    continue
                if 1 <= _cid <= 7:
                    counts[_cid] = counts.get(_cid, 0) + 1
            return max(counts, key=counts.get) if counts else 0
        self.player_class = [_infer_class(self.decks[0]),
                             _infer_class(self.decks[1])]
        self.class_masked = [None, None]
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
        # Step138：回放需看見開局留換過程，記錄雙方明細
        # （原起手4張/保留/換掉/換入），不只換掉張數。
        self.mulligan_detail = [{}, {}]
        self.mulligan_replaced = [
            len(self._perform_opening_mulligan(0)),
            len(self._perform_opening_mulligan(1)),
        ]
        if self.decks[0] and len(self.hands[0]) < MAX_HAND:
            self.hands[0].append(self.decks[0].pop())
            # Step183：先攻第 5 張為回合抽牌，計入本回合抽牌
            # （貪婪判定；後攻回合抽牌走 _draw_cards 同樣計入，
            # 開局留換的替代牌不計）。
            self.drawn_this_turn[0] = 1
        # Step74：起手牌奧義計數自開局起算
        self.hands = [[self._stamp_skybound(c, side)
                       for c in self.hands[side]]
                      for side in (0, 1)]
        # 線JW255：信仰開局實體——牌組（含起手）含信仰來源卡
        # 時，開局即在領袖區累積（官方 specific type4）。
        # 以紋章實體承載（同領袖區上限5/觸發分派），is_faith
        # 標記供 remove_emblems 排除（信仰非紋章，不可被
        # 紋章破壞效果移除；官方原文未明載移除手段，保守）。
        for _side in (0, 1):
            _seen = set()
            for _c in list(self.decks[_side]) + \
                    list(self.hands[_side]):
                _cid = _card_source_id(_c)
                if _cid in FAITH_SOURCES and _cid not in _seen:
                    _seen.add(_cid)
                    _fname, _fbranches = FAITH_SOURCES[_cid]
                    self.emblems[_side].append({
                        "name": f"信仰：{_fname}",
                        "is_faith": True,
                        "faith_source_id": _cid,
                        "type": "amulet", "cost": 0,
                        "countdown": None,
                        "effects_v2": {
                            "target_mode": "none",
                            "keywords": [],
                            "branches": copy.deepcopy(
                                _fbranches)}})
        self.boards: list[list[Follower]] = [[], []]
        self.done = False
        self.winner = -1
        self._first_lethal = None  # Step111E：見 __slots__ 註解
        self._deck_out = None  # 線C4：牌庫抽乾立即敗北方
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
        # Step143：明細帶費用，回放展示可直接讀曲線
        def _label(c):
            # Step162：從者明細帶體質 ⚔攻 ♥血
            label = (f"{int(c.get('cost', 0) or 0)}費·"
                     f"{c.get('name') or ''}")
            if c.get("type") in (1, "follower"):
                label += (f" ⚔{int(c.get('atk', 0) or 0)}"
                          f" ♥{int(c.get('hp', 0) or 0)}")
            return label
        _initial = [_label(c) for c in hand]
        replace = mulligan_replace_indices(
            hand, hand + deck, is_second=(side == 1))
        replace = replace[:len(deck)]
        if not replace:
            self.mulligan_detail[side] = {
                "initial": _initial, "kept": list(_initial),
                "replaced": [], "replacements": []}
            return []
        replaced_cards = [hand[idx] for idx in replace]
        replacements = [deck.pop() for _ in replace]
        for idx, card in zip(replace, replacements):
            hand[idx] = card
        deck.extend(replaced_cards)
        self.rng.shuffle(deck)
        self.mulligan_detail[side] = {
            "initial": _initial,
            "kept": [_initial[i] for i in range(len(_initial))
                     if i not in set(replace)],
            "replaced": [_label(c) for c in replaced_cards],
            "replacements": [_label(c) for c in replacements]}
        return replace

    @staticmethod
    def _copy_card_dict(c, _memo=None):
        """卡 dict 深複製（線BV255）：與 clone 內 _cc 同語意
        （memo 保身分、branches 定義唯讀共享、dict/list 遞迴、
        純量原樣）。copy-on-draw：clone 牌堆只複製 list、卡
        dict 與本體共享，卡離開牌堆（抽/檢索/拉怪/燒牌）或
        牌堆內觸發結算前才以此複製，分支改寫不污染本體。"""
        if type(c) is not dict and not isinstance(c, dict):
            return c
        if _memo is None:
            _memo = {}
        hit = _memo.get(id(c))
        if hit is not None:
            return hit
        out = dict(c)
        _memo[id(c)] = out
        for _k, _v in out.items():
            if _k == "branches":
                continue
            _tv = type(_v)
            if _tv is dict:
                out[_k] = SVHeadlessEnv._copy_card_dict(_v, _memo)
            elif _tv is list:
                out[_k] = [SVHeadlessEnv._copy_card_dict(x, _memo)
                           if type(x) is dict
                           or isinstance(x, dict) else x
                           for x in _v]
            elif _tv is str or _tv is int or _tv is float \
                    or _tv is bool or _v is None:
                pass
            elif isinstance(_v, dict):
                out[_k] = SVHeadlessEnv._copy_card_dict(_v, _memo)
            elif isinstance(_v, list):
                out[_k] = [SVHeadlessEnv._copy_card_dict(x, _memo)
                           if isinstance(x, dict) else x
                           for x in _v]
        return out

    def clone(self) -> "SVHeadlessEnv":
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        env.turn, env.active = self.turn, self.active
        env.first_player = getattr(self, "first_player", 0) or 0
        env.player_class = list(getattr(
            self, "player_class", (0, 0)))
        env.class_masked = list(getattr(
            self, "class_masked", (None, None)))
        env.hp = [self.hp[0], self.hp[1]]
        env.max_pp, env.cur_pp = [self.max_pp[0], self.max_pp[1]], [self.cur_pp[0], self.cur_pp[1]]
        env.ep, env.sep = [self.ep[0], self.ep[1]], [self.sep[0], self.sep[1]]
        env.extra_pp_used = [self.extra_pp_used[0], self.extra_pp_used[1]]

        env.combo_count = [self.combo_count[0], self.combo_count[1]]
        env.earth_sigils = [self.earth_sigils[0], self.earth_sigils[1]]
        env.graveyard = [self.graveyard[0], self.graveyard[1]]
        env.has_super_evolved = [self.has_super_evolved[0], self.has_super_evolved[1]]

        # Step199：手牌/牌堆卡 dict 逐張複製。
        # 線H9：巢狀 keywords/effects_v2/_buff_base 與
        # pending_act/護符實體 card/各身分池卡 dict 原與
        # 本體共享，搜尋分支原地改寫（策動 buff_self、
        # 倒數實體化等）污染本體。memo 深複製卡 dict，
        # 同一物件在 clone 內仍同一（entity card 與
        # pending_act 身分比對不破）。
        _memo = {}
        _memo_get = _memo.get

        # 線D35：clone 熱路徑。語意與原版逐字相同（memo 深複製、
        # branches 共享、dict/list 子類別仍遞迴、tuple/set 等
        # 其他型別共享），僅換判型方式：常見純量以 type identity
        # 快判免兩次 isinstance、memo 以 get 免 in+索引兩次查找、
        # items 直接迭代（只改既有鍵值，不增刪鍵）免 list() 配置。
        def _cc(c):
            if type(c) is not dict and not isinstance(c, dict):
                return c
            _cid = id(c)  # 線BE255：memo 查詢/寫入共用一次 id()
            hit = _memo_get(_cid)
            if hit is not None:
                return hit
            out = dict(c)
            _memo[_cid] = out
            for _k, _v in out.items():
                if _k == "branches":
                    continue  # 分支定義唯讀，共享免拖慢 clone
                _tv = type(_v)
                if _tv is dict:
                    out[_k] = _cc(_v)
                elif _tv is list:
                    # 線BE255：keywords（list[str]）/tribes
                    # （list[int]）元素恆為純量，list() 淺複製
                    # 與逐元素 _cc 結果相同（Follower.clone
                    # 對 keywords 已同例）；list 子類別不走
                    # 此路徑，仍由下方 isinstance 分支遞迴。
                    if _k == "keywords" or _k == "tribes":
                        out[_k] = list(_v)
                    else:
                        out[_k] = [_cc(x) if type(x) is dict
                                   or isinstance(x, dict) else x
                                   for x in _v]
                elif _tv is str or _tv is int or _tv is float \
                        or _tv is bool or _v is None:
                    pass
                elif isinstance(_v, dict):
                    out[_k] = _cc(_v)
                elif isinstance(_v, list):
                    out[_k] = [_cc(x) if isinstance(x, dict)
                               else x for x in _v]
            return out

        # 線BV255 copy-on-draw：牌堆卡 dict 與本體共享（只複製
        # list 保 pop/shuffle/插入獨立），離堆時 _copy_card_dict
        # 複製（_draw_cards/tutor/summon_from_deck/燒牌），牌堆
        # 內觸發與 buff_deck 亦先複製，分支改寫不污染本體。
        # 原逐張深複製約佔 clone 成本大半（牌堆 35+34 實測）。
        env.decks = [list(self.decks[0]), list(self.decks[1])]
        env.hands = [list(map(_cc, self.hands[0])),
                     list(map(_cc, self.hands[1]))]
        env.boards = [list(map(Follower.clone, self.boards[0])),
                      list(map(Follower.clone, self.boards[1]))]
        env.done, env.winner = self.done, self.winner
        env._first_lethal = getattr(self, "_first_lethal", None)
        env._deck_out = getattr(self, "_deck_out", None)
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
        # 線D35：getattr 預設改共享不可變常數（僅被 list()/迭代
        # 複製，從不原地改寫），免每次 clone 配置預設 list/set/dict。
        _z, _f, _e = (0, 0), (False, False), ([], [])
        env.max_hp_leader = list(getattr(self, "max_hp_leader", (20, 20)))
        env.leader_barrier = list(getattr(
            self, "leader_barrier", _f))
        env.evidence_count = list(getattr(self, "evidence_count", _z))
        env.rally_count = list(getattr(self, "rally_count", _z))
        env.fusion_count = list(getattr(self, "fusion_count", _z))
        env.fusion_cost_sum = list(getattr(
            self, "fusion_cost_sum", _z))
        env.pending_act = [list(map(_cc, x)) for x in
                           getattr(self, "pending_act", _e)]
        env._trigger_depth = getattr(self, "_trigger_depth", 0)
        env.pp_lock_next = list(getattr(self, "pp_lock_next", _z))
        env.rally_this_turn = list(getattr(self, "rally_this_turn", _z))
        env.drawn_this_turn = list(getattr(self, "drawn_this_turn", _z))
        env.faith_count = list(getattr(self, "faith_count", _z))
        env.faith_peak = list(getattr(self, "faith_peak", _z))
        env.faith_completions = list(getattr(
            self, "faith_completions", _z))
        env.amulet_count = list(getattr(self, "amulet_count", _z))
        # 線CG255：墓地/已破壞/燒牌池只複製 list、卡 dict
        # 與本體共享（後期池逾百張，逐張深複製約佔 clone
        # 三分之二）。池條目視為不可變紀錄：全部離池路徑
        # 先 dict() 複製才入手/進場（墓地回收、亡者召還、
        # copy/summon_from_destroyed），手牌/場上改寫皆寫
        # 複本頂層或重綁巢狀 list，不原地改池條目；燒牌池
        # 無離池路徑。list 獨立使 clone 內 append/remove
        # （破壞登記、墓地回收移除）不動本體。注意：池條目
        # 若與活卡同一物件（手刻 env 別名），clone 內活卡
        # 為深複本、池條目仍指本體物件，身分不再相同。
        env.graveyard_cards = [list(x) for x in getattr(
            self, "graveyard_cards", _e)]
        env.destroyed_followers = [list(x) for x in getattr(
            self, "destroyed_followers", _e)]
        env.destroyed_cards = [list(x) for x in getattr(
            self, "destroyed_cards", _e)]
        env.burned_cards = [list(x) for x in getattr(
            self, "burned_cards", _e)]
        env.evolve_count = list(getattr(self, "evolve_count", _z))
        env.evolved_this_turn = list(getattr(
            self, "evolved_this_turn", _f))
        env.entered_name_counts = list(map(dict, getattr(
            self, "entered_name_counts", ({}, {}))))
        env.mulligan_replaced = list(getattr(
            self, "mulligan_replaced", _z))
        env.mulligan_detail = list(map(dict, getattr(
            self, "mulligan_detail", ({}, {}))))
        env.amulet_entities = [
            [{**e, "card": _cc(e.get("card"))}
             if isinstance(e, dict) else e
             for e in side] for side in getattr(
                self, "amulet_entities", _e)]
        # Step87（emblem dict 複製，倒數不與本體共享）
        # Step108A：舊版先以 [list(x) ...] 建一份再立即以
        # dict 複製版覆寫，白做一次淺複製；改為一次到位，
        # 結果與舊版第二式逐字相同。
        env.emblems = [list(map(_cc, side)) for side in getattr(
            self, "emblems", _e)]
        env.prev_attacked_leader = list(getattr(
            self, "prev_attacked_leader", _f))
        env.attacked_leader_this_turn = list(getattr(
            self, "attacked_leader_this_turn", _f))
        env.amulet_acted_this_turn = list(getattr(
            self, "amulet_acted_this_turn", [0, 0]))
        env.evidence_acted_this_turn = list(getattr(
            self, "evidence_acted_this_turn", [0, 0]))
        env.artifact_kinds_entered = list(map(list, getattr(
            self, "artifact_kinds_entered", _e)))
        env.last_discarded_count = list(getattr(
            self, "last_discarded_count", [0, 0]))
        env._in_discarded_trigger = getattr(
            self, "_in_discarded_trigger", False)
        env.last_shuffled_count = list(getattr(
            self, "last_shuffled_count", [0, 0]))
        env.last_drawn_cost = list(getattr(self, "last_drawn_cost", [0, 0]))
        env.last_discarded_spell_count = list(getattr(self, "last_discarded_spell_count", [0, 0]))
        env.last_banished_deck_count = list(getattr(self, "last_banished_deck_count", [0, 0]))
        env._random_unactivated_used = {k: set(v) for k, v in getattr(self, "_random_unactivated_used", {}).items()}
        # Step99A：式神合計 clone 複製（搜尋分支一致）；
        # 目標旗標只在單次 execute 內有效，clone 歸零。
        env.destroyed_shikigami_atk_sum_turn = list(getattr(
            self, "destroyed_shikigami_atk_sum_turn", _z))
        env.destroyed_shikigami_hp_sum_turn = list(getattr(
            self, "destroyed_shikigami_hp_sum_turn", _z))
        env._last_target_is_my_amulet = [False, False]
        # Step103B：攻擊目標旗標只在單次 ally_attack 分派內有效，
        # clone 歸零（與 _last_target_is_my_amulet 同例）。
        env._last_attack_vs_follower = False
        env.once_per_turn_used = set(getattr(
            self, "once_per_turn_used", _EMPTY_SET))
        env._last_summoned = []
        env._last_added_hand = []
        env._summoned_this_resolution = None  # Step153
        env._deferred_damaged = None  # Step199
        env._entered_log = []  # Step171 clone 不繼承進場紀錄
        env._vanished_log = []
        env._pending_vanish = []
        # Step99E：抽牌記錄只在單次 execute 內有效，clone 清空
        # （與 _last_added_hand 同例）；已使用消費集合複製
        # （搜尋分支各自累計，不共用同一 set）。
        env._last_drawn = []
        env.used_costs = list(map(set, getattr(
            self, "used_costs", (_EMPTY_SET, _EMPTY_SET))))
        env._last_vanished_opp_follower = None
        env._in_hand_trigger = False
        env._seq_state = dict(getattr(self, "_seq_state", _EMPTY_DICT))
        env._ctx_card = None
        # Step28C：clone 已逐欄補齊 Step22/23 欄位（缺欄位用
        # 預設），故標記 ready；唯 rng 為 None 的手刻 env 例外，
        # 交 _ensure_state 補播種（與原版行為相同）。
        env._state_ready = src_rng is not None
        return env

    def _ensure_state(self):
        """手刻 env（__new__ 後逐欄位賦值）補 Step22/23 欄位預設。

        逐欄位補缺（Step25E）：已有值（含感知層先寫入的計數器）
        不覆寫；evidence 預設 [0, 0]（Step136：證據來自場上
        證據護符，開局與未知狀態皆不憑回合推導）。
        Step28C：_state_ready 旗標快速路徑（__init__/clone/
        首次補齊後設定）；手刻 env 無旗標走原逐欄補缺。
        """
        if getattr(self, "_state_ready", False):
            return
        if getattr(self, "rng", None) is None:
            self.rng = FastRNG(random.getrandbits(64))
        for attr, default in (
                ("first_player", 0),
                ("player_class", [0, 0]),
                ("class_masked", [None, None]),
                ("max_hp_leader", [20, 20]),
                ("leader_barrier", [False, False]),
                ("evidence_count", [0, 0]),
                ("rally_count", [0, 0]),
                ("rally_this_turn", [0, 0]),
                ("drawn_this_turn", [0, 0]),
                ("fusion_count", [0, 0]),
                # Step91：融合素材消費合計（見 fusion_count）
                ("fusion_cost_sum", [0, 0]),
                ("pp_lock_next", [0, 0]),
                ("pending_act", [[], []]),
                ("faith_count", [0, 0]),
                ("faith_peak", [0, 0]),
                ("faith_completions", [0, 0]),
                ("amulet_count", [0, 0]),
                ("graveyard_cards", [[], []]),
                ("destroyed_followers", [[], []]),
                ("destroyed_cards", [[], []]),
                ("burned_cards", [[], []]),
                ("evolve_count", [0, 0]),
                ("evolved_this_turn", [False, False]),
                ("entered_name_counts", [{}, {}]),
                ("mulligan_replaced", [0, 0]),
                ("mulligan_detail", [{}, {}]),
                ("amulet_entities", [[], []]),
                ("emblems", [[], []]),
                ("prev_attacked_leader", [False, False]),
                ("attacked_leader_this_turn", [False, False]),
                ("amulet_acted_this_turn", [0, 0]),
                ("evidence_acted_this_turn", [0, 0]),
                ("artifact_kinds_entered", [[], []]),
                ("last_discarded_count", [0, 0]),
                ("_in_discarded_trigger", False),
                # Step99 D1：最近一次洗手回牌堆張數（見 __init__）
                ("last_shuffled_count", [0, 0]),
                ("last_drawn_cost", [0, 0]),
                ("last_discarded_spell_count", [0, 0]),
                ("last_banished_deck_count", [0, 0]),
                ("_random_unactivated_used", {}),
                # Step99A：式神合計（見 __init__）與目標旗標
                ("destroyed_shikigami_atk_sum_turn", [0, 0]),
                ("destroyed_shikigami_hp_sum_turn", [0, 0]),
                ("_last_target_is_my_amulet", [False, False]),
                # Step103B：最近一次攻擊目標是否為從者（見 __init__）
                ("_last_attack_vs_follower", False),
                ("once_per_turn_used", set()),
                ("_last_summoned", []),
                ("_last_added_hand", []),
                ("_summoned_this_resolution", None),
                ("_deferred_damaged", None),
                ("_entered_log", []),
                ("_vanished_log", []),
                ("_pending_vanish", []),
                # Step99E：抽牌記錄與已使用消費集合（見 __init__）
                ("_last_drawn", []),
                ("used_costs", [set(), set()]),
                ("_last_vanished_opp_follower", None),
                ("_in_hand_trigger", False),
                ("_seq_state", {}),
                ("_ctx_card", None),
                ("_first_lethal", None),
                ("_deck_out", None),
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
            return sum(1 for f in self.boards[p] if f.hp > 0)
        if name in ("opp_board", "opp_board_count"):
            return sum(1 for f in self.boards[opp] if f.hp > 0)
        if name == "all_board_count":
            return sum(1 for f in self.boards[p] + self.boards[opp] if f.hp > 0)
        if name == "my_graveyard":
            return int(self.graveyard[p])
        if name == "opp_graveyard":
            return int(self.graveyard[opp])
        if name == "earth_sigils":
            self._sync_earth_sigils(p)
            return int(self.earth_sigils[p])
        if name == "opp_earth_sigils":
            self._sync_earth_sigils(1 - p)
            return int(self.earth_sigils[1 - p])
        if name == "combo_count":
            return int(self.combo_count[p])
        if name == "opp_combo_count":
            # 線C36：敵方連擊不含本卡（static +1 只適用自己）
            return int(self.combo_count[opp])
        if name == "evidence_count":
            # Step136：場上有證據護符實體時以其實體證據數
            # 為準；無實體保留感知估計值。
            self._sync_evidence_count(p)
            return int(self.evidence_count[p])
        if name == "rally_count":
            return int(self.rally_count[p])
        if name == "rally_this_turn":
            return int(getattr(self, "rally_this_turn", [0, 0])[p])
        if name == "opp_rally_count":
            return int(self.rally_count[opp])
        if name == "opp_rally_this_turn":
            return int(getattr(self, "rally_this_turn", [0, 0])[opp])
        if name == "drawn_this_turn":
            return int(getattr(self, "drawn_this_turn", [0, 0])[p])
        if name == "fusion_count":
            return int(self.fusion_count[p])
        # Step91：融合消費合計（本局）與此卡融合消費合計
        #（90072110 進攻的創造物變身條件；condition_metric 讀取）
        if name == "fusion_cost_sum":
            return int(self.fusion_cost_sum[p])
        if name == "self_fusion_cost_sum":
            return int((card or {}).get("fused_cost_sum", 0))
        # Step99B：此卡融合素材種類數（90073110 破滅的創造物α
        # 變身條件；condition_metric 讀取）。種類以素材卡名去重
        # （β 與 γ 算 2 種，同名重複不重複計）；讀取時再以 set
        # 去重，手寫 dict 即使列表含重複亦正確。
        if name == "self_fusion_kind_count":
            kinds = (card or {}).get("fused_kinds") or []
            return len({str(k) for k in kinds})
        # Step99A：本回合被破壞的式神從者原始攻/血合計
        # （90034120 進場 +X/+Y 的 value_source；_cleanup_
        # dead_followers 累計，回合開始歸零）
        if name == "destroyed_shikigami_atk_sum_turn":
            return int(getattr(
                self, "destroyed_shikigami_atk_sum_turn",
                [0, 0])[p])
        if name == "destroyed_shikigami_hp_sum_turn":
            return int(getattr(
                self, "destroyed_shikigami_hp_sum_turn",
                [0, 0])[p])
        if name == "max_pp":
            return int(self.max_pp[p])
        if name == "turn":
            return int(self.turn)
        if name == "opp_ward":
            # 線E22：改計數（原 any 0/1，「守護從者為2個以上」
            # 門檻永不成立）；>=1/==0 既有語意不變。
            return sum(1 for f in self.boards[opp]
                       if f.ward and f.hp > 0)
        if name == "last_drawn_cost":
            # 線JP255：最近抽取/檢索卡消費值（波搖花的裁斷）
            _ld = getattr(self, "_last_drawn", []) or []
            return int(_ld[-1].get("cost") or 0) if _ld else 0
        if name == "my_ward":
            return sum(1 for f in self.boards[p]
                       if f.ward and f.hp > 0)
        if name == "opp_light_rune":
            # 線E24：光紋條件計數（比照 my/opp_ward）
            return sum(1 for f in self.boards[opp]
                       if getattr(f, "light_rune", False)
                       and f.hp > 0)
        if name == "my_light_rune":
            return sum(1 for f in self.boards[p]
                       if getattr(f, "light_rune", False)
                       and f.hp > 0)
        if name == "opp_intimidate":
            # 線E25：威壓條件計數（比照 my/opp_ward）
            return sum(1 for f in self.boards[opp]
                       if getattr(f, "intimidate", False)
                       and f.hp > 0)
        if name == "my_intimidate":
            return sum(1 for f in self.boards[p]
                       if getattr(f, "intimidate", False)
                       and f.hp > 0)
        if name == "opp_ambush":
            # 線E26：潛行條件計數（比照 my/opp_intimidate；
            # 已解除潛行者 ambush=False 自然不計）
            return sum(1 for f in self.boards[opp]
                       if getattr(f, "ambush", False)
                       and f.hp > 0)
        if name == "my_ambush":
            return sum(1 for f in self.boards[p]
                       if getattr(f, "ambush", False)
                       and f.hp > 0)
        if name in ("my_bane", "opp_bane", "my_drain", "opp_drain"):
            # 線E28：必殺/吸血條件計數（比照 my/opp_ambush）
            _side = p if name.startswith("my_") else opp
            _attr = name.split("_", 1)[1]
            return sum(1 for f in self.boards[_side]
                       if getattr(f, _attr, False) and f.hp > 0)
        if name in ("my_storm", "opp_storm", "my_rush", "opp_rush"):
            # 線E32：疾馳/突進條件計數（_storm_rush_state 含
            # 授予、排除沉默卡面/已失去，比照 my/opp_ambush）
            _board = self.boards[p if name.startswith("my_") else opp]
            _idx = 0 if name.endswith("storm") else 1
            return sum(1 for f in _board
                       if f.hp > 0 and f._storm_rush_state()[_idx])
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
                       if f is not self_follower and f.hp > 0)
        if name in ("my_amulet_count", "amulet_count"):
            # Step137：土之印/證據皆為一張護符實體，計數
            # 為護符張數而非攜帶數量合計。
            return int(getattr(self, "amulet_count", [0, 0])[p])
        if name == "opp_amulet_count":
            return int(getattr(self, "amulet_count", [0, 0])[opp])
        if name == "faith_count":
            return int(getattr(self, "faith_count", [0, 0])[p])
        if name == "opp_faith_count":
            return int(getattr(self, "faith_count", [0, 0])[opp])
        if name == "skybound_count":
            # 奧義計數（官方）：目前回合數＋此卡在手期間
            # 自己從者進化次數。戳記只記進手時進化次數，
            # 回合數用當下值（神抽進手即有回合數計數，
            # 非自進手起算回合）。無戳記退回全域近似。
            frozen = (card or {}).get("_skybound_frozen")
            if frozen is not None:
                return int(frozen)
            evo = int(getattr(self, "evolve_count", [0, 0])[p])
            base = (card or {}).get("_skybound_base")
            if base is not None:
                return int(self.turn) + max(0, evo - int(base))
            return int(self.turn) + evo
        if name == "my_hand_spell":
            return sum(1 for c in self.hands[p]
                       if self._normalized_card_type(c) == "spell")
        if name == "my_hand_follower":
            return sum(1 for c in self.hands[p]
                       if self._normalized_card_type(c) == "follower")
        if name == "my_hand_amulet_count":
            # Step111E：10761120 官方「自己手牌中的護符卡張數」。
            # 注意與 my_amulet_count 區分：後者計戰場護符＋土之印。
            return sum(1 for c in self.hands[p]
                       if self._normalized_card_type(c) == "amulet")
        if name == "my_deck":
            return len(self.decks[p])
        if name == "opp_deck":
            return len(self.decks[opp])
        if name == "my_hand_neutral_count":
            # Step140：手牌中立卡張數（class_id 0；10903110）
            return sum(
                1 for c in self.hands[p]
                if str(c.get("class_id", c.get(
                    "clan", c.get("class", "")))) == "0")
        if name.startswith("all_other_board_original_cost_") \
                and name.endswith("_count"):
            # Step140：全場（雙方）其他原始消費 N 卡片數，
            # 含護符（10501110 妙筆精怪官方「戰場上」）
            _t = name[len("all_other_board_original_cost_"):-6]
            if _t.isdigit():
                _want = int(_t)
                _n = 0
                for _side in (p, opp):
                    _n += sum(
                        1 for f in self.boards[_side]
                        if f.hp > 0
                        and f is not self_follower
                        and self._follower_cost(f) == _want)
                    _n += sum(
                        1 for e in self.amulet_entities[_side]
                        if e.get("card") is not card
                        and int((e.get("card") or {}).get(
                            "cost", 0) or 0) == _want)
                return _n
        if name == "deck_no_duplicates":
            # Step111E：Highlander 條件（10971110 等）：
            # 自己的牌堆中沒有重複的卡片 → 1，否則 0。
            # 以卡名去重（同名不同實體仍算重複）；空牌堆視為無重複。
            _names = [str((c or {}).get("name") or "")
                      for c in self.decks[p]]
            return 1 if len(_names) == len(set(_names)) else 0
        if name == "self_evolved":
            return int(bool(self_follower is not None
                            and getattr(self_follower, "evolved", False)))
        if name == "self_super_evolved":
            return int(bool(self_follower is not None and getattr(
                self_follower, "super_evolved", False)))
        if name == "evolve_unlocked":
            # Step149：進化解禁回合依先後攻不同（先攻T5/後攻
            # T4，Step75 官方規則）；單一 turn 門檻無法表達，
            # 供「已進化解禁的回合」類條件使用。
            # 第一層 Batch A：先攻座位依 first_player 解耦
            # （first_player=0 時與舊版逐字等價）。
            return int(self.turn >= (
                5 if p == (getattr(self, "first_player", 0) or 0)
                else 4))
        if name == "super_evolve_unlocked":
            # Step149：超進化解禁先攻T7/後攻T6（沖田總司
            # 入場曲原以 turn>=6 近似，先攻T6 提早一回合誤觸）。
            return int(self.turn >= (
                7 if p == (getattr(self, "first_player", 0) or 0)
                else 6))
        if name == "my_super_evolved_on_board":
            return sum(1 for f in self.boards[p]
                       if f.hp > 0
                       and getattr(f, "super_evolved", False))
        if name == "hp_missing":
            return max(0, self.max_hp_leader[p] - self.hp[p])
        # --- Step87 metrics ---
        if name == "spellboost_count":
            return self._spellboost_count(card)
        if name == "self_atk":
            if self_follower is not None:
                return int(self_follower.atk)
            return int((card or {}).get("atk", 0) or 0)
        if name == "self_hp":
            if self_follower is not None:
                return int(self_follower.hp)
            return int((card or {}).get("hp", 0) or 0)
        if name == "self_atk_minus_hp":
            # Step157：攻防比較條件（表裏偵探 11024110「攻擊力
            # 小於/大於生命值」）；原以 self_atk<7/>=7 近似，
            # 多次攻防互換後誤判且攻=防時誤觸大於分支。
            # 回傳 atk-hp：<0 攻<防、>0 攻>防、=0 相等皆不觸發。
            if self_follower is not None:
                return int(self_follower.atk) - int(self_follower.hp)
            return (int((card or {}).get("atk", 0) or 0)
                    - int((card or {}).get("hp", 0) or 0))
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
                       if f.hp > 0
                       and getattr(f, "evolved", False))
        if name in ("my_board_cost_ge5_count",
                    "my_board_original_cost_ge5_count"):
            return sum(1 for f in self.boards[p]
                       if f.hp > 0
                       and self._follower_cost(f) >= 5)
        if name == "evidence_acted_this_turn":
            return int(getattr(
                self, "evidence_acted_this_turn", [0, 0])[p])
        if name == "amulet_acted_this_turn":
            return int(getattr(
                self, "amulet_acted_this_turn", [0, 0])[p])
        if name == "last_discarded_count":
            return int(getattr(
                self, "last_discarded_count", [0, 0])[p])
        if name.startswith("hand_top") and name.endswith(
                "_original_cost_diff"):
            # 線JS2b：自己-敵方手牌原始消費（印刷cost，減費另存
            # 不計）由大至小前N合計差；手牌不足N以全部計。
            _n_txt = name[len("hand_top"):-len("_original_cost_diff")]
            if _n_txt.isdigit():
                _n = int(_n_txt)
                def _top(side):
                    return sum(sorted(
                        (int(c.get("cost", 0) or 0)
                         for c in self.hands[side]
                         if isinstance(c, dict)),
                        reverse=True)[:_n])
                return _top(p) - _top(opp)
        if name == "hand_same_cost_max_count":  # 線JQ255/GE255
            _costs = {}
            for c in self.hands[p]:
                if isinstance(c, dict):
                    _k = int(c.get("cost", 0) or 0)
                    _costs[_k] = _costs.get(_k, 0) + 1
            return max(_costs.values(), default=0)
        if name in ("last_drawn_cost", "last_discarded_spell_count",
                    "last_banished_deck_count"):
            return int(getattr(self, name, [0, 0])[p])
        # --- Step99 D1 metrics ---
        if name == "board_count_diff":
            # 10811110：敵方戰場從者數 − 己方戰場從者數；
            # 戰場只含從者（護符另計 amulet_entities），
            # 入場曲發動時出牌者已在場上（官網 Q&A：敵 5、
            # 己 0 時 X=4，即 5−1）。下限夾取 0。
            return max(0, sum(1 for f in self.boards[opp] if f.hp > 0) - sum(1 for f in self.boards[p] if f.hp > 0))
        # 線A27 metrics（compile 條件三輪）
        if name == "opp_super_evolved_state":
            return int(bool(getattr(
                self, "has_super_evolved", [False, False])[opp]))
        if name == "my_super_evolved_state":
            return int(bool(getattr(
                self, "has_super_evolved", [False, False])[p]))
        if name == "opp_super_evolved_on_board":
            return sum(1 for f in self.boards[opp]
                       if f.hp > 0
                       and getattr(f, "super_evolved", False))
        if name == "hand_lead":
            return len(self.hands[p]) - len(self.hands[opp])
        if name == "board_lead":
            # 不夾取（board_count_diff 為敵-己且夾0，無法判己多）
            return (sum(1 for f in self.boards[p] if f.hp > 0)
                    - sum(1 for f in self.boards[opp] if f.hp > 0))
        if name == "opp_hand_spell":
            return sum(1 for c in self.hands[opp]
                       if self._normalized_card_type(c) == "spell")
        if name == "opp_hand_follower":
            return sum(1 for c in self.hands[opp]
                       if self._normalized_card_type(c) == "follower")
        if name == "opp_hand_amulet_count":
            return sum(1 for c in self.hands[opp]
                       if self._normalized_card_type(c) == "amulet")
        if name == "my_other_amulet_count":
            return sum(1 for e in self.amulet_entities[p]
                       if e.get("card") is not card)
        if name == "cur_pp":
            return int(self.cur_pp[p])
        if name == "opp_cur_pp":
            # 線C27：敵方目前PP（原 compile 誤讀自己 cur_pp）
            return int(self.cur_pp[opp])
        if name == "opp_max_pp":
            return int(self.max_pp[opp])
        if name in ("my_ep", "my_sep", "opp_ep", "opp_sep"):
            # 線H25：進化點剩餘 metric（原無，條件永不成立/
            # 未知 metric 抑制）
            _arr = self.ep if name.endswith("_ep") else self.sep
            return int(_arr[p if name.startswith("my_") else opp])
        if name == "opp_evolved_board_count":
            return sum(1 for f in self.boards[opp]
                       if f.hp > 0
                       and getattr(f, "evolved", False))
        if name in ("my_neutral_board_count",
                    "opp_neutral_board_count"):
            _side = p if name.startswith("my_") else opp
            return sum(
                1 for f in self.boards[_side] if f.hp > 0
                and str((f.card_data or {}).get(
                    "class_id", (f.card_data or {}).get(
                        "clan", (f.card_data or {}).get(
                            "class", "")))) == "0")
        if name in ("my_board_slots", "opp_board_slots"):
            # 滿場：從者與護符共用5格（護符實體佔格）
            _side = p if name.startswith("my_") else opp
            return (sum(1 for f in self.boards[_side] if f.hp > 0)
                    + len(self.amulet_entities[_side]))
        if name == "hp_lead":
            # 10851130：己方主戰者生命 − 敵方主戰者生命；
            # 不夾取（threshold 以 ">" 0 判斷領先，平手/落後
            # 皆不發動；落後時為負值）。
            return int(self.hp[p]) - int(self.hp[opp])
        if name == "last_shuffled_count":
            # 10932120：最近一次 shuffle_hand_to_deck 實際
            # 洗回張數（仿 last_discarded_count）。
            return int(getattr(
                self, "last_shuffled_count", [0, 0])[p])
        if name == "used_costs_covered_count":
            # Step99E（10903210）：本局自己已使用的卡片原始
            # 費用中，1～8 已覆蓋的數值個數（0 或 >8 的費用
            # 不計；used_costs 由 step() 出牌路徑記錄）。
            return len({c for c in getattr(
                self, "used_costs", [set(), set()])[p]
                if 1 <= c <= 8})
        if name == "opp_hp_missing":
            return max(0, self.max_hp_leader[opp] - self.hp[opp])
        if name == "combo_plus_one":
            return int(self.combo_count[p]) + 1
        if name == "fused_count":
            return int((card or {}).get("fused_count", 0))
        if name == "my_last_words_board_count":
            # 線H23：授予謝幕曲（granted_branches）亦計入
            # （原只認印刷分支，驅趕死神授予者漏計）
            # 10954110 紋章原文為「を持つカード」（卡片，含護符，
            # 如結晶護符淵底上校），原只計從者，場上僅護符有
            # 謝幕曲時紋章不觸發（Nai 2026-12-18 回放實測）。
            return (sum(1 for f in self.boards[p]
                        if f.hp > 0
                        and self._follower_has_last_words(f))
                    + sum(1 for e in self.amulet_entities[p]
                          if self._card_has_last_words(e.get("card"))))
        if name == "field_other_same_cost_as_context":
            # Step111D／MF255：10503210 大遊戲世界——官方「自分が他の
            # カードをプレイしたとき、場にそれ以外の元のコストXの
            # カードがあるなら」（GameWith／官方 FAQ：僅敵方場上
            # 有同費卡亦觸發，故「場に」含雙邊）。「それ以外」指被打出
            # 的卡以外，執行中卡（大遊戲世界自身 1 費）計入：打出原
            # 1 費卡（即使降費至 0）時倒數 -1（Nai 2026-12-16 截圖
            # 定版）。雙邊戰場計數，僅排除被打出的卡本身。
            ctx = getattr(self, "_ctx_card", None)
            if not ctx:
                return 0
            want = int(ctx.get("cost", 0) or 0)
            n = 0
            for _side in (p, opp):
                n += sum(
                    1 for f in self.boards[_side]
                    if f.hp > 0
                    and self._follower_cost(f) == want
                    and f.card_data is not ctx)
                n += sum(
                    1 for e in self.amulet_entities[_side]
                    if int(e["card"].get("cost", 0) or 0) == want
                    and e["card"] is not ctx)
            return n
        if name == "my_emblem_count":
            return len(getattr(self, "emblems", [[], []])[p])
        if name == "opp_emblem_count":
            # 線C20：敵方紋章數量條件（compile 紋章句式）
            return len(getattr(self, "emblems", [[], []])[opp])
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
                    # Step139：官方「戰場上的卡片」含護符
                    # （證據護符為1費卡，優雅的照護者/探鼠
                    # 條件須計入；舊版只掃從者低估）。
                    return sum(
                        1 for f in self.boards[side]
                        if f.hp > 0
                        and (not exclude_self or f is not self_follower)
                        and self._follower_cost(f) == wanted_cost) + sum(
                        1 for e in self.amulet_entities[side]
                        if (not exclude_self
                            or e.get("card") is not card)
                        and int((e.get("card") or {}).get(
                            "cost", 0) or 0) == wanted_cost)
        for prefix, side in (("my_board_original_cost_ge", p),
                             ("opp_board_original_cost_ge", opp)):
            if name.startswith(prefix) and name.endswith("_count"):
                t = name[len(prefix):-6]
                if t.isdigit():
                    return sum(1 for f in self.boards[side]
                               if f.hp > 0
                               and self._follower_cost(f) >= int(t)) + sum(
                        1 for e in self.amulet_entities[side]
                        if int((e.get("card") or {}).get(
                            "cost", 0) or 0) >= int(t))
        if name.startswith("named_on_board_"):
            # Step111E：指名在場計數（90014320／90023110）。
            # metric 名格式：named_on_board_<卡名>_count；
            # 計己方戰場從者＋己方護符實體中同名者。
            # ConditionType 端以 threshold >= 1 使用。
            _want = name[len("named_on_board_"):-len("_count")]
            _n = sum(1 for f in self.boards[p]
                     if f.hp > 0
                     and str((f.card_data or {}).get("name") or "") == _want)
            _n += sum(1 for e in self.amulet_entities[p]
                      if str((e.get("card") or {}).get("name") or "") == _want)
            return _n
        return 0

    @staticmethod
    def _metric_known(name) -> bool:
        """線F10：_metric 已知量測名登記（未知不臆測）。"""
        if not isinstance(name, str) or not name:
            return False
        if name in _KNOWN_METRICS:
            return True
        for _pre in ("my_other_board_original_cost_",
                     "my_board_original_cost_",
                     "opp_board_original_cost_",
                     "all_other_board_original_cost_",
                     "my_board_original_cost_ge",
                     "opp_board_original_cost_ge"):
            if name.startswith(_pre) and name.endswith("_count") \
                    and name[len(_pre):-6].isdigit():
                return True
        if name.startswith("named_on_board_") \
                and name.endswith("_count"):
            return bool(name[len("named_on_board_"):-6])
        if name.startswith("hand_top") and name.endswith(
                "_original_cost_diff"):
            return name[len("hand_top"):-len(
                "_original_cost_diff")].isdigit()
        return False

    def _condition_met(self, br: dict, p: int, card: dict,
                       self_follower: Follower | None = None,
                       strike_vs_follower: bool | None = None,
                       static_cost: bool = False) -> bool:
        """非消耗型條件檢查（消耗型 earth/necromancy 在
        execute 內處理；此處僅作存在性檢查供費用靜態修正用）。

        strike_vs_follower：本次 strike 攻擊目標是否為從者，
        由 execute_compiled_branches 依 trigger=="strike" 時的
        context_follower/chosen_opp 傳入；非 strike 脈絡為
        None，一律視為不滿足（不臆測發動）。"""
        ctype = br.get("condition_type", "none")
        # 線B34：無條件分支（多數）先回傳，免門檻解析。
        if ctype == "none":
            return True
        # 線F10：門檻安全解析（None/bool/字串不崩潰，
        # 無法解析視為 0；同 _filter_int 慣例）
        _raw_th = br.get("condition_threshold", 0)
        if isinstance(_raw_th, bool) or _raw_th is None:
            thresh = 0
        else:
            try:
                thresh = int(_raw_th)
            except (TypeError, ValueError):
                thresh = 0
        if ctype == "combo":
            # Step220（Nai）：【連擊_N】含本卡，前面先拍
            # N-1 張即可；靜態減費評估時 +1。
            return self.combo_count[p] + (
                1 if static_cost else 0) >= thresh
        if ctype == "overflow":
            return self.max_pp[p] >= max(7, thresh)
        if ctype == "super_evolved_state":
            return bool(self.has_super_evolved[p])
        if ctype == "spellboost":
            return bool(card) and self._spellboost_count(
                card) >= thresh
        if ctype == "earth_rite":
            self._sync_earth_sigils(p)
            return self.earth_sigils[p] >= thresh
        if ctype == "necromancy":
            return self.graveyard[p] >= thresh
        if ctype == "avarice":
            # Step145 貪婪：本回合已抽2張以上
            return getattr(self, "drawn_this_turn", [0, 0])[p] >= max(2, thresh)
        if ctype == "rally_this_turn":
            return getattr(self, "rally_this_turn", [0, 0])[p] >= max(1, thresh)
        if ctype in ("evidence", "rally", "fusion"):
            # Step136：證據=場上證據護符攜帶數（_metric 同步
            # 實體；證據_N 為門檻檢查，消耗由 gain_evidence
            # 負值動作表達）；連携/融合為累計計數。
            return self._metric(ctype + "_count", p, card) >= thresh
        if ctype == "enhance":
            # 爆能強化：以打出前剩餘 PP 與爆能值比較（費用
            # 修正不平移門檻）。fanfare 執行時基礎費已扣，
            # 打出前 PP = 現 PP + 已付有效費用。
            if static_cost:
                return self.cur_pp[p] >= thresh
            return bool(card) and self.cur_pp[p] + \
                self._effective_cost(card) >= thresh
        if ctype == "enhance_below":
            # 線F254：爆能「改為」型互斥基礎段——未付到
            # threshold 段才發動，爆能段寫全量單段結算
            # （取代基礎+delta 分段：屏障只擋一段、傷害
            # 上限以全量判定、致死後不續打新進場者）。
            # 已鎖定段數（_enhance_tier）優先；無鎖定時以
            # 打出前 PP 估計（同 enhance 的反面）。
            tier = (card or {}).get("_enhance_tier")
            if tier is not None:
                return int(tier or 0) < thresh
            if static_cost:
                return self.cur_pp[p] < thresh
            return bool(card) and self.cur_pp[p] + \
                self._effective_cost(card) < thresh
        if ctype == "faith":
            return getattr(self, "faith_count", [0, 0])[p] >= thresh
        if ctype == "skybound":
            if not card:
                return False
            _cnt = self._metric("skybound_count", p, card)
            # Step217（Nai）：解放奧義只觸發解放，不與
            # 奧義同發——同卡有更高門檻分支且已達時，
            # 低門檻段不發。
            def _safe_th(b):
                try: return int(b.get("condition_threshold") or 0)
                except (TypeError, ValueError): return 0
            _higher = [_safe_th(b)
                       for b in ((card or {}).get("effects_v2") or {})
                       .get("branches", [])
                       if b.get("condition_type") == "skybound"
                       and _safe_th(b) > thresh]
            if _higher and _cnt >= min(_higher):
                return False
            return _cnt >= thresh
        if ctype == "strike_vs_follower":
            # Step99 D1（10704110）：攻擊時目標為從者才發動；
            # 對主戰者攻擊（strike 時 context_follower 為
            # None、chosen_opp 為 -1）不發動。非 strike 脈絡
            # 傳入 None，視為不滿足。
            return bool(strike_vs_follower)
        if ctype == "strike_vs_leader":
            # 線A36：攻擊主戰者才發動；非 strike 脈絡 None
            # 視為不滿足（同 strike_vs_follower）
            return strike_vs_follower is False
        if ctype == "target_is_my_amulet":
            # Step99A：本 trigger 內先前破壞動作指定的目標
            # 是否為自己的護符卡（10663210 入場曲回復 PP、
            # 10664110 超進化時全敵 3 傷、90064320 打臉 2 的
            # 獎勵分支）。旗標由 _destroy_amulet_entity 經
            # destroy_follower 破壞自己護符實體時設 True、
            # 破壞從者時設 False（destroy_amulet 動作破壞自己
            # 護符時亦設 True）；execute_compiled_branches 入口
            # 清零；threshold 無意義（慣例填 1）。
            # Step102A：護符可經合併實體索引被指定（出牌
            # t=2..6/8..12；超進化等無目標槽位的觸發以啟發式
            # 決定），故本條件現可成立；破壞分支須排在獎勵
            # 分支之前，否則讀到舊值。
            return bool(getattr(
                self, "_last_target_is_my_amulet",
                [False, False])[p])
        if ctype == "used_costs_cover_1_to_8":
            # Step99E（10903210）：本局自己已使用的卡片原始
            # 消費包含 1～8 的全部數值。used_costs 由 step()
            # 出牌路徑記錄（印刷費用；融合素材/召喚複本不計，
            # 非出牌）；threshold 無意義，慣例填 1。
            used = getattr(self, "used_costs", [set(), set()])[p]
            return all(c in used for c in range(1, 9))
        if ctype == "threshold":
            _metric_name = br.get("condition_metric", "")
            op = br.get("condition_op", ">=")
            # 線F10：未知 metric/op 不臆測發動（原未知
            # metric 回 0，<=0/==0 誤發；未知 op 退回
            # >= 誤發；同未知 condition_type 原則）
            if op not in (">=", "<=", ">", "<", "==", "in") \
                    or not self._metric_known(_metric_name):
                return False
            val = self._metric(
                _metric_name, p, card,
                self_follower=self_follower,
                condition_name=br.get("condition_card_name", ""))
            if static_cost and _metric_name in (
                    "combo_count", "combo_plus_one"):
                # 線H14：threshold 型連擊同【連擊_N】含本卡
                # （煙管的罪人 combo_count<3/>=3 互斥分支）；
                # 出牌前推導指定/靜態減費須與 fanfare 執行
                # 時（combo 已 +1）一致，否則第 N 張誤判。
                val += 1
            # 線B34：原 dict 字面量五種比較全算；改依 op 單算。
            if op == "in":  # 線JQ255/GX255 費用集合
                return val in [int(v) for v in
                               (br.get("condition_values") or [])
                               if isinstance(v, int)
                               and not isinstance(v, bool)]
            if op == ">=":
                return val >= thresh
            if op == "<=":
                return val <= thresh
            if op == ">":
                return val > thresh
            if op == "<":
                return val < thresh
            return val == thresh
        # Step23: 未知條件不臆測發動（原回 True 系統性高估）
        return False

    def _cost_static_actions(self, card: dict) -> list:
        # 線B34：快取鍵改 branches list 本身。clone 的卡 dict
        # 是複本（id(card) 每 clone 必 miss），但 branches 定義
        # 唯讀共享（見 clone），以 id(branches) 為鍵可跨 clone
        # 命中；保存參照防 id 重用。結果只取決於 branches。
        branches = (card.get("effects_v2") or {}).get(
            "branches") or []
        if not branches:
            return []
        hit = _COST_STATIC_CACHE.get(id(branches))
        if hit is not None and hit[0] is branches:
            return hit[1]
        # Step74：靜態減費只認 fanfare（手牌常駐）分支；
        # last_words 等觸發內的 cost_reduce_self 不得在
        # 手牌階段就生效。choose 群組只取第一選項避免疊加。
        result = []
        _seen_choose = set()
        for br in branches:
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
        _COST_STATIC_CACHE[id(branches)] = (branches, result)
        return result

    def _resolve_act_value(self, act, p, card=None,
                           self_follower=None) -> int:
        """線BT255：value_source 執行值，含 floor 除法。

        執行值 = base_value + floor(計數/value_divisor)*(value or 1)；
        無 value_divisor（舊資料）除數 1，行為不變。負計數以
        Python // 真 floor（-3//2=-2）不截斷向零。"""
        val = int(act.get("value", 0) or 0)
        if not act.get("value_source"):
            return val
        _div = int(act.get("value_divisor", 1) or 1)
        if _div <= 0:
            _div = 1
        return int(act.get("base_value", 0) or 0) + \
            (self._metric(act["value_source"], p, card,
                          self_follower=self_follower)
             // _div) * (val or 1)

    def _effective_cost(self, card: dict) -> int:
        """費用：魔力增幅/手牌減費/靜態減費（Step22）。

        靜態條件以 active 玩家狀態評估（mask/encode 只查 active
        手牌）；舊卡無新欄位時與 Step21 完全相同。
        """
        # 線G12：費用/減費欄位 None/非數值（感知/token
        # 缺費）不崩潰，視為 0（_cost_int）。
        cost = _cost_int(card.get("cost", 0))
        if card.get("_eff_cost_guard"):
            return max(0, cost - _cost_int(
                card.get("cost_reduction", 0)))
        # 線B34：無靜態費用動作（多數卡）直接計價，不設
        # guard 旗標、不進 inner；公式與 inner 靜態空清單
        # 路徑逐字等價（set_cost 先行、再扣三軌減費；
        # spellboost_count 本就不自動減費）。
        if not self._cost_static_actions(card):
            if "_set_cost_temp" in card:
                cost = _cost_int(card.get("_set_cost_temp", cost))
            elif "_set_cost" in card:
                cost = _cost_int(card.get("_set_cost", cost))
            cost -= (_cost_int(card.get("cost_reduction", 0))
                     + _cost_int(card.get(
                         "cost_reduction_temp", 0))
                     + _cost_int(card.get(
                         "cost_reduction_opp_temp", 0)))
            return max(0, cost)
        card["_eff_cost_guard"] = True
        try:
            return self._effective_cost_inner(card, cost)
        finally:
            card.pop("_eff_cost_guard", None)

    def _effective_cost_inner(self, card: dict, cost: int) -> int:
        # 順序語意不變：set_cost 先行、再增幅/減費、最後靜態減費。
        static = self._cost_static_actions(card)
        reduction = _cost_int(card.get("cost_reduction", 0))
        # Step25B 本回合減費（cost_reduction_temp，回合結束到期還原；
        # next_turn 減費在持有者回合開始轉入 temp，見 step 158）。
        reduction += _cost_int(card.get("cost_reduction_temp", 0))
        # Step99C：到敵方回合結束為止的費用修正
        # （cost_reduction_opp_temp，持有者回合結束到期）
        reduction += _cost_int(card.get("cost_reduction_opp_temp", 0))
        if "_set_cost_temp" in card:
            cost = _cost_int(card.get("_set_cost_temp", cost))
        elif "_set_cost" in card:
            cost = _cost_int(card.get("_set_cost", cost))
        elif not static and not reduction:
            return max(0, cost)
        # 線BL255：靜態自身費用-X 隨計數即時重算——
        # value_source 原被靜態路徑忽略，只扣倍率 value
        # （場上 3 從者仍只 -1）；每次 _effective_cost
        # 以當下計數解析 base+metric*value，計數增減
        # 立即反映、不累積。未知來源不臆測（回 None 跳過）。
        def _static_val(act):
            src = act.get("value_source") or ""
            if not src:
                return int(act.get("value", 0) or 0)
            if not self._metric_known(src):
                return None
            # 線BT255：含 value_divisor floor 除法
            return self._resolve_act_value(
                act, self.active, card)
        # Step23: set_cost 先行，再扣增幅/減費（原覆寫使減費失效）
        for br, act in static:
            if act["action_type"] == "set_cost_self" and \
                    self._condition_met(br, self.active, card, static_cost=True):
                _v = _static_val(act)
                if _v is not None:
                    cost = _v
        # 魔力增幅不自動減費：門檻/X 累積型無減費卡文；
        # 「增幅時消費-1」由 hand_spellboost 的
        # cost_reduce_self 累積 cost_reduction 表達。
        cost -= reduction
        for br, act in static:
            if act["action_type"] != "set_cost_self" and \
                    self._condition_met(br, self.active, card, static_cost=True):
                _v = _static_val(act)
                if _v is not None:
                    cost -= _v
        return max(0, cost)

    def _has_spellboost_mechanic(self, card: dict) -> bool:
        # 線B34：同 _cost_static_actions，快取鍵改 branches。
        branches = (card.get("effects_v2") or {}).get(
            "branches") or []
        if not branches:
            return False
        hit = _SPELLBOOST_MECHANIC_CACHE.get(id(branches))
        if hit is not None and hit[0] is branches:
            return hit[1]
        # 線AP254：X 成長型（暴風噴射：base_value +
        # value_source=spellboost_count）無門檻條件、無
        # hand_spellboost 觸發，原判定無增幅機制而永不
        # 累積計數，X 恆為基礎值。讀計數的動作同屬
        # 【魔力增幅】機制，須累積。
        result = any(
            br.get("condition_type") == "spellboost"
            or any(a.get("value_source") == "spellboost_count"
                   or a.get("secondary_source")
                   == "spellboost_count"
                   for a in br.get("actions") or [])
            for br in branches)
        if len(_SPELLBOOST_MECHANIC_CACHE) >= 8192:
            _SPELLBOOST_MECHANIC_CACHE.clear()
        _SPELLBOOST_MECHANIC_CACHE[id(branches)] = (
            branches, result)
        return result

    @staticmethod
    def _cost_filter_ok(act: dict, cost: int) -> bool:
        """filter_cost（等於）/min/max 費用過濾（Step26B）。

        三欄位皆 -1/缺欄位 = 不過濾（舊資料行為不變）；多欄位
        同時存在時全部須滿足（如檢索費用範圍 min+max）。
        cost 為印刷費用，不含手牌減費/增幅修正。
        """
        exact = _filter_int(act.get("filter_cost"))
        if exact >= 0 and cost != exact:
            return False
        lo = _filter_int(act.get("filter_cost_min"))
        hi = _filter_int(act.get("filter_cost_max"))
        if lo >= 0 and hi >= 0 and lo > hi:
            lo, hi = hi, lo  # Step28A：反序範圍正規化，不全擋
        if lo >= 0 and cost < lo:
            return False
        if hi >= 0 and cost > hi:
            return False
        return True

    # 線B34：實作移至模組層 _filter_int（熱路徑免屬性查找）；
    # 類別別名保留既有呼叫端（None/字串/bool 視為不過濾 -1）。
    _filter_int = staticmethod(_filter_int)

    def _transformed_play_cost(self, card: dict, p: int) -> int | None:
        """Step111D：出牌時變身預判費用（90073110 破滅α→Ω）。

        若打出此卡必定觸發 hand_fusion 變身（融合種類數達門檻），回傳
        變身後形態的印刷費用（Ω 為 10）；否則回傳 None（照原費用）。
        預判邏輯與 step() 自動融合一致：已登記種類＋手牌現有可融種類
        （具名清單每種至多 1 張）；無具名清單者不預判（其他融合卡的
        變身費用與原費相同或無變身，不影響計價）。
        官方：融合在手牌中進行、變身後以 Ω（10 費）打出；sim 出牌時
        才自動融合，故須在 mask 與扣費時預判變身後費用，否則少扣 5 費。
        殘留近似：融合為自選手牌動作，實戰可選擇不融合以 α 5 費打出；
        sim 自動融合無此選項，預判計價下 5～9 PP 且素材齊全時 α 不可
        打出（見 REPORT_D.md #4）。
        """
        v2 = card.get("effects_v2") or {}
        if not v2.get("fusion_target"):
            return None
        names = v2.get("fusion_target_names") or []
        if isinstance(names, str):
            names = [names]
        if not names:
            return None
        # 融合自選後變身已在手牌發生；預判只看已融種類，
        # 不再假設打出時自動融合手牌素材。
        kinds = set(card.get("fused_kinds") or [])
        for br in v2.get("branches", []):
            if br.get("trigger") != "hand_fusion":
                continue
            if br.get("condition_type") != "threshold" \
                    or br.get("condition_metric") \
                    != "self_fusion_kind_count":
                continue
            _thr = int(br.get("condition_threshold", 0) or 0)
            _op = br.get("condition_op", ">=")
            _hit = {">=": len(kinds) >= _thr,
                    "==": len(kinds) == _thr,
                    ">": len(kinds) > _thr,
                    "<=": len(kinds) <= _thr,
                    "<": len(kinds) < _thr}.get(_op, len(kinds) >= _thr)
            if not _hit:
                continue
            for act in br.get("actions", []):
                if act.get("action_type") != "transform_self_in_hand":
                    continue
                tpl = self._token_template(
                    act, int(act.get("value", 0) or 0),
                    act.get("keyword", ""), "變身衍生物")
                if tpl.get("cost") is not None:
                    return int(tpl["cost"])
                return int(act.get("value", 0) or 0)
        return None

    def _alt_form(self, card: dict, p: int, preview=None):
        """線JW255：PP 不足本體、足替代費用時回替代形態
        (alt_cost, kind, countdown, branches)，否則 None。
        線LS255：preview 為呼叫端已算的 _play_cost_preview
        結果時免重算（mask 逐手牌原算兩次）。"""
        spec = ALT_FORMS.get(_card_source_id(card))
        if spec is None:
            return None
        if preview is None:
            preview = self._play_cost_preview(card, p)
        if self.cur_pp[p] >= preview:
            return None
        if self.cur_pp[p] < spec[0]:
            return None
        return spec

    def _play_cost_preview(self, card: dict, p: int) -> int:
        """線AC254：打出總付預覽（mask 合法性與 step 扣費共用）。

        爆能費用取代原費用（shadowverse.gg Glossary：Enhance
        cost replaces normal cost；官方 PP 上限10見
        shadowverse-wb.com battle 說明）：費用增減不平移
        爆能總付。舊版 mask 以有效費用擋牌、step 先扣有效
        費用再於 fanfare 退差額——增費使有效費用高於爆能
        值時，PP 足付爆能值卻打不出，且結算中途 cur_pp
        可為負。現預覽即總付：有可付爆能段取最高段值，
        否則有效費用（變身預判優先，行為不變）。
        """
        transformed = self._transformed_play_cost(card, p)
        if transformed is not None:
            return transformed
        branches = (card.get("effects_v2") or {}).get(
            "branches") or []
        _hit = _ENHANCE_TIERS_CACHE.get(id(branches)) \
            if branches else None
        if _hit is not None and _hit[0] is branches:
            _all_tiers = _hit[1]
        else:
            _all_tiers = tuple(
                int(b.get("condition_threshold", 0) or 0)
                for b in branches
                if b.get("trigger") == "fanfare"
                and b.get("condition_type") == "enhance")
            if branches:
                if len(_ENHANCE_TIERS_CACHE) >= 8192:
                    _ENHANCE_TIERS_CACHE.clear()
                _ENHANCE_TIERS_CACHE[id(branches)] = (
                    branches, _all_tiers)
        tiers = [t for t in _all_tiers if t <= self.cur_pp[p]]
        if tiers:
            return max(tiers)
        return self._effective_cost(card)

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
        # 線B34：原 any(genexpr) 每 act 建產生器並逐鍵屬性查找；
        # 改直接欄位檢查，判定集合與短路結果不變。
        get = act.get
        return (_filter_int(get("filter_cost")) >= 0
                or _filter_int(get("filter_cost_min")) >= 0
                or _filter_int(get("filter_cost_max")) >= 0
                or _filter_int(get("filter_atk_min")) >= 0
                or _filter_int(get("filter_atk_max")) >= 0
                or _filter_int(get("filter_hp_min")) >= 0
                or _filter_int(get("filter_hp_max")) >= 0
                or _filter_int(get("filter_class_id")) >= 0
                or _filter_int(get("filter_evolved")) >= 0
                or bool(get("filter_name") or get("filter_trait")
                        or get("filter_keyword")
                        or get("filter_other")))

    @staticmethod
    def _stat_filter_ok(act: dict, follower) -> bool:
        """Step70 攻擊力/生命值過濾（當前值）。"""
        for key, val, is_min in (
                ("filter_atk_min", follower.atk, True),
                ("filter_atk_max", follower.atk, False),
                ("filter_hp_min", follower.hp, True),
                ("filter_hp_max", follower.hp, False)):
            bound = _filter_int(act.get(key))
            if bound >= 0 and (val < bound if is_min else val > bound):
                return False
        return True

    @staticmethod
    def _class_filter_ok(act: dict, follower) -> bool:
        """Step72B 職業過濾（mask 與 resolve 共用判定）。"""
        want = _filter_int(act.get("filter_class_id"))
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
        # Step99A：式神 tribes=13（official_cht：90031130/
        # 90031140/90034110/90034120 皆 tribes [13]，名稱亦皆
        # 含「式神」，_trait_ok 名稱比對本已命中；補 tribe
        # 映射使名稱不含式神的 tribe 13 卡亦能判定）。
        "式神": {13},
        # 線BS255：官方 CardList API 實測（2026-12-15）補新特徵
        # 編號。獵境者（アサイラント/Encroacher，第6彈天啟盟約，
        # 官方 cht 卡包頁稱「獵境者」）：10614120 古老天槍‧
        # 賽瑟妮特、90014330 天槍的深淵、10624120 古老天劍‧
        # 伊朵梅塔皆 tribes [19]；卡名不含「獵境」，原名稱子字串
        # 判定漏判（暗黑次元 10603210「非獵境者」會誤傷）。
        "獵境者": {19}, "アサイラント": {19},
        "Encroacher": {19}, "Assailant": {19},
        # 雷維翁（レヴィオン/Levin）：10124110 雷維翁迅雷‧
        # 阿爾貝爾、10123110 雷維翁戰斧‧傑諾 tribes [4]。
        "雷維翁": {4}, "レヴィオン": {4}, "Levin": {4},
        # Luminous（ルミナス）：10122110/10122130/10121130/
        # 10122120 光輝騎士系 tribes [3]；cht 特徵標籤未查證，
        # 不臆測中文名，僅登英/日名。
        "ルミナス": {3}, "Luminous": {3},
        # [1]/[7]/[9]/[10]/[16] 於官方 API 全量掃描未見卡片。
        # 線CB255：tribes=20 為 Anathema（アナテマ）。證據鏈：
        # BS255 官方 CardList API 實測第7彈法術 10711310/
        # 10712310 縮小憂慮/10713310 擴大惡意皆 tribes [20]；
        # Shadowverse Wiki Anathema 特徵清單含此三張
        # （Cognitive Shift/Minimized Anxiety/Magnified
        # Malice，https://shadowverse.fandom.com/wiki/Anathema）。
        # cht 卡名將アナテマ一致譯為「弒滅者」（控質/統音/
        # 萬食/焦灰/死境/裁神/虛刻的弒滅者，official_cht
        # 名稱見 effect_overrides.json），故 cht 標籤登錄
        # 弒滅者；法術名不含弒滅者，須靠 tribe 判定。
        # Luminous（tribes=3，BS255 已登英/日名）cht 標籤
        # 查無原文，未臆測登錄光輝/聖騎士等候選。
        "弒滅者": {20}, "アナテマ": {20}, "Anathema": {20},
        # CI255：Luminous（tribes=3）cht 特徵標籤查證為
        # 「魯米那斯」——官方 CardList API 帶 Lang: cht
        # header 實測 2026-12-15，tribe_names {"3":
        # "魯米那斯"}，且 10122110 統率的魯米那斯騎士/
        # 10122130 勇猛的魯米那斯槍士/10121130 救援的
        # 魯米那斯治療師‧琍菈菈/10122120 卓越的魯米那斯
        # 法師皆 tribes [3]（同回應其餘 tribe_names 與
        # 本表既有登錄逐一吻合）。非臆測候選「光輝/
        # 聖騎士/盧米納斯」；英/日名 Luminous/ルミナス
        # 由 BS255 登錄，本線只補 cht 避免重複鍵。
        "魯米那斯": {3},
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
        # 線CP255：骷髏士兵（90051110）官方 tribes 僅 [6]
        # 死者，名稱含「士兵」子字串不得誤判士兵特徵；
        # tribes 明示含 2 時仍以 tribes 判定（下方）。
        if trait == "士兵" and name == "骷髏士兵":
            return 2 in set(card.get("tribes") or [])
        # 線BH255：tribes 有資料（含明示空列，如妖精/蝙蝠
        # 無特徵）時以 tribes 為準，不再名稱子字串誤判
        # （骷髏士兵是死者[6]非士兵[2]、妖精無妖精[5]
        # 特徵、新綠的妖精才有）；無 tribes 欄位舊資料
        # 才維持名稱比對墊底。
        if trait in cls._TRAIT_TRIBES and "tribes" in card:
            _tr = card.get("tribes") or []
            # [0] 為卡池無特徵佔位、舊 fixture 亦然，視為
            # 未知走名稱墊底；明示 []（妖精/蝙蝠）才權威。
            if _tr != [0]:
                if trait in _tr:  # 字串特徵名舊資料
                    return True
                return bool(set(_tr)
                            & cls._TRAIT_TRIBES[trait])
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
    def _fusion_material_ok(cls, target, target_names, cand) -> bool:
        """Step102B：融合素材判定（fusion_target 精確化）。

        target_names（具名清單，如 90073110 破滅α 的
        ["破滅的創造物β", "破滅的創造物γ"]）優先：精確卡名
        相符才可當素材。舊制只憑 _trait_ok 子字串比對，會把
        α 自身（名含「破滅的創造物」）誤判為素材；官方只允許
        β 或 γ，精確匹配修掉此誤判。
        無 target_names 時維持舊制：「卡片」不限、「護符卡」
        為護符/證據、「特徵‧類型」複合對象、其餘走 _trait_ok
        （特徵/部族/職業，如 90072110 進攻的創造物的「創造物」）。
        """
        cand = cand or {}
        names = [str(n) for n in (target_names or [])]
        if names:
            return str(cand.get("name") or "") in names
        if target == "卡片":
            return True
        if target == "護符卡":
            return cls._normalized_card_type(cand) == "amulet" \
                or cls._trait_ok(cand, "證據")
        parts = target.split("‧")
        type_map = {"護符卡": "amulet", "從者卡": "follower",
                    "法術卡": "spell", "卡片": None}
        if len(parts) == 2 and parts[1] in type_map \
                and (type_map[parts[1]] is None
                     or cls._normalized_card_type(cand)
                     == type_map[parts[1]]) \
                and cls._trait_ok(cand, parts[0]):
            return True
        return cls._trait_ok(cand, target)

    @classmethod
    def _card_filter_ok(cls, act, card) -> bool:
        """Step87 手牌/牌堆卡 filter（名稱/特徵/類型/費用/職業/融合）。"""
        card = card or {}
        if act.get("filter_type") and cls._normalized_card_type(
                card) != cls._normalized_card_type(
                {"type": act["filter_type"]}):
            # 證據護符等 type 可能為 amulet；filter amulet 亦接受證據特徵
            if not (act["filter_type"] == "amulet"
                    and cls._trait_ok(card, "證據")):
                return False
        # 線A35：倒數護符 filter 原正規化成 amulet 任意護符皆可。
        if act.get("filter_type") == "countdown_amulet":
            _raw = card.get("type")
            if not (_raw == 3 or str(_raw).strip().lower() in (
                    "countdown_amulet", "倒數護符")
                    or cls._card_countdown(card) is not None):
                return False
        if act.get("filter_name") and act["filter_name"] not in str(
                card.get("name") or ""):
            return False
        if act.get("filter_trait") and not cls._trait_ok(
                card, act["filter_trait"]):
            return False
        # Step148：filter_keyword（擁有【必殺】等）此前只在
        # 場上目標過濾檢查，手牌/牌堆卡 filter 忽略，tutor
        # 會檢索到無該關鍵字的卡。只認本體常駐關鍵字
        # （card.keywords + effects_v2.keywords，與 Follower
        # 初始化一致）；進化專屬 evo_keywords 不計——牌堆中
        # 的卡尚未進化。last_words 沿用謝幕曲分支判定。
        fk = act.get("filter_keyword")
        if fk:
            if fk == "last_words":
                if not cls._card_has_last_words(card):
                    return False
            elif fk == "act":
                # 線A35：具有【策動】檢索比照謝幕曲分支判定。
                if not any(br.get("trigger") == "act" for br in
                           ((card.get("effects_v2") or {})
                            .get("branches", []))):
                    return False
            else:
                kws = list(card.get("keywords") or [])
                kws += list((card.get("effects_v2") or {}).get(
                    "keywords") or [])
                if fk not in kws and not card.get(fk):
                    return False
        if not cls._cost_filter_ok(
                act, int(card.get("cost", 0) or 0)):
            return False
        # 線A29：攻防過濾原只在場上目標檢查，檢索
        # filter_atk_*/filter_hp_* 被忽略誤取任意身材。
        for _key, _val, _is_min in (
                ("filter_atk_min", card.get("atk"), True),
                ("filter_atk_max", card.get("atk"), False),
                ("filter_hp_min", card.get("hp"), True),
                ("filter_hp_max", card.get("hp"), False)):
            _bound = cls._filter_int(act.get(_key))
            if _bound < 0:
                continue
            try:
                _have = int(_val or 0)
            except (TypeError, ValueError):
                return False
            if (_is_min and _have < _bound) or \
                    (not _is_min and _have > _bound):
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

    # --- Step99A 已破壞池 helpers ---
    @staticmethod
    def _card_has_last_words(card) -> bool:
        """卡片 effects_v2 是否含謝幕曲分支（10663210/
        10664110 的 filter_last_words 過濾；與 _resolve_targets
        內 filter_keyword=last_words 同一判定）。"""
        return any(br.get("trigger") == "last_words"
                   for br in ((card or {}).get("effects_v2")
                              or {}).get("branches", []))

    @classmethod
    def _follower_has_last_words(cls, f) -> bool:
        """線H23：場上從者是否擁有謝幕曲——印刷分支或授予
        分支（grant_last_words）皆算；沉默者能力失去不算
        （與 my_last_words_board_count 原沉默排除一致）。"""
        if f is None or getattr(f, "silenced", False):
            return False
        # 線H31：被移除謝幕曲（remove_keyword last_words）
        # 者印刷/授予分支皆不算，filter/metric 同步排除
        if "last_words" in (getattr(f, "lost_keywords", [])
                            or []):
            return False
        if cls._card_has_last_words(getattr(f, "card_data", None)):
            return True
        return any(br.get("trigger") == "last_words"
                   for br in (getattr(f, "granted_branches", [])
                              or []))

    @staticmethod
    def _restore_alt_form(card):
        """線LK255B：結晶/激奏替代形態離場還原原卡身分。

        替代形態只存在於戰場/結算中；回手、進已破壞池、
        墓地身分、複製入手時須還原原從者卡（類型/印刷
        費用/身材/原 effects_v2），否則回手後仍是 1 費
        倒數護符可無限重打、已破壞池召喚/複製亦洩漏
        護符形態（實測）。原身分由打出時 _alt_orig_* 暫存；
        舊狀態無暫存者以 original_cost + ALT_FORMS 謝幕
        召喚身材還原（激奏無身材資訊維持 0，effects 交
        _restore_printed_identity 的覆寫還原）。就地改
        傳入的複本並回傳；非替代形態原樣回傳。"""
        if not isinstance(card, dict) or not card.get("alt_form"):
            return card
        card["type"] = card.pop("_alt_orig_type", None) or "follower"
        _cost = card.pop("_alt_orig_cost", None)
        if _cost is None:
            _cost = card.get("original_cost")
        if _cost is not None:
            card["cost"] = _cost
        _atk = card.pop("_alt_orig_atk", None)
        _hp = card.pop("_alt_orig_hp", None)
        if _atk is None or _hp is None:
            _spec = ALT_FORMS.get(_card_source_id(card))
            if _spec:
                for _br in _spec[3]:
                    for _a in _br.get("actions", []):
                        if _a.get("action_type") == \
                                "summon_follower":
                            _atk = _a.get("value", _atk)
                            _hp = _a.get("hp_value", _hp)
        if _atk is not None:
            card["atk"] = _atk
        if _hp is not None:
            card["hp"] = _hp
        _fx = card.pop("_alt_orig_effects_v2", None)
        if _fx is not None:
            card["effects_v2"] = _fx
        card.pop("alt_form", None)
        card.pop("original_cost", None)
        card.pop("countdown", None)
        return card

    def _note_destroyed_card(self, side, card):
        """Step167：登記「已被破壞的卡片」（從者/護符）。

        只由真破壞漏斗呼叫（戰鬥/效果破壞清理、
        護符破壞/倒數歸零）；捨棄、融合素材、燒牌、已使用
        法術、放逐、消失、回手皆不登記。存複本並清費用
        修正，原始消費以 card.cost 為準。
        """
        if not card:
            return
        self._ensure_state()
        # Step175：入池即標記「入過場」（Nai 指正亡者召還
        # 招出者須入過場、不能僅僅是爆牌）。本函式只由真
        # 破壞漏斗呼叫，被破壞者必曾在戰場上（召喚
        # 後破壞）；燒牌/捨棄/融合/放逐/回手不經此處。
        _entry = self._restore_alt_form(
            self._reset_cost_mods(dict(card)))
        # Step212D：已破壞身分是原卡，非場上狀態——進化/
        # 超進化/沉默旗標不入池，召還複本不繼承
        for _k in ("evolved", "super_evolved", "silenced"):
            _entry.pop(_k, None)
        _entry["_entered_field"] = True
        self.destroyed_cards[side].append(_entry)

    def _graveyard_pool(self, act, p) -> list:
        """Step99A/167：自己已破壞池中符合 act 過濾的卡清單。

        池為 destroyed_cards（真破壞的從者+護符）；舊版誤用
        graveyard_cards 墓地身分，捨棄/融合/燒牌/已使用法術
        皆可被 copy/summon_from_destroyed 參照，與卡文
        「已被破壞」不符（Step136 亡者召還已先修從者池，
        本池補齊護符與複製/召喚路徑）。
        _card_filter_ok（類型/名稱/特徵/費用/職業/融合）+
        filter_last_words（有謝幕曲者）。回傳原 dict 參照
        （呼叫端複製後使用，不可原地修改）；破壞池為空回 []。
        """
        self._ensure_state()
        # Step175：只參照入過場後被破壞者（_entered_field
        # 標記）；無標記者（狀態匯入/舊紀錄混入的墓地身分）
        # 不具資格，避免僅爆牌/捨棄者被複製或召喚。
        pool = [c for c in self.destroyed_cards[p]
                if c.get("_entered_field")
                and self._card_filter_ok(act, c)]
        if act.get("filter_last_words"):
            pool = [c for c in pool
                    if self._card_has_last_words(c)]
        return pool

    @staticmethod
    def _restore_printed_identity(entry):
        """線KT255：已破壞身分還原印刷效果/關鍵字。

        謝幕曲召喚體（幽冥中尉/天陽使徒/庫倫特司/腐臭殭屍）
        失去謝幕曲是該實例的場上狀態；其 card_data 分支已被
        剝除，死亡入已破壞池後亡者召還拉回仍無謝幕曲
        （Nai 回放 62 步幽冥中尉 1/1 戰鬥死亡未召喚）。
        區域變更後能力還原印刷版：以覆寫本體 effects/keywords
        覆蓋剝除殘留；手牌增益身材以 _buff_base 還原。
        無覆寫者（token/變身）維持原樣，不臆測。"""
        if not isinstance(entry, dict):
            return entry
        SVHeadlessEnv._restore_alt_form(entry)
        _base = entry.get("_buff_base") or entry.get(
            "_deck_buff_base")
        if isinstance(_base, dict):
            if _base.get("atk") is not None:
                entry["atk"] = _base["atk"]
            if _base.get("hp") is not None:
                entry["hp"] = _base["hp"]
        entry.pop("_buff_base", None)
        entry.pop("_deck_buff_base", None)
        _name = entry.get("name")
        _ov = find_override_by_name(_name) if _name else None
        if _ov:
            _ids = {str(x) for x in _ov.get("card_ids") or []}
            _cid = str(entry.get("card_id")
                       or entry.get("id") or "")
            if not _ids or not _cid or _cid in _ids \
                    or _cid in ("token", "generated"):
                _fx = apply_override({}, _ov)
                entry["effects_v2"] = _fx
                entry["keywords"] = list(
                    _fx.get("keywords") or [])
                entry.pop("alt_form", None)
        return entry

    def _summon_graveyard_copy(self, chosen, p) -> bool:
        """Step99A：將已破壞池卡片的複本召喚到 p 的戰場。

        從者 → Follower（召喚不觸發入場曲，但觸發進場類能力，
        與 summon_from_deck/reanimate 同例；登記 _last_summoned）；
        護符 → amulet_entities 實體（倒數取 _card_countdown，
        含謝幕曲，之後被破壞時正常觸發；有 act 分支者入
        pending_act；土之印只計 earth_sigils 不佔格）。
        滿場回 False；成功回 True。複本為 dict 複本，不動墓地真卡。
        """
        self._ensure_state()
        tpl = self._restore_printed_identity(
            self._reset_cost_mods(dict(chosen)))
        tpl.pop("_entered_field", None)  # Step175 複本重新進場
        for _k in ("evolved", "super_evolved", "silenced"):
            tpl.pop(_k, None)  # Step212D 複本原卡身分
        if self._normalized_card_type(tpl) == "amulet":
            v2 = tpl.get("effects_v2") or {}
            # Step136：經 _enter_amulet_entity 登記，證據
            # 護符複本進場同樣合併消失舊證據護符。
            if self._enter_amulet_entity(
                    p, tpl,
                    countdown=self._card_countdown(tpl)) is None:
                self._note_overflow_vanish(
                    p, tpl.get("name"), "已破壞池召喚護符")
                return False
            if any(br.get("trigger") == "act"
                   for br in v2.get("branches", [])):
                self.pending_act[p].append(tpl)
            return True
        if self._board_full(p):
            self._note_overflow_vanish(
                p, tpl.get("name"), "已破壞池召喚")
            return False
        new_f = Follower(tpl, summon_sick=True)
        self.boards[p].append(new_f)
        # Step99A：累加（非覆寫）本分支剛召喚者，供
        # just_summoned 目標取全部；呼叫端（summon_from_
        # destroyed）在動作開始前先清空。
        self._last_summoned = list(
            getattr(self, "_last_summoned", [])) + [new_f]
        self._record_follower_entered(
            p, new_f, via="已破壞池召喚")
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
        want = _FANFARE_TARGET_WANT.get(tgt_mode)
        if want is None:
            return None, False
        # Step28C：靜態結構（fanfare branches + 各 branch 的
        # targeted acts + choose_group）快取；legacy 集合改模組
        # 常數。條件滿足與否仍逐次以當下狀態評估，語意不變。
        # 線B34：快取鍵改 (id(branches), tgt_mode)——clone 卡
        # dict 為複本但 branches 共享，原 id(card) 鍵每 clone
        # 必 miss 重掃；保存 branches 參照防 id 重用。
        branches = (card.get("effects_v2") or {}).get(
            "branches") or []
        if not branches:
            return None, False
        cache_key = (id(branches), tgt_mode)
        hit = _FANFARE_FILTER_CACHE.get(cache_key)
        if hit is not None and hit[0] is branches:
            branch_data = hit[1]
        else:
            # target 空字串的舊資料：依 action_type 預設指定方向
            # （Step102A：卡片指定沿用同向從者動作集，any_card
            # 兩向皆可）。
            legacy = (_LEGACY_TARGET_OPP
                      if tgt_mode in ("opp_follower", "opp_card")
                      else _LEGACY_TARGET_MY
                      if tgt_mode in ("my_follower", "my_card")
                      else _LEGACY_TARGET_OPP | _LEGACY_TARGET_MY)
            branch_data = [
                (br,
                 [a for a in br.get("actions", [])
                  if a.get("target") in want
                  or (not a.get("target")
                      and a.get("action_type") in legacy)],
                 int(br.get("choose_group", 0)))
                for br in branches
                if br.get("trigger") == "fanfare"]
            if len(_FANFARE_FILTER_CACHE) >= 8192:
                _FANFARE_FILTER_CACHE.clear()
            _FANFARE_FILTER_CACHE[cache_key] = (
                branches, branch_data)
        if not branch_data:
            return None, False

        constraints, saw_targeted, untargeted_alt = [], False, False
        unfiltered = False
        for br, acts, group in branch_data:
            # 線B34：無指定動作且非 choose 的分支不影響結果，
            # 免條件評估（原每分支都算）。
            if not acts and group <= 0:
                continue
            # Step28A 自查：choose 無目標選項須條件滿足才算
            # alternative（原版條件未滿足亦開放無目標打出，
            # 法術可繞過指定目標限制）。
            if not self._condition_met(br, self.active, card, static_cost=True):
                continue
            if group > 0 and not acts:
                untargeted_alt = True
            # 線JW255：optional target 可不指定打出（t=0）
            if any(a.get("optional_target") for a in acts):
                untargeted_alt = True
            if not acts:
                continue
            saw_targeted = True
            for a in acts:
                if not self._has_cost_filter(a):
                    # 線F9：未過濾指定效果只取消費用約束，
                    # 不得早退——後段 choose 無目標選項仍須
                    # 登記，否則無目標打出開放與否取決於
                    # branch 書寫順序（模式在前/在後結果不同）。
                    unfiltered = True
                    continue
                constraints.append(a)
        if unfiltered or not saw_targeted or not constraints:
            return None, untargeted_alt
        return constraints, untargeted_alt

    @staticmethod
    def _enemy_target_blocked(follower) -> bool:
        """Step111B：敵方能力指定封鎖（潛行／光紋／無法指定）。

        潛行：不會被敵方的從者攻擊、不會被敵方的能力指定；
        光紋（Aura）：無法被敵方的能力指定。僅擋敵方指定，
        我方能力可正常指定己方潛行／光紋從者；隨機／全體
        效果不受影響（不經此判定）。
        """
        return bool(getattr(follower, "untargetable", False)
                    or getattr(follower, "ambush", False)
                    or getattr(follower, "light_rune", False))

    def _follower_target_ok(self, constraints, follower) -> bool:
        """Step108A：單一從者是否滿足指定目標過濾（legal mask 共用）。

        條件與舊版 get_legal_mask 兩處內聯鏈逐字相同（費用/
        體質/職業/卡名/特性/進化/關鍵字，任一約束通過即
        可；constraints=None 不過濾），僅消除重複計算：
        從者印刷費用每目標只算一次（舊版每約束算一次），
        filter_evolved 每約束只解析一次（舊版同一表達式
        內解析兩次）。短路順序與 any() 一致。
        """
        if constraints is None:
            return True
        cost = self._follower_cost(follower)
        evolved = bool(getattr(follower, "evolved", False))
        name = follower.name
        card_data = follower.card_data
        ward = getattr(follower, "ward", False)
        for a in constraints:
            if not self._cost_filter_ok(a, cost):
                continue
            if not self._stat_filter_ok(a, follower):
                continue
            if not self._class_filter_ok(a, follower):
                continue
            if a.get("filter_name") and a["filter_name"] not in name:
                continue
            if a.get("filter_trait") and not self._trait_ok(
                    card_data, a["filter_trait"]):
                continue
            _ev = self._filter_int(a.get("filter_evolved"))
            if _ev >= 0 and evolved != bool(_ev):
                continue
            _fk = a.get("filter_keyword")
            if _fk:
                # 線E22：原只認 ward，其他關鍵字過濾（必殺/疾馳
                # 等）mask 放行非合格目標、執行才擋，指定槽位
                # 與執行不一致。判定與 _resolve_targets eligible
                # 同步（屬性優先、印刷 keywords 後備）。
                _have = {
                    "ward": ward,
                    "bane": getattr(follower, "bane", False),
                    "drain": getattr(follower, "drain", False),
                    "ambush": getattr(follower, "ambush", False),
                    "intimidate": getattr(
                        follower, "intimidate", False),
                    "barrier": getattr(follower, "barrier", False),
                    "light_rune": getattr(
                        follower, "light_rune", False),
                    # 線H23：授予計入、沉默不計（同 eligible）
                    "last_words": self._follower_has_last_words(
                        follower),
                }.get(_fk)
                if _have is None:
                    _have = _fk in ((card_data or {}).get(
                        "keywords") or [])
                if not _have:
                    continue
            return True
        return False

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
                if val is None or isinstance(val, bool):
                    continue
                # 線H15：bool/非整數 float 不得假造倒數
                # （True 原變倒數1、2.9 原截斷為2）。
                if isinstance(val, float) and not val.is_integer():
                    continue
                try:
                    val = int(val)
                except (TypeError, ValueError):
                    continue
                if val >= 0:
                    return val
        text = str(card.get("skill_text")
                   or card.get("raw_text") or "")
        # 線H15：只認官方括號標記【倒數_N】（日文
        # 【カウントダウン_N】）；原寬鬆 regex 把「召喚
        # 倒數2的護符」等引用他卡倒數的卡文誤判為本卡
        # 倒數2。
        m = re.search(
            r"【(?:倒數|カウントダウン)[_\s：:]*(\d+)】", text)
        return int(m.group(1)) if m else None

    # --- Step136 證據護符 ---
    @classmethod
    def _is_evidence_card(cls, card) -> bool:
        """是否為擁有【證據】的護符卡。

        判定：護符類型且 tribes 含證據（21）、或具名證據
        護符（神域的物證/理想鄉‧尼坎赫亞，手刻/生成卡
        可能缺 tribes）、或 effects_v2/card 明示 is_evidence。
        名稱含「證據」的一般卡不算，避免子字串誤判。
        """
        card = card or {}
        # Step194：官方數字類型 2/3 亦為護符（Step190 正規化漏此處）
        if card.get("type") not in (None, "") and \
                cls._normalized_card_type(card) != "amulet":
            return False
        v2 = card.get("effects_v2") or {}
        if card.get("is_evidence") or v2.get("is_evidence"):
            return True
        if 21 in set(card.get("tribes") or []):
            return True
        return str(card.get("name") or "") in (
            "神域的物證", "理想鄉‧尼坎赫亞",
            "理想鄉·尼坎赫亞")

    def _evidence_entities(self, side: int) -> list:
        self._ensure_state()
        return [e for e in self.amulet_entities[side]
                if self._is_evidence_card(e.get("card"))]

    def _sync_evidence_count(self, side: int = None,
                             force: bool = False):
        """evidence_count 與場上證據護符實體同步。

        場上有證據護符實體時，計數 = 其攜帶證據數合計
        （合併後恆為單一實體）。無實體時預設保留現值：
        感知快照只知估計證據數、不知實體身分，不可憑空
        歸零；force=True 用於實體確實離場（破壞/消失/
        消耗歸零）後歸零。
        """
        self._ensure_state()
        sides = (0, 1) if side is None else (side,)
        for sd in sides:
            entities = self._evidence_entities(sd)
            if entities:
                self.evidence_count[sd] = sum(
                    max(0, int(e.get("evidence", 1) or 0))
                    for e in entities)
            elif force:
                self.evidence_count[sd] = 0

    def _remove_amulet_entity(self, side: int, entity: dict):
        """移出護符實體並清策動佇列（不觸發任何效果）。"""
        entities = self.amulet_entities[side]
        for _i, _e in enumerate(entities):
            if _e is entity:
                del entities[_i]
                break
        else:
            return False
        self.amulet_count[side] = max(
            0, self.amulet_count[side] - 1)
        for _i, _c in enumerate(self.pending_act[side]):
            if _c is entity.get("card"):
                del self.pending_act[side][_i]
                break
        return True

    def _banish_amulet_entity(self, side: int, entity: dict,
                              fire_triggers: bool = True) -> bool:
        """護符消失：不進墓地、不觸發謝幕曲。

        觸發該卡自身的 banished 分支（如理想鄉‧尼坎赫亞
        「消失時回復主戰者 2」）與雙方 ally/opp_card_
        vanished。證據護符消失後計數依剩餘實體同步。
        """
        self._ensure_state()
        card = entity.get("card") or {}
        was_evidence = self._is_evidence_card(card)
        was_sigil = self._is_earth_sigil_card(card)
        if not self._remove_amulet_entity(side, entity):
            return False
        if was_evidence:
            self._sync_evidence_count(side, force=True)
        if was_sigil:
            self._sync_earth_sigils(side, force=True)
        if fire_triggers:
            self.execute_compiled_branches(
                card, trigger="banished", owner=side)
            self._fire_left_field(side, card)
            self._fire_board_triggers(
                side, "ally_card_vanished", context_card=card)
            self._fire_board_triggers(
                1 - side, "opp_card_vanished",
                context_card=card)
        return True

    def _enter_amulet_entity(self, side: int, card: dict,
                             countdown=None,
                             evidence: int = None):
        """護符進場登記（Step136 證據合併在此統一處理）。

        證據護符進場時：自己場上其他證據護符全部消失
        （觸發其 banished 分支，如理想鄉回血），證據數
        合計到新護符（舊合計 + 新卡自帶，預設 1）。滿場
        時若有舊證據護符將消失騰格，新證據護符仍可進場。
        非證據護符滿場回 None。回傳新實體 dict。
        """
        self._ensure_state()
        # 線K254：倒數身分統一在此補齊——呼叫端未傳倒數時
        # 由卡本體推導（原 fanfare 補登記路徑漏傳，倒數
        # 護符永不遞減）；實體倒數寫回卡本體原始值，使
        # 回手重打/已破壞池複本召喚不遺失倒數（實體遞減
        # 不回寫，卡上恆為印刷倒數）。
        if countdown is None:
            countdown = self._card_countdown(card)
        if countdown is not None:
            if card.get("countdown") is None:
                card["countdown"] = countdown
            _v2 = card.get("effects_v2")
            if isinstance(_v2, dict) and \
                    _v2.get("countdown") is None:
                _v2["countdown"] = countdown
        is_evidence = self._is_evidence_card(card)
        # Step137：土之印與證據同理——護符實體攜帶數量，
        # 新土之印護符進場使舊者消失並合計（官方土之印
        # 說明），佔一格；舊版只計 earth_sigils 不佔格。
        is_sigil = self._is_earth_sigil_card(card)
        old_merge = []
        if is_evidence:
            old_merge += self._evidence_entities(side)
        if is_sigil:
            old_merge += [e for e in
                          self._earth_sigil_entities(side)
                          if e not in old_merge]
        if self._board_full(side) and not old_merge:
            return None
        carried = 0
        carried_sigil = 0
        banished_cards = []
        for entity in old_merge:
            if self._is_evidence_card(entity.get("card")):
                carried += max(0, int(entity.get("evidence", 1)
                                      or 0))
            if self._is_earth_sigil_card(entity.get("card")):
                carried_sigil += max(
                    0, int(entity.get("earth_sigils", 1) or 0))
            banished_cards.append(entity.get("card") or {})
            self._remove_amulet_entity(side, entity)
        entity = {"card": card, "countdown": countdown}
        if is_evidence:
            entity["evidence"] = carried + (
                1 if evidence is None else max(0, evidence))
        if is_sigil:
            entity["earth_sigils"] = carried_sigil + 1
        self.amulet_entities[side].append(entity)
        self.amulet_count[side] += 1
        if is_evidence or is_sigil:
            if is_evidence:
                self._sync_evidence_count(side, force=True)
            if is_sigil:
                self._sync_earth_sigils(side, force=True)
            # 舊證據護符消失觸發在新護符登記後結算，順序
            # 近似官方合併（合計先行、消失效果隨後）。
            for old_card in banished_cards:
                self.execute_compiled_branches(
                    old_card, trigger="banished", owner=side)
                self._fire_left_field(side, old_card)
                self._fire_board_triggers(
                    side, "ally_card_vanished",
                    context_card=old_card)
                self._fire_board_triggers(
                    1 - side, "opp_card_vanished",
                    context_card=old_card)
        return entity

    def _adjust_evidence(self, side: int, delta: int):
        """證據數增減（gain_evidence）：調整場上證據護符。

        無證據護符實體時：感知快照估計值直接增減並夾
        下限 0（無實體可破壞）；訓練 sim 場上無護符時
        計數恆 0，增減自然 no-op，不產生幽靈證據。
        實體證據數降至 0 以下時該護符被破壞（非消失：
        進墓地、觸發謝幕曲/ally_amulet_destroyed，不觸發
        banished 分支——策動耗盡證據的官方處理）。
        """
        self._ensure_state()
        entities = self._evidence_entities(side)
        if not entities:
            if int(self.evidence_count[side]) > 0:
                self.evidence_count[side] = max(
                    0, int(self.evidence_count[side]) + delta)
            return
        entity = entities[0]
        entity["evidence"] = int(
            entity.get("evidence", 1) or 0) + delta
        # 合併後應只有一個實體；舊狀態多實體時其餘一併
        # 消失合計，避免並存（防禦性收斂）。
        for extra in entities[1:]:
            entity["evidence"] += max(
                0, int(extra.get("evidence", 1) or 0))
            self._banish_amulet_entity(side, extra)
        if entity["evidence"] <= 0:
            self._destroy_amulet_entity(side, entity)
        else:
            self._sync_evidence_count(side, force=True)

    # --- Step137 土之印護符（與證據同型合併機制）---
    @classmethod
    def _is_earth_sigil_card(cls, card) -> bool:
        card = card or {}
        if card.get("type") not in (None, "") and \
                cls._normalized_card_type(card) != "amulet":
            return False
        v2 = card.get("effects_v2") or {}
        if card.get("is_earth_sigil") or v2.get("is_earth_sigil"):
            return True
        if 8 in set(card.get("tribes") or []):
            return True
        return str(card.get("name") or "") in (
            "大地之魔片", "大地の魔片", "Magic Sediment")

    def _earth_sigil_entities(self, side: int) -> list:
        self._ensure_state()
        return [e for e in self.amulet_entities[side]
                if self._is_earth_sigil_card(e.get("card"))]

    def _sync_earth_sigils(self, side: int = None,
                           force: bool = False):
        self._ensure_state()
        sides = (0, 1) if side is None else (side,)
        for sd in sides:
            entities = self._earth_sigil_entities(sd)
            if entities:
                self.earth_sigils[sd] = sum(
                    max(0, int(e.get("earth_sigils", 1) or 0))
                    for e in entities)
            elif force:
                self.earth_sigils[sd] = 0

    def _adjust_earth_sigils(self, side: int, delta: int):
        """土之印增減：調整場上土之印護符攜帶數。

        官方：土之印+N 時場上有土之印護符則其數量+N，
        無則召喚「大地之魔片」並使其數量為 N（佔一格，
        滿場無法進場則不產生）。數量歸零時該護符破壞。
        無實體的感知估計值直接增減（不憑空召喚估計）。
        """
        self._ensure_state()
        entities = self._earth_sigil_entities(side)
        if not entities:
            if delta > 0 and int(self.earth_sigils[side]) == 0:
                token = {
                    "id": "magic_sediment", "name": "大地之魔片",
                    "type": "amulet", "cost": 1, "atk": 0,
                    "hp": 0, "keywords": [], "tribes": [8],
                    "is_earth_sigil": True,
                    "effects_v2": {
                        "target_mode": "none", "keywords": [],
                        "is_earth_sigil": True, "branches": []}}
                entity = self._enter_amulet_entity(side, token)
                if entity is not None:
                    entity["earth_sigils"] = delta
                    self._sync_earth_sigils(side, force=True)
                return
            self.earth_sigils[side] = max(
                0, int(self.earth_sigils[side]) + delta)
            return
        entity = entities[0]
        entity["earth_sigils"] = int(
            entity.get("earth_sigils", 1) or 0) + delta
        for extra in entities[1:]:
            entity["earth_sigils"] += max(
                0, int(extra.get("earth_sigils", 1) or 0))
            self._banish_amulet_entity(side, extra)
        if entity["earth_sigils"] <= 0:
            self._destroy_amulet_entity(side, entity)
        else:
            self._sync_earth_sigils(side, force=True)

    @staticmethod
    def _normalized_card_type(card) -> str:
        """Step174：卡片類型正規化（官方數字 1從者/2護符/
        3倒數護符/4法術、字串、中文皆可）。滿場出牌守衛
        與 step 出牌分流共用，避免數字類型繞過滿場限制
        （滿場仍可拍站場卡、打出後本體消失）。"""
        raw = (card or {}).get("type", "follower")
        # 線B34：常見正規值直接查表（原每呼叫建 dict 並
        # strip/lower）；未命中走原正規化，結果不變。
        if type(raw) is str:
            hit = _CARD_TYPE_MAP.get(raw)
            if hit is not None:
                return hit
        elif type(raw) is int:
            return _CARD_TYPE_NUM.get(raw, "unknown")
        if isinstance(raw, (int, float)) and not isinstance(
                raw, bool):
            return _CARD_TYPE_NUM.get(int(raw), "unknown")
        text = str(raw or "").strip().lower()
        return _CARD_TYPE_MAP.get(text, text or "unknown")

    def _fanfare_chosen_mode(self, card):
        """線H10：由條件滿足的 fanfare 指定動作推導出牌
        指定模式。回傳 (mode_or_None, has_v2)。

        target_mode 與 fanfare 指定不一致時以實際指定
        動作為準：mode=none 但 fanfare 有 chosen_* 者
        （赤色奔流/誠心的盡小花）原只能無目標打出、
        目標由啟發式決定；mode=opp_follower 但指定只在
        進化段者（慈愛的凜花等）原被迫指定無意義目標。
        無條件滿足的 fanfare 指定時 mode=None，呼叫端
        開放無目標打出。legacy（無 effects_v2）回
        (None, False)，呼叫端沿用 card["target"]。
        """
        v2 = card.get("effects_v2") or {}
        branches = v2.get("branches")
        if not branches:
            return None, False
        # 線B34：對照表改模組常數；先掃分支動作、僅在分支
        # 含指定/legacy 動作時才評估條件（原每 fanfare 分支
        # 都算條件，普通抽牌入場曲亦然）。回傳值不變。
        modes = set()
        for br in branches:
            if br.get("trigger") != "fanfare":
                continue
            _bmodes = None
            _legacy = False
            for a in br.get("actions", []):
                _m = _CHOSEN_MODE_MAP.get(a.get("target"))
                if _m:
                    if _bmodes is None:
                        _bmodes = {_m}
                    else:
                        _bmodes.add(_m)
                elif not a.get("target") and a.get(
                        "action_type") in (
                        _LEGACY_TARGET_OPP | _LEGACY_TARGET_MY):
                    _legacy = True
            if _bmodes is None and not _legacy:
                continue
            if not self._condition_met(
                    br, self.active, card, static_cost=True):
                continue
            if _legacy:
                # target 空字串舊資料：方向不明，交回
                # card["target"] 決定，不推導
                return None, True
            modes |= _bmodes
        if not modes:
            return None, True
        if len(modes) == 1:
            return modes.pop(), True
        if modes <= {"opp_follower", "my_follower",
                     "any_follower"}:
            return "any_follower", True
        if modes <= {"opp_card", "my_card", "any_card"}:
            return "any_card", True
        return "any_card", True

    def get_legal_mask(self) -> np.ndarray:
        self._ensure_state()
        mask = np.zeros(ACTION_SIZE, dtype=np.float32)
        if self.done:
            return mask
        p, opp = self.active, 1 - self.active
        hand = self.hands[p]
        # 線H10：場上超過 5 格（感知/匯入異常狀態）截斷，
        # 否則進化/攻擊槽位溢位污染超進化/BonusPP 等
        # 相鄰動作（第 6 格進化寫入 122 超進化槽）。
        # 線B34：未超格時直接引用原清單（mask 不改場上清單），
        # 免每次 slice 複製；超格截斷語意不變。
        _my_board = self.boards[p]
        _opp_board = self.boards[opp]
        board = _my_board if len(_my_board) <= MAX_BOARD \
            else _my_board[:MAX_BOARD]
        opp_board = _opp_board if len(_opp_board) <= MAX_BOARD \
            else _opp_board[:MAX_BOARD]
        # Step108A：迴圈不變量提出（mask 計算中不改變）：
        # 滿場判定與現有 PP 每張手牌各重算一次；語意不變。
        _board_full = self._board_full(p)
        _cur_pp = self.cur_pp[p]
        # 線B34：合併實體清單每方只建一次（any_card 指定與
        # 策動共用；mask 計算中實體成員不變，條件評估的
        # 土之印/證據同步只寫計數不動實體清單）。
        _ents_cache = {}

        for i, card in enumerate(hand[:MAX_HAND]):
            # Step99B：無法使用的卡（90071210/20 未來/過往之核）
            # 不列入合法出牌動作（AI 搜尋列舉亦以此 mask 為準，
            # 見 validate_action；step 另有出牌前守衛）。
            if card.get("unusable") or \
                    (card.get("effects_v2") or {}).get("unusable"):
                continue
            _preview = self._play_cost_preview(card, p)
            _alt = self._alt_form(card, p, preview=_preview)
            if _alt is not None:
                # 線JW255：替代形態無指定目標；結晶護符佔格
                if _alt[1] == "crystallize" and _board_full:
                    continue
                mask[i * 13 + 0] = 1.0
                continue
            if _preview > _cur_pp:
                continue
            # Step 24/174: 從者/護符同樣佔場上格，滿場完全
            # 不可打出，必須先空出空間（法術/紋章不佔格可打；
            # 證據/土之印護符與舊者合併消失騰格為例外）。
            # 類型先正規化，數字類型（1/2/3）不得繞過。
            _ctype = self._normalized_card_type(card)
            if (_ctype in ("follower", "amulet")
                    or (_ctype == "unknown"
                        and int(card.get("hp", 0) or 0) > 0)) \
                    and _board_full \
                    and not self._is_emblem_card(card) \
                    and not (self._is_evidence_card(card)
                             and self._evidence_entities(p)) \
                    and not (self._is_earth_sigil_card(card)
                             and self._earth_sigil_entities(p)):
                # Step136：滿場時證據護符仍可打出——舊證據
                # 護符消失騰格，證據數合計到新護符。
                continue
            tgt_mode = card.get("target", "none")
            _derived, _has_v2 = self._fanfare_chosen_mode(card)
            if _has_v2:
                # 線H10：以條件滿足的 fanfare 指定為準；
                # 無指定段時無目標打出（指定只在進化段/
                # 條件未滿足段者不被迫指定、法術不被誤擋）
                tgt_mode = _derived or "none"
            elif tgt_mode in (None, "", "none"):
                tgt_mode = (card.get("effects_v2") or {}).get(
                    "target_mode", "none")
            if tgt_mode == "any_follower":
                constraints, untargeted_alt = \
                    self._fanfare_target_filters(card, tgt_mode)
                _any_t = False
                for _side, _off in ((opp, 2), (p, 8)):
                    _tb = opp_board if _side == opp else board
                    _must = [j for j, f in enumerate(_tb)
                             if f.hp > 0 and getattr(
                                 f, "must_be_targeted", False)
                             and not self._enemy_target_blocked(f)] \
                        if _side == opp else []
                    for j, f in enumerate(_tb):
                        if f.hp > 0 and not (
                                getattr(f, "untargetable", False)
                                or (_side == opp and (
                                    getattr(f, "ambush", False)
                                    or getattr(
                                        f, "light_rune", False)))) \
                                and (not _must or j in _must) \
                                and self._follower_target_ok(
                                    constraints, f):
                            mask[i * 13 + (_off + j)] = 1.0
                            _any_t = True
                if untargeted_alt or (not _any_t and _ctype in (
                        "follower", "amulet")):
                    mask[i * 13 + 0] = 1.0
            elif tgt_mode in ("opp_follower", "my_follower"):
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
                         if f.hp > 0
                         and getattr(f, "must_be_targeted", False)
                         and not self._enemy_target_blocked(f)] \
                    if tgt_mode == "opp_follower" else []
                targetable = [
                    j for j, f in enumerate(tgt_board)
                    if f.hp > 0
                    and not (getattr(f, "untargetable", False)
                            or (tgt_mode == "opp_follower"
                                and (getattr(f, "ambush", False)
                                     or getattr(f, "light_rune", False))))
                    and (not _must or j in _must)
                    and self._follower_target_ok(constraints, f)]
                for j in targetable:
                    mask[i * 13 + (offset + j)] = 1.0
                if untargeted_alt or (not targetable and _ctype in ("follower", "amulet")):
                    mask[i * 13 + 0] = 1.0
            elif tgt_mode in ("any_card", "opp_card", "my_card"):
                # Step102A：戰場卡片指定（含護符）——合併實體索引：
                # 每方戰場實體（從者＋護符）依 _board_entities 順序
                # 編號 0..4，對應既有出牌指定槽位（敵方 t=2..6、
                # 我方 t=8..12），不動 ACTION_SIZE。從者沿用上方
                # 同款過濾；護符以 _amulet_eligible 逐約束判定。
                # 無合法目標時法術不可打、從者/護符本體以無目標
                # 進場（沿用既有慣例）。
                constraints, untargeted_alt = \
                    self._fanfare_target_filters(card, tgt_mode)
                _sides = ((opp, 2), (p, 8)) \
                    if tgt_mode == "any_card" \
                    else ((opp, 2),) if tgt_mode == "opp_card" \
                    else ((p, 8),)
                _any_targetable = False
                for _side, _offset in _sides:
                    _ents = _ents_cache.get(_side)
                    if _ents is None:
                        _ents = self._board_entities(_side)
                        _ents_cache[_side] = _ents
                    _must = [j for j, (k, o) in enumerate(_ents)
                             if k == "follower" and o.hp > 0
                             and getattr(o, "must_be_targeted", False)
                             and not (getattr(o, "untargetable", False)
                                      or (_side == opp and (
                                          getattr(o, "ambush", False)
                                          or getattr(o, "light_rune", False))))] \
                        if _side == opp else []
                    for j, (k, o) in enumerate(_ents):
                        if k == "follower":
                            _ok = (
                                o.hp > 0
                                and not (getattr(o, "untargetable", False)
                                     or (_side == opp and (
                                         getattr(o, "ambush", False)
                                         or getattr(o, "light_rune", False))))
                                and (not _must or j in _must)
                                and self._follower_target_ok(
                                    constraints, o))
                        else:
                            # 護符：必指從者存在時不可選（既有
                            # must_be_targeted 語意）；其餘過濾
                            # 由 _amulet_eligible 逐約束判定。
                            _ok = (not _must and (
                                constraints is None or any(
                                    self._amulet_eligible(
                                        a, o, executing_card=card)
                                    for a in constraints)))
                        if _ok:
                            mask[i * 13 + (_offset + j)] = 1.0
                            _any_targetable = True
                if untargeted_alt or (not _any_targetable and _ctype in ("follower", "amulet")):
                    mask[i * 13 + 0] = 1.0
            else:
                # "none" 與未知/新版 target_mode 一律可無目標打出：
                # 舊版未知值直接無任何合法動作，1 費可打牌會被
                # mask 誤擋、規劃只剩結束回合（Step 24 實機）。
                mask[i * 13 + 0] = 1.0

        # 第一層 Batch A：進化/超進化解禁依 first_player
        # 判先後攻（先攻 T5/T7、後攻 T4/T6）；first_player=0
        # 時與舊版逐字等價，live 我方後攻不再誤擋 T4/T6。
        _fp = getattr(self, "first_player", 0) or 0
        can_evo = self.turn >= (5 if p == _fp else 4)
        can_sevo = self.turn >= (7 if p == _fp else 6)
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

        # 線B34：可攻擊目標每敵從者只算一次（原 closure 每
        # 攻擊者×目標重算 getattr 鏈）；判定與線A5 相同：
        # hp<=0 未清理者不擋守護、不作攻擊目標。
        _attackable = [
            t.hp > 0 and not (
                getattr(t, "cannot_be_attacked", False)
                or getattr(t, "intimidate", False)
                or getattr(t, "ambush", False))
            for t in opp_board]
        has_ward = any(f.ward and _attackable[j]
                       for j, f in enumerate(opp_board))
        for i, f in enumerate(board):
            # Step111B：攻擊力 0 的從者仍可攻擊（0 傷；官方必殺
            # 說明「0 攻必殺仍可破壞敵方從者」為據）。
            if f.hp <= 0 or not f.can_attack or \
                    getattr(f, "cannot_attack", False):
                continue
            _ignore = getattr(f, "ignore_ward", False)
            if (not has_ward or _ignore) and f.can_face:
                mask[127 + i * 6 + 0] = 1.0
            for j, target in enumerate(opp_board):
                if not _attackable[j]:
                    continue
                if has_ward and not target.ward and not _ignore:
                    continue
                mask[127 + i * 6 + (j + 1)] = 1.0

        if p == 1 - (getattr(self, "first_player", 0) or 0) and ((self.turn <= 5 and not self.extra_pp_used[0]) or (self.turn >= 6 and not self.extra_pp_used[1])):
            mask[157] = 1.0

        # 策動獨立補丁：160-164 主動策動，索引=合併實體序
        _my_ents = _ents_cache.get(p)
        if _my_ents is None:
            _my_ents = self._board_entities(p)
        for _j, (_kind, _obj) in enumerate(_my_ents):
            if self._engage_legal(p, _kind, _obj):
                mask[ENGAGE_ACTION_BASE + _j] = 1.0

        # 融合獨立編碼：165+融合卡索引*9+素材索引（自選素材）
        # 線B34：先篩融合卡（未 unusable 且有 fusion_target，
        # 與 _fusion_legal 前置判定相同），非融合卡不進
        # 9x9 雙迴圈（原每 mask 恆 81 次 _fusion_legal 呼叫，
        # 多數構築手牌無融合卡全數早退）。候選仍逐格走
        # _fusion_legal，合法判定不變。
        _hn = min(len(hand), MAX_HAND)
        for _i in range(_hn):
            _fc = hand[_i]
            if _fc.get("unusable") or not (
                    _fc.get("effects_v2") or {}).get(
                        "fusion_target") or (
                    _fc.get("effects_v2") or {}).get("unusable"):
                continue
            for _j in range(_hn):
                if self._fusion_legal(p, _i, _j):
                    mask[FUSION_ACTION_BASE + _i * MAX_HAND
                         + _j] = 1.0

        mask[158] = 1.0
        return mask

    def _fused_this_turn(self, card) -> bool:
        """線LN255 Nai 定版：一張卡一回合只能融合一次。
        標記 (turn, active) 識別玩家回合（turn 只在先攻
        回合開始遞增）；同名不同實例各自一次。"""
        mark = (card or {}).get("_fused_turn") \
            if isinstance(card, dict) else None
        return (isinstance(mark, (list, tuple))
                and len(mark) == 2
                and mark[0] == getattr(self, "turn", None)
                and mark[1] == getattr(self, "active", None))

    def _mark_fused_this_turn(self, card) -> None:
        if isinstance(card, dict):
            card["_fused_turn"] = [self.turn, self.active]

    def _fusion_legal(self, p, i, j) -> bool:
        """融合自選合法性：融合卡有 fusion_target、素材為
        手牌中另一張合格卡。線LN255 Nai 定版：融合只能
        自己回合，且一張卡一回合只能融合一次——masking
        與 step/_do_fusion 同走此判定雙擋。不扣 PP
        （瑟霏 PP2 為 hand_fusion 付費段，PP 不足時該段
        不發、融合照常）。"""
        if p != getattr(self, "active", None):
            return False
        hand = self.hands[p]
        if i == j or not (0 <= i < len(hand)) \
                or not (0 <= j < len(hand)):
            return False
        card = hand[i]
        if self._fused_this_turn(card):
            return False
        if card.get("unusable") or \
                (card.get("effects_v2") or {}).get("unusable"):
            return False
        v2 = card.get("effects_v2") or {}
        if not v2.get("fusion_target"):
            return False
        names = v2.get("fusion_target_names") or []
        if isinstance(names, str):
            names = [names]
        return self._fusion_material_ok(
            str(v2["fusion_target"]), list(names), hand[j])

    def _do_fusion(self, p, i, j) -> bool:
        """執行一次手牌融合（玩家自選素材，一次一張）。

        展示融合卡、不展示素材（資訊面：對手編碼不含手牌
        內容，素材身分不外洩）。素材消耗不計墓地影子、
        不進已破壞池；變身留手素材（核）回手。hand_fusion
        只觸發一次（本次融合），瑟霏 PP2 付費段由
        execute_compiled_branches 既有守衛處理。
        """
        if not self._fusion_legal(p, i, j):
            return False
        card = self.hands[p][i]
        # 線LN255：先標記再結算，hand_fusion 內巢狀 fuse/
        # 再融合同卡同回合一併擋下。
        self._mark_fused_this_turn(card)
        mat = self.hands[p].pop(j)
        if isinstance(card.get("fused_kinds"), list):
            card["fused_kinds"] = list(card["fused_kinds"])
        _any_amulet = \
            self._normalized_card_type(mat) == "amulet" \
            or self._trait_ok(mat, "證據")
        _back = self._fuse_material_side_effect(mat, card, p)
        if _back is not None:
            self.hands[p].insert(min(j, len(self.hands[p])),
                                 _back)
        else:
            # 融合素材不成為影子（身分留 graveyard_cards
            # 供參照，不計墓地數量、不入已破壞池）；
            # 線Z254：標記未計數，回收此身分不扣墓地數
            self.graveyard_cards[p].append(
                {**mat, "_graveyard_uncounted": True})
        card["fused_count"] = int(card.get("fused_count", 0)) + 1
        self.fusion_count[p] += 1
        _mat_cost = int(mat.get("cost", 0) or 0)
        card["fused_cost_sum"] = int(
            card.get("fused_cost_sum", 0)) + _mat_cost
        self.fusion_cost_sum[p] += _mat_cost
        self._note_fused_kind(card, mat)
        self.execute_compiled_branches(
            card, trigger="hand_fusion", owner=p,
            context_card=mat)
        self._fire_board_triggers(
            p, "fusion_performed", context_card=card)
        if _any_amulet:
            self._fire_board_triggers(
                p, "amulet_fusion", context_card=card)
        return True

    @staticmethod
    def _act_costs(branches):
        """策動 PP/證據成本彙總（線G13）。

        choose 群組互斥只執行一選項，成本取選項最小值
        （原 act_cost 取全分支 max、證據全分支加總，
        選項 1費/-1證據與 3費/-2證據誤判需 3費/-3證據
        才可策動）。非 choose 分支維持既有彙總。
        """
        groups = {}
        base = []
        for br in branches:
            g = int(br.get("choose_group", 0) or 0)
            if g > 0:
                groups.setdefault(g, []).append(br)
            else:
                base.append(br)

        def _ev(br):
            return sum(
                -int(a.get("value", 0) or 0)
                for a in br.get("actions", [])
                if a.get("action_type") == "gain_evidence"
                and int(a.get("value", 0) or 0) < 0)

        costs = [int(br.get("act_cost", 0) or 0) for br in base]
        ev_cost = sum(_ev(br) for br in base)
        for opts in groups.values():
            costs.append(min(
                int(br.get("act_cost", 0) or 0) for br in opts))
            ev_cost += min(_ev(br) for br in opts)
        return (max(costs) if costs else 0), ev_cost

    def _engage_info(self, card):
        """回傳 (act_cost, repeatable, evidence_cost) 或 None。"""
        branches = [br for br in
                    (card.get("effects_v2") or {}).get(
                        "branches", [])
                    if br.get("trigger") == "act"]
        if not branches:
            return None
        cost, ev_cost = self._act_costs(branches)
        cost = max(0, cost)
        repeatable = any(br.get("act_repeatable")
                         for br in branches)
        return cost, repeatable, ev_cost

    def _engage_legal(self, side, kind, obj) -> bool:
        card = obj.card_data if kind == "follower" \
            else obj.get("card") or {}
        # 線B34：act 分支只掃一次（原 _engage_info 掃一遍、
        # 此處再掃一遍，且 _act_costs 在條件滿足時被覆寫
        # 白算）。無 act 分支即非法，與 _engage_info 回 None
        # 相同；repeatable 由同一清單判定。
        _all_act = [(i, br) for i, br in enumerate(
            (card.get("effects_v2") or {}).get("branches", []))
            if br.get("trigger") == "act"]
        if not _all_act:
            return False
        repeatable = any(br.get("act_repeatable")
                         for _i, br in _all_act)
        # 線H17：合法判定只計實際可執行分支。原 evolved_only
        # 未進化/unevolved_only 已進化/once_per_turn 已用/
        # sequence 未輪到/partial 代價抑制分支仍進 mask，
        # step 空轉不扣費不效果，搜尋可無限重選。
        _evolved = bool(kind == "follower"
                        and getattr(obj, "evolved", False))
        _has_evo_only = any(br.get("evolved_only")
                            for _i, br in _all_act)
        _seq_max = max((int(br.get("sequence_index", 0) or 0)
                        for _i, br in _all_act), default=0)
        def _executable(_i, br):
            if br.get("evolved_only") and not _evolved:
                return False
            if _evolved and _has_evo_only and \
                    not br.get("evolved_only"):
                return False
            if br.get("unevolved_only") and _evolved:
                return False
            _seq = int(br.get("sequence_index", 0) or 0)
            if _seq > 0:
                _cur = getattr(self, "_seq_state", {}).get(
                    (side, self._card_instance_key(card),
                     "act"), 1)
                if _seq_max > 0 and _cur > _seq_max:
                    _cur = 1
                if _cur != _seq:
                    return False
            if br.get("once_per_turn"):
                if kind == "follower":
                    if ("act", _seq, _i) in getattr(
                            obj, "once_used_branches", set()):
                        return False
                elif (side, self._card_instance_key(card),
                      "act", _seq, _i) in getattr(
                        self, "once_per_turn_used", set()):
                    return False
            if br.get("partial"):
                if int(br.get("choose_group", 0) or 0) > 0 or \
                        any(a.get("action_type")
                            in _ENGAGE_PARTIAL_COST_ACTS
                            for a in br.get("actions", [])):
                    return False
            return True
        _exec_act = [br for _i, br in _all_act
                     if _executable(_i, br)]
        if not _exec_act:
            return False
        # 線H12：choose/條件分支只執行其一，合法費用以
        # 條件滿足分支的最低 act_cost 為準（原 max 使
        # 1費選項在1PP時被mask擋下、執行卻只扣1）。
        _met = [br for br in _exec_act
                if self._condition_met(
                    br, side, card,
                    self_follower=obj
                    if kind == "follower" else None)]
        if _met:
            cost = min(int(br.get("act_cost", 0) or 0)
                       for br in _met)
            _groups = {}
            ev_cost = 0
            for br in _met:
                _ev = sum(
                    -int(a.get("value", 0) or 0)
                    for a in br.get("actions", [])
                    if a.get("action_type")
                    == "gain_evidence"
                    and int(a.get("value", 0) or 0) < 0)
                _g = int(br.get("choose_group", 0) or 0)
                if _g > 0:
                    _groups[_g] = min(
                        _groups.get(_g, _ev), _ev)
                else:
                    ev_cost += _ev
            ev_cost += sum(_groups.values())
        else:
            # 線B34：條件全未滿足時費用/證據沿用 _engage_info
            # 全分支彙總（與原版相同），僅在此路徑才計算。
            cost, ev_cost = self._act_costs(
                [br for _i, br in _all_act])
            cost = max(0, cost)
        if cost > self.cur_pp[side]:
            return False
        if ev_cost > 0 and self._metric(
                "evidence_count", side) < ev_cost:
            return False
        if kind == "follower" and (
                obj.hp <= 0
                or getattr(obj, "silenced", False)):
            return False
        if not repeatable:
            acted = getattr(obj, "acted_this_turn", False) \
                if kind == "follower" \
                else obj.get("acted_this_turn", False)
            if acted:
                return False
        # Step209：策動分支條件未滿足者不進合法 mask
        # （原 step 回 True 空轉、可無限重複選）。
        # 線B34：_met 即同一條件判定結果（原版在此逐分支
        # 重算一遍）；_met 空等價於原 any(...) 為 False。
        if not _met:
            return False
        return True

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

    def _fire_left_field(self, side, card, self_follower=None):
        """線AK254：離場時觸發（left_field）。

        官方用語集「場を離れる」：場上卡被破壞/消滅/移動至
        其他場所而移除；變身不視為離場。相對序（官方未查得
        同時誘發選序原文，固定近似）：破壞時謝幕曲先、離場
        後；消失時 banished 先、離場後；回手入手機後分派。
        沉默守衛由 execute_compiled_branches 統一處理。
        """
        if card:
            self.execute_compiled_branches(
                card, trigger="left_field", owner=side,
                self_follower=self_follower)

    def _process_vanished(self, side, f):
        self._ensure_state()
        self._last_vanished_opp_follower = \
            self._snapshot_vanished(f)
        self._fire_left_field(side, f.card_data, f)
        self._fire_board_triggers(
            side, "ally_card_vanished", context_follower=f)
        self._fire_board_triggers(
            1 - side, "opp_card_vanished", context_follower=f)

    def _vanish_follower(self, side, f):
        """線D12：從者消失統一路徑（放逐/滿手回手/標記消失）：
        快照、自身 banished 分支、雙方消失監視。原滿手回手
        漏自身分支、標記消失漏敵方監視與自身分支。"""
        if f in self.boards[side]:
            self.boards[side].remove(f)
        self._last_vanished_opp_follower = \
            self._snapshot_vanished(f)
        self.execute_compiled_branches(
            f.card_data, trigger="banished",
            owner=side, self_follower=f)
        self._fire_left_field(side, f.card_data, f)
        self._fire_board_triggers(
            side, "ally_card_vanished", context_follower=f)
        self._fire_board_triggers(
            1 - side, "opp_card_vanished", context_follower=f)

    def _flush_pending_vanish(self):
        pending = getattr(self, "_pending_vanish", [])
        self._pending_vanish = []
        for side, f in pending:
            self._process_vanished(side, f)

    def _cleanup_dead_followers(self, side: int,
                                _defer_vanish: bool = False,
                                _defer_destroyed_watchers: bool = False):
        alive = []
        dead = []
        for f in self.boards[side]:
            if f.hp > 0:
                alive.append(f)
            else:
                dead.append(f)
        self.boards[side] = alive
        # Step156/189/190：血量歸 0 的離場消失者（怨靈）
        # 改為消失——不進墓地/亡者召還池、不觸發謝幕曲。
        # 結算順序：一般破壞（謝幕曲）先、消失後（怨靈撞
        # 2/1，2/1 先被破壞、怨靈才消失，Nai 確認）。
        # 戰鬥跨方以 _defer_vanish 延後至雙方破壞結算完。
        _vanished = [f for f in dead
                     if getattr(f, "vanish_on_leave", False)
                     and not getattr(f, "silenced", False)]
        if _vanished:
            dead = [f for f in dead if f not in _vanished]
        for f in dead:
            self.graveyard[side] += 1
            self._ensure_state()
            _gy_entry = self._restore_printed_identity(
                dict(f.card_data or {}))
            _gy_entry.pop("_graveyard_uncounted", None)
            self.graveyard_cards[side].append(_gy_entry)
            # Step136：亡者召還池只收「已被破壞的從者」。
            # 此漏斗是唯一破壞離場路徑（戰鬥/效果破壞
            # 皆 hp<=0 後經此清理）；捨棄、融合素材、燒牌、
            # 放逐、返回手牌不經此處，不入池。存複本並清
            # 費用修正，原始消費以 card_data.cost 為準。
            _df_entry = self._restore_printed_identity(
                self._reset_cost_mods(dict(f.card_data or {})))
            for _k in ("evolved", "super_evolved", "silenced"):
                _df_entry.pop(_k, None)  # Step212D 原卡身分
            _df_entry["_entered_field"] = True  # Step175 入過場
            self.destroyed_followers[side].append(_df_entry)
            self._note_destroyed_card(side, f.card_data)
            # Step99A：本回合被破壞的式神從者原始攻/血合計
            # （90034120 式神‧貴人進場 +X/+Y）。判定用 _trait_ok
            # （名稱含「式神」或 tribes 含 13）；攻/血取印刷值
            # （card_data atk/hp，hp 缺時退回 life），非當下
            # buff 後值。只計此漏斗：捨棄/融合/放逐/返回皆不經
            # 此處，故不計入（官方「被破壞」僅含破壞離場）。
            if self._trait_ok(f.card_data, "式神"):
                _cd = f.card_data or {}
                _o_atk = int(_cd.get("atk", 0) or 0)
                _o_hp = int(_cd.get("hp", _cd.get("life", 0)) or 0)
                self.destroyed_shikigami_atk_sum_turn[side] += _o_atk
                self.destroyed_shikigami_hp_sum_turn[side] += _o_hp
        # Step225：同時破壞先全數登記墓地/已破壞池/式神合計，
        # 再依序發謝幕曲——第一隻謝幕曲的死靈術門檻/亡者召還
        # 須讀得到同批死者（原逐隻登記+發動交錯，門檻少算）。
        for f in dead:
            # 線H31：謝幕曲已被移除者印刷/授予分支皆不發動；
            # 線AK254：離場時為不同能力，移除謝幕曲不擋離場，
            # 且相對序謝幕曲先、離場後。
            if "last_words" in (getattr(f, "lost_keywords", [])
                                or []):
                self._fire_left_field(side, f.card_data, f)
                continue
            self.execute_compiled_branches(
                f.card_data, trigger="last_words", owner=side,
                self_follower=f)
            # Step99E：動態授予的謝幕曲（10953310 驅趕死神，
            # grant_last_words 存入 Follower.granted_branches）。
            # 以合成卡 dict 執行授予分支（context_follower=f
            # 供 summon_same_name 取死亡從者身分；self_follower=f
            # 使沉默守衛生效——被沉默者授予分支已在 silence()
            # 清除，此處為雙重保險）。授予分支只在破壞離場
            # 時執行：放逐/返回手牌不經此漏斗，離場即隨實例
            # 消失；回合結束不清除（常駐授予，除非離場/沉默）。
            _granted = list(getattr(f, "granted_branches", []) or [])
            if _granted:
                self.execute_compiled_branches(
                    {"effects_v2": {"branches": _granted}},
                    trigger="last_words", owner=side,
                    self_follower=f, context_follower=f)
            self._fire_left_field(side, f.card_data, f)
        # 線AF254：同時破壞分段——雙方謝幕曲全數結算後才
        # 分派「被破壞時」監視（官方順序：謝幕曲先、其他
        # 卡被破壞時後）；_cleanup_dead_both 延後此段。
        if not _defer_destroyed_watchers:
            self._fire_destroyed_watchers(side, dead)
        if _vanished:
            if _defer_vanish:
                if not hasattr(self, "_pending_vanish"):
                    self._pending_vanish = []
                self._pending_vanish.extend(
                    (side, f) for f in _vanished)
            else:
                for f in _vanished:
                    self._process_vanished(side, f)
        return dead

    def _fire_destroyed_watchers(self, side, dead):
        # Step22: 我方從者被破壞觸發（倖存者，含謝幕曲新召喚者）；
        # depth 守衛防連鎖觸發無限遞迴。結算中離場/死亡的
        # 監視源不幽靈觸發（場上成員檢查）。
        if dead and self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                for _ in dead:
                    for f in list(self.boards[side]):
                        if f.hp > 0 and f in self.boards[side]:
                            self.execute_compiled_branches(
                                f.card_data,
                                trigger="ally_follower_destroyed",
                                owner=side, self_follower=f)
                    self._ensure_state()
                    for entity in list(self.amulet_entities[side]):
                        if any(e is entity for e in
                               self.amulet_entities[side]):
                            self.execute_compiled_branches(
                                entity["card"],
                                trigger="ally_follower_destroyed",
                                owner=side)
                    for emblem in list(self.emblems[side]):
                        if any(e is emblem
                               for e in self.emblems[side]):
                            self.execute_compiled_branches(
                                emblem,
                                trigger="ally_follower_destroyed",
                                owner=side)
            finally:
                self._trigger_depth -= 1
        # 線B12：敵方從者被破壞監視（opp_follower_destroyed，
        # 原 compiled 歸 unsupported 不發動）；逐張分派，
        # 消失（vanish）不算破壞不分派。
        if dead:
            for _df in dead:
                self._fire_board_triggers(
                    1 - side, "opp_follower_destroyed",
                    context_follower=_df)

    def _cleanup_dead_both(self, first_side):
        """線AF254：雙方同時破壞分段結算。

        順序：回合玩家方謝幕曲→對方謝幕曲→雙方「被破壞
        時」監視（同序）→消失（破壞先、消失後 Step190）。
        原逐方 cleanup 使非回合方（side0）謝幕曲先行，且
        一方監視夾在對方謝幕曲之前。
        """
        dead_by_side = {}
        for side in (first_side, 1 - first_side):
            dead_by_side[side] = self._cleanup_dead_followers(
                side, _defer_vanish=True,
                _defer_destroyed_watchers=True)
        for side in (first_side, 1 - first_side):
            self._fire_destroyed_watchers(
                side, dead_by_side.get(side) or [])
        self._flush_pending_vanish()

    @staticmethod
    def _spellboost_count(card) -> int:
        """線H13：增幅計數安全讀取（None/非數值/負值→0）。"""
        try:
            return max(0, int((card or {}).get(
                "spellboost_count", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _apply_spellboost_to_hand(self, player: int, amount: int = 1):
        if amount <= 0:
            return
        # 線H13：逐次結算——每次先計數+1 再觸發。原版先
        # 加滿 amount 才連續觸發：門檻條件（增幅>=2）在
        # 第一次觸發就誤讀滿額重複發動；觸發中抽入的
        # 增幅卡被後續觸發減費卻沒拿到計數。
        for _ in range(amount):
            # 線B226：快照逐次取——前一次觸發中抽入/生成
            # 的增幅卡應吃到後續次數的計數與觸發（原快照
            # 取在迴圈外，計數照加但 hand_spellboost 永不
            # 分派，計數與減費不一致）。
            _snap = self._hand_snapshot_keys(player)
            new_hand = []
            for c in self.hands[player]:
                # Step142：魔力增幅只作用於擁有增幅機制/觸發的
                # 手牌（官方【魔力增幅】卡），普通卡不累積計數，
                # 避免回手/複製後誤帶門檻與減費。
                if not (self._has_spellboost_mechanic(c)
                        or self._has_spellboost_trigger(c)):
                    new_hand.append(c)
                    continue
                updated = dict(c)
                updated["spellboost_count"] = \
                    self._spellboost_count(updated) + 1
                new_hand.append(updated)
            self.hands[player] = new_hand
            # Step87 手牌中魔力增幅觸發（減費/X 成長由分支表達）
            self._fire_hand_triggers(player, "hand_spellboost", snapshot_keys=_snap)

    @staticmethod
    def _has_spellboost_trigger(card: dict) -> bool:
        """Step103A2：卡片是否擁有【魔力增幅時】效果——即
        effects_v2 含 trigger == "hand_spellboost" 的分支。
        與 _has_spellboost_mechanic（condition_type ==
        "spellboost"，魔力增幅計數門檻/費用折抵用）不同：
        門檻型分支在打出時結算，非每次增幅觸發，不算
        【魔力增幅時】。"""
        return any(br.get("trigger") == "hand_spellboost"
                   for br in ((card or {}).get("effects_v2")
                              or {}).get("branches", []))

    def _apply_spellboost_to_hand_card(self, player: int, card: dict,
                                       amount: int = 1):
        """Step103A2：單張手牌魔力增幅（10931120 造鑰之靈進化時）。

        僅指定卡 spellboost_count +amount，並僅該卡的
        hand_spellboost 分支觸發 amount 次——與全體版
        _apply_spellboost_to_hand（全手牌 +amount、全手牌
        觸發）區分。次數先加滿再逐次觸發，與全體版順序
        語意一致（門檻型條件讀到新計數；cost_reduce_self
        每觸發一次累積一次）。手牌 dict 以複本取代後再觸發，
        與全體版同例，避免改到牌堆共用參照；觸發期間設
        _in_hand_trigger / _trigger_depth，與
        _fire_hand_triggers 同等防遞迴。指定卡已不在手牌
        （觸發中被移走）時停止，不報錯。
        """
        if amount <= 0 or card is None:
            return
        # 線H13：逐次計數+觸發（同全體版），門檻條件
        # 不得在第一次觸發就讀到滿額。
        updated = card
        for _ in range(amount):
            _idx = next((i for i, c in enumerate(
                self.hands[player]) if c is updated), -1)
            if _idx < 0:
                return
            nxt = dict(updated)
            nxt["spellboost_count"] = \
                self._spellboost_count(nxt) + 1
            self.hands[player][_idx] = nxt
            updated = nxt
            if getattr(self, "_in_hand_trigger", False) or \
                    getattr(self, "_trigger_depth", 0) >= 8:
                continue
            self._in_hand_trigger = True
            self._trigger_depth = getattr(
                self, "_trigger_depth", 0) + 1
            try:
                self.execute_compiled_branches(
                    updated, trigger="hand_spellboost",
                    owner=player)
            finally:
                self._trigger_depth -= 1
                self._in_hand_trigger = False
            # 觸發可能以複本取代手牌（減費等）：以同名同
            # 計數定位現役實例續下一輪，找不到即離手停止。
            if not any(c is updated for c in self.hands[player]):
                _cand = [c for c in self.hands[player]
                         if c.get("name") == updated.get("name")
                         and self._spellboost_count(c) >=
                         self._spellboost_count(updated)]
                if not _cand:
                    return
                updated = _cand[0]

    def _resolve_targets(self, act, p, t_idx, chosen_opp, chosen_my,
                         self_follower, context_follower, default_target,
                         executing_card=None, trigger=None,
                         exclude_follower=None):
        """action target → [(side, Follower)]（Step22）。

        target 空字串 = 舊 cards.json：嚴格依出牌 t_idx（無指定即
        no-op，Step21 行為不變）。明確 chosen_* 而無指定索引時
        （進化/攻擊/回合觸發）以最佳目標近似玩家選擇；random_*
        用 env.rng 不放回抽選（determinized）；all_* 全體。
        Step26B：filter_cost/min/max 過濾所有目標型態（指定/
        隨機/全體/任一/自身/攻擊者，印刷費用）；指定到不合
        費用者回空（效果安全跳過、不改選他人），legal mask
        同步過濾出牌指定槽位。
        Step102A：chosen_*_card（戰場卡片指定，含護符）回傳
        [(side, Follower | 護符實體 dict)]；護符實體僅
        destroy_follower / destroy_opp_follower /
        banish_follower 三動作分派處理（其餘動作收到護符
        實體會誤用，validator 擋下此類寫法、此處亦過濾）。
        合併實體索引見 _board_entities；明確索引來自出牌
        t_idx（step() 已轉 chosen_opp/my），無明確索引時
        （如超進化動作無目標槽位）以啟發式決定。
        """
        opp = 1 - p
        target = act.get("target", "") or default_target
        strict = not act.get("target", "")
        # 線JW255：optional target（「指定…如果完成指定」）——
        # 出牌 t=0 明示不指定，不啟發式代選（不動 ACTION：
        # t=0 本就是無目標槽）。非 fanfare 觸發不適用。
        if act.get("optional_target") and trigger == "fanfare" \
                and t_idx == 0:
            return []
        # Step99 D1：target_count 允許 0（舊版 max(1, …) 使
        # target_count_source=0（如 board_count_diff X<=0、
        # last_discarded_count 無捨棄）仍強制選 1 個目標，
        # 10811110 X<=0 會誤破壞 1 張、11044110 無捨棄仍
        # 會打 8 傷）。0 僅影響計數型目標（random_*/多指定
        # chosen_*、highest/lowest）；self/attacker/all_* 等
        # 不計數目標不受影響；預設 target_count=1 行為不變。
        count = max(0, int(act.get("target_count") or 0)) if "target_count" in act and act.get("target_count") is not None else 1  # 線JX255 None 防禦
        # chosen_* 單指定分支不看 count 即回傳 1 個目標，
        # count==0 時亦須回空（random_* 等已由 sample 的
        # min(count, …) 自然回空）。
        if count == 0 and target in (
                "chosen_opp_follower", "chosen_my_follower",
                "chosen_any_follower", "chosen_opp_card",
                "chosen_my_card", "chosen_any_card"):
            return []

        def eligible(f):
            # 線C6：hp<=0 未清理者不作指定/隨機/全體目標
            if getattr(f, "hp", 0) <= 0:
                return False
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
            # Step209：效果（超）進化目標池排除已進化/不能進化者
            # （指定/隨機/全體皆然，原啟發式會浪費在已進化大怪）
            if act.get("action_type") in (
                    "evolve_follower", "super_evolve_follower") and (
                    getattr(f, "evolved", False)
                    or getattr(f, "cannot_evolve", False)):
                return False
            fe = self._filter_int(act.get("filter_evolved"))
            if fe >= 0 and bool(getattr(f, "evolved", False)) != bool(fe):
                return False
            # Step99C：只取已受到傷害的從者（當前 hp < max_hp；
            # 90044310 銀冰吐息模式(1)破壞已受傷敵從者用）
            if act.get("filter_damaged") and not (
                    getattr(f, "hp", 0) < getattr(f, "max_hp", 0)):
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
                    # Step99A：謝幕曲判定共用 _card_has_last_words
                    # （與 summon_from_destroyed 的 filter_last_words
                    # 同一判定）。線H23：授予計入、沉默不計。
                    "last_words": self._follower_has_last_words(f),
                }.get(fk)
                if have is None:
                    have = fk in ((getattr(f, "card_data", None) or {})
                                  .get("keywords") or [])
                if not have:
                    return False
            return True

        def best(board, side):
            cand = [(i, f) for i, f in enumerate(board)
                    if eligible(f)
                    and not (self._enemy_target_blocked(f)
                             if side == opp
                             else getattr(f, "untargetable", False))]
            if not cand:
                return []
            return [(side, max(cand, key=lambda x: x[1].atk + x[1].hp)[1])]

        def must_pool():
            # 線AA254：必指限制與 legal mask 對齊——必指者
            # 存在（未被潛行/光紋封鎖）即限制敵方指定只能
            # 選必指者，即使必指者不合本動作 filter（費用等）
            # 亦不得改選其他敵從者（mask 此時無合法敵槽位，
            # 原執行以 eligible 篩 must 後改選他人不一致）。
            # 回傳 (限制清單, 其中合 filter 可選者)。
            _all = [f for f in self.boards[opp]
                    if getattr(f, "hp", 0) > 0
                    and getattr(f, "must_be_targeted", False)
                    and not self._enemy_target_blocked(f)]
            return _all, [f for f in _all if eligible(f)]

        if target == "self":
            if self_follower is not None and (
                    eligible(self_follower)
                    # 線H23：謝幕曲結算時自身已破壞離場，
                    # eligible 的 hp<=0 守衛使複製自身/複製
                    # 入手/回手自身全落空；謝幕曲 self 放行
                    # （其餘 filter 仍由 eligible 把關活者）。
                    or (trigger == "last_words"
                        and getattr(self_follower, "hp", 0) <= 0)):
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
            must_all, must = must_pool()
            got = []
            if 0 <= idx < len(self.boards[opp]):
                f = self.boards[opp][idx]
                ok = eligible(f) and not self._enemy_target_blocked(f) \
                    and (not must_all or f in must)
                if ok:
                    got = [(opp, f)]
            elif not strict:
                got = ([(opp, must[0])] if must else
                       [] if must_all else best(
                           self.boards[opp], opp))
            # Step70 多指定：其餘名額選最佳合法目標（不重複）
            if count > 1 and got:
                pool = [f for f in self.boards[opp]
                        if f is not got[0][1] and eligible(f)
                        and not self._enemy_target_blocked(f)
                        and (not must_all or f in must)]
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
            # 線H10：出牌明確索引（敵 t=2..6/我 t=8..12）
            # 優先，原忽略索引一律啟發式選最佳敵方，
            # mask 開放的我方槽位執行卻作用於敵方。
            got = []
            _oi = chosen_opp if isinstance(chosen_opp, int) \
                and chosen_opp >= 0 else (
                    t_idx - 2 if 2 <= t_idx <= 6 else -1)
            _mi = chosen_my if isinstance(chosen_my, int) \
                and chosen_my >= 0 else (
                    t_idx - 8 if 8 <= t_idx <= 12 else -1)
            if 0 <= _oi < len(self.boards[opp]):
                _f = self.boards[opp][_oi]
                _must_all, _must = must_pool()
                if eligible(_f) and not \
                        self._enemy_target_blocked(_f) and (
                        not _must_all or _f in _must):
                    got = [(opp, _f)]
                else:
                    return []
            elif 0 <= _mi < len(self.boards[p]):
                _f = self.boards[p][_mi]
                if eligible(_f) and not getattr(
                        _f, "untargetable", False):
                    got = [(p, _f)]
                else:
                    return []
            if not got:
                # 無明確索引（非出牌觸發）：最佳敵方、
                # 次弱我方近似。線AA254：必指者存在時
                # 啟發式亦只能選必指者（原 best 忽略必指，
                # 會改選大怪）；必指不合 filter 時敵方無
                # 合法指定，落到下方我方近似。
                _must_all, _must = must_pool()
                got = ([(opp, _must[0])] if _must else
                       [] if _must_all else best(
                           self.boards[opp], opp))
            if got:
                if count > 1:
                    # Step193：多指定後續名額與首名額同封鎖
                    # （潛行/光紋/無法指定、必指優先），原只
                    # 擋 untargetable，潛行者可被指定。
                    _must_all, _must = must_pool()
                    pool = [f for f in self.boards[opp]
                            if f is not got[0][1] and eligible(f)
                            and not self._enemy_target_blocked(f)
                            and (not _must_all or f in _must)]
                    pool.sort(key=lambda f: f.atk + f.hp,
                              reverse=True)
                    got += [(opp, f) for f in pool[:count - 1]]
                    if len(got) < count:
                        # 線C6：敵方不足名額補我方最弱者
                        own = [f for f in self.boards[p]
                               if eligible(f)
                               and not getattr(
                                   f, "untargetable", False)]
                        own.sort(key=lambda f: f.atk + f.hp)
                        got += [(p, f) for f in
                                own[:count - len(got)]]
                return got
            cand = [f for f in self.boards[p]
                    if eligible(f)
                    and not getattr(f, "untargetable", False)]
            if cand:
                return [(p, min(cand, key=lambda f: f.atk + f.hp))]
            return []
        # --- Step102A：戰場卡片指定（含護符）---
        if target in ("chosen_opp_card", "chosen_my_card",
                      "chosen_any_card"):
            # 合併實體索引：某方戰場實體（從者＋護符）依
            # _board_entities 順序編號 0..4，對應出牌指定槽位
            # t=2..6（敵方）/ t=8..12（我方）；不動 ACTION_SIZE。
            # 執行中卡片自身（10663210 入場曲時自身已在場上為
            # 護符）依「其他卡片」以身分排除。護符實體僅破壞/
            # 放逐動作分派處理（見本函式 docstring），其餘動作
            # 在此直接略過護符實體，不回傳。
            _can_amulet = act.get("action_type") in (
                "destroy_follower", "destroy_opp_follower",
                "banish_follower", "bounce_follower",
                "transform_follower")  # 線C5/AE254 護符變身

            def _is_self(kind, obj):
                if kind == "follower":
                    return self_follower is not None \
                        and obj is self_follower
                return executing_card is not None \
                    and (obj.get("card") or {}) is executing_card

            def _ent_eligible(kind, obj):
                if _is_self(kind, obj):
                    return False
                if kind == "follower":
                    # Step111B：敵方從者另擋潛行／光紋（以所屬
                    # 戰場判定敵我；護符分支不動）。
                    return eligible(obj) and not (
                        self._enemy_target_blocked(obj)
                        if obj in self.boards[opp]
                        else getattr(obj, "untargetable", False))
                if not _can_amulet:
                    return False
                return self._amulet_eligible(
                    act, obj, executing_card=executing_card,
                    self_follower=self_follower)

            def _must_followers(side):
                # Step111B：現行僅以 opp 呼叫；若日後以我方呼叫，
                # 須改為僅擋 untargetable（潛行／光紋只擋敵方）。
                # 線AA254：限制清單不以 eligible 篩（與 mask
                # 對齊，必指不合 filter 時其餘敵實體仍不可選）；
                # 可選子集由呼叫端以 eligible 再篩。
                return [f for f in self.boards[side]
                        if getattr(f, "hp", 0) > 0
                        and getattr(f, "must_be_targeted", False)
                        and not self._enemy_target_blocked(f)
                        and not _is_self("follower", f)]

            def _value(kind, obj):
                # 啟發式價值代理：從者 攻+血；護符 印刷費用。
                if kind == "follower":
                    return obj.atk + obj.hp
                try:
                    return int((obj.get("card") or {}).get(
                        "cost", 0) or 0)
                except (TypeError, ValueError):
                    return 0

            def _best_entity(side):
                ents = [(k, o) for k, o in self._board_entities(side)
                        if _ent_eligible(k, o)]
                if not ents:
                    return None
                foll = [(k, o) for k, o in ents if k == "follower"]
                pick = max(foll, key=lambda x: _value(*x)) \
                    if foll else max(ents, key=lambda x: _value(*x))
                return (side, pick[1])

            def _weakest_entity(side):
                ents = [(k, o) for k, o in self._board_entities(side)
                        if _ent_eligible(k, o)]
                if not ents:
                    return None
                foll = [(k, o) for k, o in ents if k == "follower"]
                pick = min(foll, key=lambda x: _value(*x)) \
                    if foll else min(ents, key=lambda x: _value(*x))
                return (side, pick[1])

            def _fill_count(got):
                # Step155：多指定（target_count>1）補足名額。
                # chosen_any_card 可跨雙方戰場（古老天書消滅3張
                # 其他卡片）；啟發式敵方依價值遞減、我方依價值
                # 遞增（犧牲最弱者），不重複、不含已選者。
                if count <= 1 or not got:
                    return got
                sides = (opp, p) if target == "chosen_any_card" \
                    else (got[0][0],)
                pool = []
                _must_all = _must_followers(opp)
                for side in sides:
                    ents = [(k, o) for k, o in
                            self._board_entities(side)
                            if all(o is not g[1] for g in got)
                            and _ent_eligible(k, o)
                            # 線AA254：補名額同受必指限制
                            # （原 _fill_count 未查必指，多指定
                            # 第二名額可改選其他敵實體/護符）
                            and (side != opp or not _must_all
                                 or (k == "follower"
                                     and o in _must_all))]
                    ents.sort(key=lambda x: _value(*x),
                              reverse=(side == opp))
                    pool += [(side, o) for _, o in ents]
                # Step360 多指定信仰補位（Nai 核准，修 sim
                # 代打玩家選擇）：信仰差 1 達門檻、且自己
                # 護符被破壞可加信仰（莉安托絲門檻10）時，
                # 補位名額優先排 1 張最便宜自己護符（僅
                # 需要的張數，不無條件拆）。已選含自己護符、
                # 必指限制擋護符、非破壞動作皆不觸發。
                _faith_need = 0
                if act.get("action_type") in (
                        "destroy_follower",
                        "destroy_opp_follower") and not _must_all:
                    _src = [e.get("faith_source_id")
                            for e in getattr(
                                self, "emblems", [[], []])[p]
                            if e.get("is_faith")]
                    _thr = {10664120: 10}
                    _fc_now = int(getattr(
                        self, "faith_count", [0, 0])[p] or 0)
                    if any(_fc_now == _thr.get(_i, -1) - 1
                           for _i in _src):
                        _got_amu = any(
                            _s == p and any(
                                _o is _e for _k, _e in
                                self._board_entities(p)
                                if _k == "amulet")
                            for _s, _o in got)
                        _faith_need = 0 if _got_amu else 1
                if _faith_need:
                    _own = [(p, o) for _s, o in pool
                            if _s == p and any(
                                o is _e for _k, _e in
                                self._board_entities(p)
                                if _k == "amulet")]
                    if _own:
                        _pick = min(
                            _own, key=lambda x: _value(
                                "amulet", x[1]))
                        pool = [_pick] + [
                            x for x in pool if x is not _pick]
                return got + pool[:count - len(got)]

            # 明確索引：出牌時 step() 已由 t_idx 轉出
            # chosen_opp/chosen_my；其餘觸發（超進化等）皆為 -1。
            _side, _idx = None, -1
            if target == "chosen_opp_card":
                _side = opp
                _idx = chosen_opp \
                    if isinstance(chosen_opp, int) and chosen_opp >= 0 \
                    else (t_idx - 2 if 2 <= t_idx <= 6 else -1)
            elif target == "chosen_my_card":
                _side = p
                _idx = chosen_my \
                    if isinstance(chosen_my, int) and chosen_my >= 0 \
                    else (t_idx - 8 if 8 <= t_idx <= 12 else -1)
            else:  # chosen_any_card
                if isinstance(chosen_opp, int) and chosen_opp >= 0:
                    _side, _idx = opp, chosen_opp
                elif isinstance(chosen_my, int) and chosen_my >= 0:
                    _side, _idx = p, chosen_my
                elif 2 <= t_idx <= 6:
                    _side, _idx = opp, t_idx - 2
                elif 8 <= t_idx <= 12:
                    _side, _idx = p, t_idx - 8
            got = []
            _in_range = False
            if _side is not None and 0 <= _idx:
                _ents = self._board_entities(_side)
                if _idx < len(_ents):
                    _in_range = True
                    _kind, _obj = _ents[_idx]
                    # must_be_targeted 僅約束敵方從者（既有語意）：
                    # 有必指從者時，其餘實體（含護符）皆不可選。
                    _must = _must_followers(_side) \
                        if _side == opp else []
                    if _ent_eligible(_kind, _obj) and (
                            not _must or (_kind == "follower"
                                         and _obj in _must)):
                        got = [(_side, _obj)]
            if got:
                # Step70/155 多指定：其餘名額補足不重複
                # （chosen_any_card 跨雙方，見 _fill_count）。
                return _fill_count(got)
            if _in_range:
                # 明確索引指向不合過濾的實體：回空，不改選他人
                # （Step26B 語意，與 chosen_*_follower 同例）。
                return []
            if not strict:
                # 無明確索引（超進化/進化/回合觸發等無目標槽位
                # 的動作）：啟發式決定。獎勵分支（同 trigger 有
                # target_is_my_amulet 且獎勵為全敵傷害）僅在明顯
                # 划算時選自己護符——獎勵可擊破 >=2 名敵方從者時
                # 犧牲最便宜的自己護符；其餘情況沿用既有「最佳
                # 敵方、次弱我方」啟發式，保守不誤發獎勵。
                if target == "chosen_any_card":
                    _dmg = self._my_amulet_reward_dmg(
                        executing_card, trigger)
                    if _dmg > 0:
                        _kills = sum(
                            1 for f in self.boards[opp]
                            if f.hp > 0 and f.hp <= _dmg)
                        if _kills >= 2:
                            _own_amus = [
                                o for k, o in self._board_entities(p)
                                if k == "amulet"
                                and _ent_eligible(k, o)]
                            if _own_amus:
                                return _fill_count([(p, min(
                                    _own_amus,
                                    key=lambda o: _value("amulet", o)))])
                if target in ("chosen_opp_card", "chosen_any_card"):
                    _must_all = _must_followers(opp)
                    _must = [f for f in _must_all
                             if _ent_eligible("follower", f)]
                    if _must:
                        return _fill_count([(opp, _must[0])])
                    if not _must_all:
                        _best = _best_entity(opp)
                        if _best is not None:
                            return _fill_count([_best])
                if target in ("chosen_my_card", "chosen_any_card"):
                    _weak = _weakest_entity(p)
                    if _weak is not None:
                        return _fill_count([_weak])
            return []
        # --- Step87 新目標 ---
        if target == "entered_follower":
            if context_follower is not None and eligible(context_follower):
                side = p if context_follower in self.boards[p] else opp
                return [(side, context_follower)]
            return []
        if target in ("just_summoned", "just_summoned_all"):
            # Step153：just_summoned_all＝本次結算（同一
            # execute_compiled_branches，含跨分支）全部進場者，
            # 如陶醉的研究者爆能段「召喚的實驗體獲得守護」
            # 涵蓋基礎段先召喚的 2 張；just_summoned 維持
            # 最近一次召喚動作的批次（劍王逐段授予不互染）。
            _pool = (getattr(self, "_summoned_this_resolution",
                             None)
                     if target == "just_summoned_all"
                     else getattr(self, "_last_summoned", []))
            return [(p if f in self.boards[p] else opp, f)
                    for f in (_pool or [])
                    if f.hp > 0 and eligible(f)
                    and (f in self.boards[p] or f in self.boards[opp])]
        if target in ("chosen_other_my_follower",
                      "random_other_my_follower"):
            # 線G9：隨機不受不可指定影響（僅指定排除）
            pool = [f for f in self.boards[p]
                    if f is not self_follower and eligible(f)
                    and (target.startswith("random")
                         or not getattr(f, "untargetable", False))]
            if not pool:
                return []
            if target.startswith("random"):
                return [(p, f) for f in self.rng.sample(
                    pool, min(count, len(pool)))]
            # 線H10：出牌明確索引優先，原忽略索引選最強者
            _mi = chosen_my if isinstance(chosen_my, int) \
                and chosen_my >= 0 else (
                    t_idx - 8 if 8 <= t_idx <= 12 else -1)
            if 0 <= _mi < len(self.boards[p]):
                _f = self.boards[p][_mi]
                if _f not in pool:
                    return []
                pool = [_f] + [f for f in pool if f is not _f]
                return [(p, f) for f in pool[:count]]
            pool.sort(key=lambda f: f.atk + f.hp, reverse=True)
            return [(p, f) for f in pool[:count]]
        if target == "chosen_other_any_follower":
            # 線A12：敵方必指者存在時指定只能選必指者
            # （原忽略 must_be_targeted，可改選大怪）。
            _must_all, _must = must_pool()
            pool = ([(opp, f) for f in self.boards[opp]
                     if eligible(f)
                     and not self._enemy_target_blocked(f)
                     and (not _must_all or f in _must)]
                    + ([] if _must_all else
                       [(p, f) for f in self.boards[p]
                        if f is not self_follower and eligible(f)
                        and not getattr(
                            f, "untargetable", False)]))
            if not pool:
                return []
            # 線H10：出牌明確索引優先
            _oi = chosen_opp if isinstance(chosen_opp, int) \
                and chosen_opp >= 0 else (
                    t_idx - 2 if 2 <= t_idx <= 6 else -1)
            _mi = chosen_my if isinstance(chosen_my, int) \
                and chosen_my >= 0 else (
                    t_idx - 8 if 8 <= t_idx <= 12 else -1)
            _pick = None
            if 0 <= _oi < len(self.boards[opp]):
                _pick = (opp, self.boards[opp][_oi])
            elif 0 <= _mi < len(self.boards[p]):
                _pick = (p, self.boards[p][_mi])
            if _pick is not None:
                if _pick not in pool:
                    return []
                pool = [_pick] + [x for x in pool
                                  if x[1] is not _pick[1]]
                return pool[:count]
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
                      "random_follower", "random_other_any_follower"):
            if target == "random_opp_follower":
                # 線JU255B：exclude_chosen＝隨機未指定者
                # （10901110 邃古的獄卒）。排除實體由呼叫端
                # 以身分傳入（指定者可能已被前段傷害破壞
                # 離場，索引已位移不可再用）；無身分時退回
                # chosen_opp 索引（板面尚未變動的情形）。
                _excl = exclude_follower
                if _excl is None and act.get("exclude_chosen") \
                        and isinstance(chosen_opp, int) \
                        and 0 <= chosen_opp < len(self.boards[opp]):
                    _excl = self.boards[opp][chosen_opp]
                pool = [(opp, f) for f in self.boards[opp]
                        if eligible(f) and f is not _excl]
            elif target == "random_my_follower":
                pool = [(p, f) for f in self.boards[p] if eligible(f)]
                # 10954110 紋章：隨機破壞自己1張謝幕曲「卡片」含
                # 護符（結晶護符等），原池只含從者，護符永遠選
                # 不到。僅 destroy＋last_words 過濾時併入護符
                # 實體（destroy 分派已支援護符 dict，含謝幕曲
                # 觸發）；土之印免疫能力破壞不入池。其他
                # random_my_follower 用法行為不變。
                if (act.get("action_type") in
                        ("destroy_follower", "destroy_opp_follower")
                        and act.get("filter_keyword") == "last_words"):
                    pool += [(p, e) for e in self.amulet_entities[p]
                             if self._card_has_last_words(e.get("card"))
                             and not self._is_earth_sigil_card(
                                 e.get("card"))]
            else:
                # 線C24：隨機其他從者排除自身（原無此 target，
                # compile 句式未解析）
                pool = ([(p, f) for f in self.boards[p]
                         if target != "random_other_any_follower"
                         or f is not self_follower]
                        + [(opp, f) for f in self.boards[opp]])
                pool = [x for x in pool if eligible(x[1])]
            if not pool:
                return []
            return self.rng.sample(pool, min(count, len(pool)))
        if target == "all_opp_followers":
            return [(opp, f) for f in self.boards[opp] if eligible(f)]
        if target == "all_my_followers":
            return [(p, f) for f in self.boards[p] if eligible(f)]
        if target == "leftmost_my_followers":
            # 線JO255：由左數來 target_count 張（場上順序）
            _cnt = int(act.get("target_count") or 1)
            return [(p, f) for f in self.boards[p]
                    if eligible(f)][:_cnt]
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
    def _note_buff_base(card: dict, deck: bool = False):
        """Step194：首次手牌/牌庫增益前記錄原攻防與關鍵字。"""
        key = "_deck_buff_base" if deck else "_buff_base"
        # 線D2：牌庫增益後抽入手再手牌增益，_buff_base 須
        # 沿用牌庫增益前的原始身材，否則回手/洗回只還原
        # 到牌庫增益後、疊加殘留。
        if not deck and "_buff_base" not in card \
                and "_deck_buff_base" in card:
            _db = card["_deck_buff_base"]
            card["_buff_base"] = {
                **_db, "keywords": list(_db["keywords"]),
                "v2_keywords": list(_db["v2_keywords"])}
            return
        if key not in card and "_buff_base" not in card:
            card[key] = {
                "atk": int(card.get("atk", 0) or 0),
                "hp": int(card.get("hp", 0) or 0),
                "keywords": list(card.get("keywords") or []),
                "v2_keywords": list(
                    (card.get("effects_v2") or {}).get(
                        "keywords") or []),
            }

    @staticmethod
    def _reset_cost_mods(card: dict,
                         keep_fused: bool = False) -> dict:
        """區域變更重置費用修正（Step26B）：減費綁手牌實例，
        抽牌/檢索進手、回手、複製進手、洗回牌庫時清除
        permanent/temp/pending，避免打出後消耗的減費被
        複製/回手卡繼承、或洗回後重抽仍帶舊減費。無修正
        時回原物件（身分不變，舊行為）；有修正時複製，
        不污染 clone/牌庫共用的 dict。"""
        # Step194：手牌增益/授予關鍵字綁手牌實例，區域變更
        # （回手/洗回/複製/進已破壞池）還原原攻防與關鍵字，
        # 不可回手再增益無限疊加。牌庫增益（_deck_buff_base）
        # 抽牌進手不還原，僅回手/洗回時由呼叫端標記還原。
        _base = card.get("_buff_base")
        if _base is not None or card.pop(
                "_restore_buff_base", False):
            card = dict(card)
            _base = _base or card.get("_deck_buff_base")
            if _base:
                card["atk"] = _base["atk"]
                card["hp"] = _base["hp"]
                card["keywords"] = list(_base["keywords"])
                _v2 = dict(card.get("effects_v2") or {})
                _v2["keywords"] = list(_base["v2_keywords"])
                card["effects_v2"] = _v2
            card.pop("_restore_buff_base", None)
            card.pop("_buff_base", None)
            card.pop("_deck_buff_base", None)
        keys = ("cost_reduction", "cost_reduction_temp",
                "cost_reduction_next_pending",
                "cost_reduction_opp_temp",
                # Step142：增幅計數綁手牌實例，區域變更清除
                "spellboost_count",
                # 線A：爆能段數綁本次打出，區域變更清除
                "_enhance_tier", "_paid_play_cost",
                # Step203：手牌觸發 set_cost 覆寫
                "_set_cost", "_set_cost_temp",
                # Step207：融合計數綁手牌實例，區域變更清除
                # （回手/洗回/複製/進已破壞池），無素材重打
                # 不得免素材再觸發 fused_count 條件。手牌拉怪
                # （summon_from_deck source=hand）以 keep_fused
                # 保留手牌中已融合狀態。
                *(() if keep_fused else (
                    "fused_count", "fused_cost_sum",
                    "fused_kinds")))
        if not any(k in card for k in keys):
            return card
        card = dict(card)
        for k in keys:
            card.pop(k, None)
        # Step99B：複製同時複製 fused_kinds 列表，否則新舊 dict
        # 共用同一列表（見 _note_fused_kind 註解）。
        if isinstance(card.get("fused_kinds"), list):
            card["fused_kinds"] = list(card["fused_kinds"])
        return card

    def _board_slots_used(self, side: int) -> int:
        # Step74（Gemini P2）：一般/倒數護符佔場上格
        # （amulet_entities 實體），紋章不佔格、土之印
        # 維持計數近似不佔格（文件化 approx）。
        return len(self.boards[side]) + len(
            getattr(self, "amulet_entities", [[], []])[side])

    def _board_full(self, side: int) -> bool:
        return self._board_slots_used(side) >= MAX_BOARD

    def _board_entities(self, side: int) -> list:
        """Step102A：某方戰場全部可指定實體（合併實體索引）。

        回傳 [(kind, obj)]，kind 為 "follower"（boards 實例）或
        "amulet"（amulet_entities dict {"card", "countdown"}），
        順序固定：從者 board 序在前、護符 amulet_entities 序在
        後。土之印只計 earth_sigils、不在 amulet_entities 內，
        紋章不佔格，故長度恆 <= MAX_BOARD=5（_board_slots_used
        同一不變量），與既有出牌指定槽位數（每方 5 格：敵方
        t=2..6、我方 t=8..12）一致；防禦性截斷至 5 格。
        """
        self._ensure_state()
        out = [("follower", f) for f in self.boards[side]]
        out += [("amulet", e) for e in getattr(
            self, "amulet_entities", [[], []])[side]]
        return out[:MAX_BOARD]

    @staticmethod
    def _is_amulet_target(obj) -> bool:
        """Step102A：_resolve_targets 回傳的目標是否為護符實體。

        從者為 Follower 實例、護符實體為含 "card" 的 dict，
        以此區分（destroy/banish 分派用）。
        """
        return isinstance(obj, dict) and "card" in obj

    def _amulet_eligible(self, act: dict, entity: dict,
                         executing_card=None,
                         self_follower=None) -> bool:
        """Step102A：護符實體是否符合指定動作的過濾（對照
        _resolve_targets 內 eligible() 的從者版）。

        護符無攻/血（stat 過濾視為 0/0）、永不為進化狀態、
        無生命值故不屬「已受傷」；費用/名稱/特徵/關鍵字/
        職業過濾與從者同義；untargetable 取卡片或 effects_v2
        旗標。filter_other 以執行中卡片身分排除自身（10663210
        「其他卡片」：入場曲時自身已在場上為護符）。
        """
        card = (entity or {}).get("card") or {}
        if act.get("filter_other") and executing_card is not None \
                and card is executing_card:
            return False
        try:
            cost = int(card.get("cost", 0) or 0)
        except (TypeError, ValueError):
            cost = 0
        if not self._cost_filter_ok(act, cost):
            return False
        for key, val, is_min in (
                ("filter_atk_min", 0, True),
                ("filter_atk_max", 0, False),
                ("filter_hp_min", 0, True),
                ("filter_hp_max", 0, False)):
            bound = _filter_int(act.get(key))
            if bound >= 0 and (val < bound if is_min else val > bound):
                return False
        want = _filter_int(act.get("filter_class_id"))
        if want >= 0:
            have = card.get("class_id", card.get(
                "clan", card.get("class", card.get("raw_class"))))
            try:
                if int(have) != want:
                    return False
            except (TypeError, ValueError):
                return False
        if act.get("filter_name") and act["filter_name"] not in str(
                card.get("name", "")):
            return False
        if act.get("filter_trait") and not self._trait_ok(
                card, act["filter_trait"]):
            return False
        if act.get("filter_exclude_trait") and self._trait_ok(
                card, act["filter_exclude_trait"]):
            return False
        fe = _filter_int(act.get("filter_evolved"))
        if fe >= 0 and bool(fe):
            return False
        if act.get("filter_damaged"):
            return False
        fk = act.get("filter_keyword")
        if fk and fk not in (card.get("keywords") or []):
            return False
        v2 = card.get("effects_v2") or {}
        if card.get("untargetable") or v2.get("untargetable"):
            return False
        return True

    def _destroy_amulet_entity(self, side: int, entity: dict) -> bool:
        """Step102A：破壞指定的單一護符實體（destroy_follower
        收到 chosen_*_card 護符目標時的分派路徑）。

        移出 amulet_entities、護符數 -1、進墓地、觸發謝幕曲、
        再分派 ally_amulet_destroyed（與 destroy_amulet 動作的
        實體破壞路徑同義；土之印/未知計數不在此處理）。
        找不到實體回 False。旗標 _last_target_is_my_amulet
        由呼叫端（destroy 動作）在 cleanup 後設定，不在此設。
        """
        self._ensure_state()
        entities = getattr(self, "amulet_entities", [[], []])[side]
        for _i, _e in enumerate(entities):
            if _e is entity:
                del entities[_i]
                break
        else:
            return False
        self.amulet_count[side] = max(0, self.amulet_count[side] - 1)
        # Step195：護符破壞進已被破壞區，不進墓地
        self._note_destroyed_card(side, entity["card"])
        for _i, _c in enumerate(self.pending_act[side]):
            if _c is entity["card"]:
                del self.pending_act[side][_i]
                break
        # Step136：證據護符被破壞，證據數依剩餘實體歸零/
        # 同步（破壞非消失，不觸發 banished 分支）。
        if self._is_evidence_card(entity["card"]):
            self._sync_evidence_count(side, force=True)
        if self._is_earth_sigil_card(entity["card"]):
            self._sync_earth_sigils(side, force=True)
        self.execute_compiled_branches(
            entity["card"], trigger="last_words", owner=side)
        self._fire_left_field(side, entity["card"])
        self._fire_board_triggers(
            side, "ally_amulet_destroyed",
            context_card=entity["card"])
        self._fire_board_triggers(
            1 - side, "opp_amulet_destroyed",
            context_card=entity["card"])
        return True

    def _my_amulet_reward_dmg(self, executing_card, trigger) -> int:
        """Step102A：同 trigger 內 target_is_my_amulet 獎勵分支的
        全敵傷害值（僅 dmg_all_opp，如 10664110 的 3 點）。

        供 chosen_any_card 無明確索引時的啟發式使用：獎勵為
        回復 PP / 打臉等無簡單可比價值者回 0，不納入啟發式。
        無此類分支回 0。
        """
        if not isinstance(executing_card, dict) or not trigger:
            return 0
        v2 = executing_card.get("effects_v2") or {}
        for br in v2.get("branches", []):
            if br.get("trigger") != trigger:
                continue
            if br.get("condition_type") != "target_is_my_amulet":
                continue
            for a in br.get("actions", []):
                if a.get("action_type") == "dmg_all_opp":
                    try:
                        return max(0, int(a.get("value", 0) or 0))
                    except (TypeError, ValueError):
                        return 0
        return 0

    def _stamp_skybound(self, card: dict, side: int) -> dict:
        # 奧義戳記：只記進手時進化次數（在手期間進化
        # 才計入，進手前進化不計）；回合數於讀取時取
        # 當下值。複製 dict 避免污染牌組模板/同名副本。
        stamped = dict(card)
        # Step99B：複製同時複製 fused_kinds 列表，否則新舊 dict
        # 共用同一列表（見 _note_fused_kind 註解）。
        if isinstance(stamped.get("fused_kinds"), list):
            stamped["fused_kinds"] = list(stamped["fused_kinds"])
        # 線E10：keywords/effects 巢狀亦獨立，複製入手後
        # 授予關鍵字不污染來源卡/同名副本。
        if isinstance(stamped.get("keywords"), list):
            stamped["keywords"] = list(stamped["keywords"])
        if isinstance(stamped.get("effects"), dict):
            stamped["effects"] = dict(stamped["effects"])
        if isinstance(stamped.get("effects_v2"), dict):
            _v2 = dict(stamped["effects_v2"])
            if isinstance(_v2.get("keywords"), list):
                _v2["keywords"] = list(_v2["keywords"])
            stamped["effects_v2"] = _v2
        stamped["_skybound_base"] = int(
            getattr(self, "evolve_count", [0, 0])[side])
        stamped.pop("_skybound_frozen", None)
        return stamped

    def _fresh_hand_copy(self, card: dict, side: int) -> dict:
        # 線B226：複製入手是新實例，不得沿用來源
        # _instance_uid——否則同手牌原卡與複本（或多複本）
        # 在手牌觸發快照去重下只觸發一張，once/seq 狀態
        # 亦互染。真卡移動（抽牌/檢索/回手/墓地回收）
        # 不走此路徑，實例身分保留。
        copied = self._restore_alt_form(self._stamp_skybound(
            self._reset_cost_mods(
                self._copy_card_dict(card)), side))
        copied.pop("_instance_uid", None)
        return copied

    def _draw_cards(self, player: int, n: int):
        # Step99E：回傳本次實際抽到的卡 dict list（手牌滿/牌庫
        # 空時未抽到的不計），並登記 _last_drawn（供
        # draw_then_summon_drawn 判定剛抽到的卡；每次呼叫先
        # 清空再計，與 _last_added_hand 同一生命週期模式）。
        # 巢狀抽牌（card_drawn 觸發內再抽牌）會覆寫 _last_drawn，
        # 故動作端應以本函式回傳值為準，不讀 _last_drawn。
        self._ensure_state()
        drawn = []
        self._last_drawn = []
        for _ in range(max(0, n)):
            # Step225：巢狀觸發已抽乾敗北/致死時停止後續
            # 抽牌結算（Step210/211 抽乾立即停止定版延伸
            # 至批內；原續抽並重複觸發 card_drawn）。
            if getattr(self, "_deck_out", None) is not None \
                    or self.hp[0] <= 0 or self.hp[1] <= 0:
                break
            if not self.decks[player]:
                # Step111E：任何抽牌時點牌庫已空皆立即敗北
                # （官方用語集：デッキが0枚のときにカードを引くと
                # バトルに敗北します；回合中效果抽牌同然）。
                # 勝利卡例外牌池內無觸發源（REPORT_E.md W7），
                # 10304110 入池時此處須先檢查勝利卡旗標。
                self.hp[player] = 0
                if getattr(self, "_first_lethal", None) is None:
                    self._first_lethal = player
                self._deck_out = player
                return drawn
            if len(self.hands[player]) >= MAX_HAND:
                # Step196 Nai 定版：燒牌進獨立燒牌區
                # （burned_cards），不進墓地、也不進
                # 已被破壞區；不計影子、不觸發 card_drawn，
                # 亡者召還/已破壞複製皆拉不到。
                _burned = self._reset_cost_mods(
                    self._copy_card_dict(
                        self.decks[player].pop()))
                self.burned_cards[player].append(_burned)
                # 線AB254：燒牌仍是「抽到」——貪婪/本回合
                # 抽牌張數含手牌上限破壞者（官方貪婪定義
                # 含滿手破壞）；card_drawn 觸發維持不發
                # （Step196 定版）。
                self.drawn_this_turn[player] += 1
                continue
            if self.decks[player] and len(self.hands[player]) < MAX_HAND:
                _nc = self._stamp_skybound(
                    self._reset_cost_mods(self._copy_card_dict(
                        self.decks[player].pop())),
                    player)
                self.hands[player].append(_nc)
                self.drawn_this_turn[player] += 1
                # 線JQ255：最近抽牌印刷費用（霧卷花紋章奇偶）
                if not hasattr(self, "last_drawn_cost"):
                    self.last_drawn_cost = [0, 0]
                try:
                    self.last_drawn_cost[player] = int(
                        _nc.get("cost", 0) or 0)
                except (TypeError, ValueError):
                    self.last_drawn_cost[player] = 0
                # 線JQ255：抽到此卡時手牌觸發（迅悍的武鬥家）
                if any(br.get("trigger") == "hand_drawn"
                       for br in (_nc.get("effects_v2") or {})
                       .get("branches", [])):
                    self.execute_compiled_branches(
                        _nc, trigger="hand_drawn", owner=player)
                drawn.append(_nc)
                self._last_drawn.append(_nc)
                self._fire_card_drawn(player)
        return drawn

    def _fire_card_drawn(self, player):
        """Step70 抽牌時觸發（深度守衛防連鎖）。"""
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
            # Step211：入口快照三類來源——結算中新獲得的
            # 紋章/護符不接收同一次抽牌事件；結算中已離場
            # 的從者/護符/紋章不幽靈觸發（同 Step209 定版）。
            _snap_f = list(self.boards[player])
            _snap_a = list(self.amulet_entities[player])
            _snap_e = list(self.emblems[player])
            self._trigger_depth += 1
            try:
                for f in _snap_f:
                    if f.hp > 0 and f in self.boards[player]:
                        self.execute_compiled_branches(
                            f.card_data, trigger="card_drawn",
                            owner=player, self_follower=f)
                for entity in _snap_a:
                    if any(e is entity for e in
                           self.amulet_entities[player]):
                        self.execute_compiled_branches(
                            entity["card"], trigger="card_drawn",
                            owner=player)
                for emblem in _snap_e:
                    if any(e is emblem
                           for e in self.emblems[player]):
                        self.execute_compiled_branches(
                            emblem, trigger="card_drawn", owner=player)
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
                # 線M254：具名 token 身分（tribes/class）隨模板
                # 攜帶，變身/召喚/回手不靠卡名子字串判定特徵；
                # 線BH255：tribes=[]（明示無特徵）亦須保留，
                # 與缺欄位（未知）區分，故用 is not None。
                if hit.get("tribes") is not None:
                    tpl["tribes"] = list(hit["tribes"])
                if hit.get("class_id") is not None:
                    tpl["class_id"] = int(hit["class_id"])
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
            # 線M254+BH255：同上，tribes=[] 保留、class 攜帶
            if hit.get("tribes") is not None:
                tpl["tribes"] = list(hit["tribes"])
            if hit.get("class_id") is not None:
                tpl["class_id"] = int(hit["class_id"])
            if hit.get("effects_v2"):
                tpl["effects_v2"] = hit["effects_v2"]
        return tpl

    def _generated_card(self, act, source_card=None) -> dict:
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
        # 線O254：明示 filter_type 為法術/護符（隨機池生成）
        # 時身分以明示為準——體值歸零，且 compile 嵌入的
        # hp_value / token 表從者身材不得把法術翻成從者
        # （原隨機法術帶 1/1、嵌 hp 時甚至變 follower 進場）。
        _explicit_nonfollower = act.get("filter_type") in (
            "spell", "amulet", "countdown_amulet")
        if _explicit_nonfollower:
            atk, hp = 0, 0
        embedded_hp = int(act.get("hp_value", 0) or 0)
        if embedded_hp > 0 and not _explicit_nonfollower:
            atk = max(0, int(act.get("secondary_value", 0) or 0))
            hp, ftype = embedded_hp, "follower"
            # 線J254：嵌入身材（secondary/hp_value）時仍查
            # token 表印刷費用——原跳過查表落入 1 費佔位，
            # 絢爛的創造物（印刷 3 費）生成入手變 1 費。
            _hit = lookup_token(act.get("token_name"))
            if _hit:
                keywords = list(_hit.get("keywords") or [])
                if cost < 0 and _hit.get("cost") is not None:
                    cost = int(_hit["cost"])
        elif not _explicit_nonfollower:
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
        # 線M254+BH255+CP255：生成卡攜帶 token 身分
        # （融合素材特徵/職業），tribes=[] 明示無特徵亦
        # 保留；明示法術/護符不套從者 token 身分/effects
        # （線O254/CP255 ftype 守衛同義）。
        if hit and hit.get("tribes") is not None and \
                not _explicit_nonfollower:
            generated["tribes"] = list(hit["tribes"])
        if hit and hit.get("class_id") is not None and \
                not _explicit_nonfollower:
            generated["class_id"] = int(hit["class_id"])
        if hit and hit.get("effects_v2") and \
                not _explicit_nonfollower:
            generated["effects_v2"] = hit["effects_v2"]
            for token_kw in hit.get("keywords") or []:
                if token_kw not in generated["keywords"]:
                    generated["keywords"].append(token_kw)
        # 線C253 通用具名生成卡身分（天劍的深淵實例）：
        # 覆寫條目 effects 不含 type/cost，舊版查不到 token
        # 表就落入 1費1/1 從者佔位（法術被當從者進場）。
        # 通用修法：條目帶結構化 identity 時以 identity+
        # effects 為準；無 identity 但動作明示 filter_type
        # 時至少套用覆寫 effects（天晶/天書的深淵原為空效
        # 果法術），法術/護符攻血歸零。兩者皆無不臆測身分，
        # 維持佔位並標 generated_identity_unknown 供稽核。
        # 特例（召喚真理/神域的物證）與同名自複製在下方，
        # 優先序高於本段，不受影響。
        _gname = act.get("token_name")
        _entry = find_override_by_name(_gname) if _gname else None
        _identity = (_entry or {}).get("identity")
        _explicit_type = act.get("filter_type") in (
            "follower", "spell", "amulet", "countdown_amulet")
        if _entry and _entry.get("mode", "replace") == "replace" \
                and (_identity or _explicit_type):
            _fx = apply_override({}, _entry)
            generated["effects_v2"] = _fx
            generated["keywords"] = list(_fx.get("keywords") or [])
            if act.get("keyword") and \
                    act["keyword"] not in generated["keywords"]:
                generated["keywords"].append(act["keyword"])
            generated["target"] = _fx.get("target_mode", "none")
            if _fx.get("countdown") is not None:
                generated["countdown"] = _fx["countdown"]
            if _identity:
                generated["type"] = _identity["type"]
                if _identity.get("cost") is not None:
                    generated["cost"] = int(_identity["cost"])
                _is_follower = _identity["type"] == "follower"
                generated["atk"] = int(
                    _identity.get("atk", 1 if _is_follower else 0))
                generated["hp"] = int(
                    _identity.get("hp", 1 if _is_follower else 0))
                if _identity.get("tribes") is not None:
                    generated["tribes"] = list(_identity["tribes"])
                if _identity.get("class_id") is not None:
                    generated["class_id"] = int(
                        _identity["class_id"])
                if _entry.get("card_ids"):
                    generated["card_id"] = _entry["card_ids"][0]
            elif act.get("filter_type") in (
                    "spell", "amulet", "countdown_amulet"):
                generated["atk"] = 0
                generated["hp"] = 0
        elif _gname and not hit and not embedded_hp \
                and not _explicit_type \
                and _gname not in ("召喚真理", "神域的物證") \
                and not (source_card
                         and _gname == source_card.get("name")):
            generated["generated_identity_unknown"] = True
        # Step136 具名生成卡身分修正（Nai 截圖指正）：
        # 召喚真理是 2 費法術「召喚1張泥塵巨像（2/2）」，
        # 不是 1 費 1/1 從者（舊版查無 token 表，落入預設
        # 佔位）；神域的物證是 1 費證據護符（tribes 21，
        # 策動 1 抽 1 並消耗 1 證據），加入手牌後打出須
        # 走證據合併。兩者皆不依賴覆寫端 filter 欄位。
        _gname = act.get("token_name")
        # 線D2：同名生成（琳庫露洗10張同名入牌堆、盜匪
        # 謝幕曲加同名入手）複製來源卡身分欄位，cost/
        # class_id/身材/職業種族/效果照原卡，不落入
        # 1費佔位。generated_cost 於本函式尾段以
        # cost_reduction 表達（線J254，保留印刷費用）。
        if source_card and _gname and \
                _gname == source_card.get("name"):
            if source_card.get("alt_form"):
                # 線KK255：替代形態來源（結晶護符/激奏法術）
                # effects 已換替代分支，同名生成不得複製，
                # 否則本體繼承護符謝幕曲召喚自己無限重生。
                # 身分照來源、費用回印刷費、效果以覆寫為準。
                for _k in ("id", "card_id", "class_id",
                           "tribes", "target"):
                    if source_card.get(_k) is not None:
                        generated[_k] = source_card[_k]
                if source_card.get("original_cost") is not None:
                    generated["cost"] = source_card[
                        "original_cost"]
                generated["type"] = "follower"
                _entry = find_override_by_name(_gname)
                if _entry:
                    _fx = apply_override({}, _entry)
                    generated["effects_v2"] = _fx
                    generated["keywords"] = list(
                        _fx.get("keywords") or [])
            else:
                for _k in ("id", "card_id", "cost", "class_id",
                           "atk", "hp", "type", "tribes",
                           "target"):
                    if source_card.get(_k) is not None:
                        generated[_k] = source_card[_k]
                generated["keywords"] = list(
                    source_card.get("keywords") or [])
                _sv2 = source_card.get("effects_v2")
                if _sv2:
                    generated["effects_v2"] = {
                        **_sv2,
                        "keywords": list(
                            _sv2.get("keywords") or []),
                        "branches": list(
                            _sv2.get("branches") or [])}
        if _gname == "召喚真理":
            generated.update({
                "type": "spell", "cost": 2, "atk": 0, "hp": 0,
                "effects_v2": {
                    "target_mode": "none", "keywords": [],
                    "is_earth_sigil": False,
                    "branches": [{
                        "trigger": "fanfare",
                        "condition_type": "none",
                        "actions": [{
                            "action_type": "summon_follower",
                            "token_name": "泥塵巨像",
                            "value": 2, "hp_value": 2,
                            "secondary_value": 1,
                            "side": "my"}]}]}})
        elif _gname == "神域的物證":
            generated.update({
                "type": "amulet", "cost": 1, "atk": 0, "hp": 0,
                "tribes": [21],
                "effects_v2": {
                    "target_mode": "none", "keywords": [],
                    "is_earth_sigil": False,
                    "branches": [{
                        "trigger": "act", "act_cost": 1,
                        "act_repeatable": True,
                        "condition_type": "none",
                        "actions": [
                            {"action_type": "draw", "value": 1},
                            {"action_type": "gain_evidence",
                             "value": -1}]}]}})
        elif _gname == "聽取遺言":
            # 線C254：聽取遺言（11052310）是 1費法術，不是
            # 從者（GameWith stats 1/0/0；repo 本體條目效果
            # 為召喚神域的物證+加1張神域的物證入手）。此前
            # 生成端無 filter_type，落入 1費1/1 從者佔位。
            generated.update({
                "type": "spell", "cost": 1, "atk": 0, "hp": 0,
                "effects_v2": {
                    "target_mode": "none", "keywords": [],
                    "is_earth_sigil": False,
                    "branches": [{
                        "trigger": "fanfare",
                        "condition_type": "none",
                        "actions": [
                            {"action_type": "summon_follower",
                             "filter_type": "amulet",
                             "hp_value": 0, "secondary_value": 1,
                             "side": "my",
                             "token_name": "神域的物證",
                             "value": 0},
                            {"action_type": "add_to_hand",
                             "source": "generated",
                             "token_name": "神域的物證",
                             "value": 1}]}]}})
        elif _gname in ("未來之核", "過往之核"):
            # 線M254：未來/過往之核是 1費創造物護符、無法
            # 使用、被當融合素材時變身留手（official_cht
            # 90071210/20，覆寫條目同）。具名生成（如入場曲
            # 增加『過往之核』到手牌）原落入 1/1 從者佔位，
            # 無 tribes 使其甚至不能融進進攻/堡壘的創造物。
            _core_target = ("進攻的創造物" if _gname == "未來之核"
                            else "堡壘的創造物")
            _core_atk, _core_hp = ((5, 1) if _gname == "未來之核"
                                   else (1, 5))
            generated.update({
                "type": "amulet", "cost": 1, "atk": 0, "hp": 0,
                "tribes": [14], "class_id": 7,
                "effects_v2": {
                    "target_mode": "none", "keywords": [],
                    "is_earth_sigil": False, "unusable": True,
                    "fusion_target": "創造物‧護符卡",
                    "branches": [{
                        "trigger": "hand_fused_as_material",
                        "condition_type": "none",
                        "actions": [{
                            "action_type":
                                "transform_self_in_hand",
                            "token_name": _core_target,
                            "value": _core_atk,
                            "hp_value": _core_hp,
                            "target": "self"}]}]}})
        # 線N254：具名生成護符補本體 effects（策動分支/
        # target_mode/土印旗標），體值歸零；神域的物證已由
        # 上方特例處理。查無本體維持佔位不臆測。
        if ftype in ("amulet", "countdown_amulet") \
                and _gname != "神域的物證":
            _fx = _override_amulet_effects(_gname)
            if _fx is not None:
                generated.update({
                    "type": "amulet", "atk": 0, "hp": 0,
                    "keywords": list(_fx.get("keywords") or []),
                    "effects_v2": _fx})
        elif _gname in ("大地之魔片", "大地の魔片",
                        "Magic Sediment"):
            # 線Y254：大地之魔片是 1 費土之印護符（tribes 8，
            # Step137 官方土之印說明），生成入手後打出須走
            # 土印合併；舊版落入 1費1/1 從者佔位。
            generated.update({
                "type": "amulet", "cost": 1, "atk": 0, "hp": 0,
                "tribes": [8],
                "effects_v2": {
                    "target_mode": "none", "keywords": [],
                    "is_earth_sigil": True, "branches": []}})
        elif _gname in ("理想鄉‧尼坎赫亞", "理想鄉·尼坎赫亞",
                        "理想郷・ニーゲルヘリア"):
            # 線Y254：理想鄉是證據護符（override 11003210
            # reading_notes：消失回復2、策動1抽1證據-1），
            # 生成入手舊版落入 1費1/1 從者佔位。費用未查證
            # 維持佔位 1，不臆測。
            generated.update({
                "type": "amulet", "atk": 0, "hp": 0,
                "tribes": [21],
                "effects_v2": {
                    "target_mode": "none", "keywords": [],
                    "is_earth_sigil": False,
                    "branches": [
                        {"trigger": "banished",
                         "condition_type": "none",
                         "actions": [{
                             "action_type": "heal", "value": 2,
                             "target": "my_leader"}]},
                        {"trigger": "act", "act_cost": 1,
                         "act_repeatable": True,
                         "condition_type": "none",
                         "actions": [
                             {"action_type": "draw", "value": 1},
                             {"action_type": "gain_evidence",
                              "value": -1}]}]}})
        # Step159 同名自複製：add_to_hand/add_to_deck 的
        # token_name 與執行卡同名（如天書的深淵 90064320
        # 「增加1張『天書的深淵』到手牌」）時，複本須帶
        # 本體 effects_v2/target_mode/類型/關鍵字，否則
        # 打出複本是無效果佔位（舊版 branches=[]）。
        if (source_card and _gname
                and _gname == source_card.get("name")
                and (source_card.get("effects_v2") or {})
                .get("branches")):
            generated.update({
                "type": source_card.get("type", generated["type"]),
                "atk": int(source_card.get("atk", 0) or 0),
                "hp": int(source_card.get("hp", 0) or 0),
                "keywords": list(source_card.get("keywords")
                                 or []),
                "effects_v2": copy.deepcopy(
                    source_card["effects_v2"])})
            if source_card.get("tribes"):
                generated["tribes"] = list(source_card["tribes"])
        # 線K254：具名生成護符身分——召喚表四張（海賊旗/
        # 新約黑白/月影指環）入手生成原落 1/1 空效果佔位，
        # 倒數/謝幕曲/關鍵字全遺失；套召喚表身分。通用
        # 護符生成體值歸零、類型正規化，倒數取動作明示值。
        _am = AMULET_SUMMON_MAP.get(_gname or "")
        if _am is not None and not (
                source_card and _gname
                and _gname == source_card.get("name")):
            generated.update({
                "type": "amulet", "atk": 0, "hp": 0,
                "countdown": _am["countdown"],
                "keywords": list(
                    _am["effects_v2"].get("keywords") or []),
                "effects_v2": copy.deepcopy(_am["effects_v2"])})
            generated["effects_v2"]["countdown"] = \
                _am["countdown"]
            if _am.get("cost") is not None and \
                    int(act.get("filter_cost", -1)) < 0:
                generated["cost"] = int(_am["cost"])
            if "light_rune" in generated["keywords"]:
                generated["light_rune"] = True
                generated["effects_v2"]["light_rune"] = True
        elif _gname in ("大地之魔片", "大地の魔片",
                        "Magic Sediment"):
            generated.update({
                "type": "amulet", "atk": 0, "hp": 0,
                "tribes": [8], "is_earth_sigil": True})
            generated["effects_v2"]["is_earth_sigil"] = True
        elif ftype in ("amulet", "countdown_amulet"):
            generated.update({"type": "amulet",
                              "atk": 0, "hp": 0})
            _cd = act.get("countdown")
            if isinstance(_cd, int) and _cd >= 0:
                generated["countdown"] = _cd
                generated["effects_v2"]["countdown"] = _cd
        # 線J254：generated_cost 是有效費用（消費變為 N），
        # 不是印刷費用——原由呼叫端直接覆寫 cost，印刷
        # 費用遺失，原始消費 metric／_follower_cost 全以
        # 減費後費用計（授予天刀印刷 4→2、焚盡之緣
        # 3→1、黃金 loot 1→0）。改保留 cost=印刷費用，
        # 差額走 cost_reduction（_effective_cost 扣減、
        # self_cost 讀有效費用，焚盡之緣防連鎖不變）。
        # generated_cost 高於已知印刷費用時（印刷未知，
        # 如返照紋章生成）維持以 generated_cost 為 cost，
        # 不捏造印刷費用。
        _gen_cost = int(act.get("generated_cost", -1))
        if _gen_cost >= 0:
            _printed = int(generated.get("cost", 0) or 0)
            if _printed > _gen_cost:
                generated["cost_reduction"] = (
                    int(generated.get("cost_reduction", 0) or 0)
                    + _printed - _gen_cost)
            elif _printed < _gen_cost:
                generated["cost"] = _gen_cost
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
            foe = 1 - side
            # 線F12：斬殺威脅守護判定與 legal mask 一致——
            # 潛伏/威壓/不能被攻擊的守護不擋打臉，ignore_ward
            # 攻擊者可穿守護，cannot_attack/hp<=0 不計場攻
            # （原一律 any(ward) 擋、cannot_attack 仍計斬殺）。
            _blocking_ward = any(
                f.ward and f.hp > 0 and not (
                    getattr(f, "cannot_be_attacked", False)
                    or getattr(f, "intimidate", False)
                    or getattr(f, "ambush", False))
                for f in self.boards[foe])
            for f in self.boards[side]:
                _can_face = (f.hp > 0 and f.can_attack
                             and f.can_face and not getattr(
                                 f, "cannot_attack", False))
                score += sign * (0.55 * f.atk + 0.45 * f.hp
                                 + (0.6 if f.ward else 0.0)
                                 + (0.5 if f.bane else 0.0)
                                 + (0.4 if f.drain else 0.0)
                                 + (0.3 if _can_face else 0.0))
                if _can_face and (not _blocking_ward or getattr(
                        f, "ignore_ward", False)):
                    face_atk += f.atk
            # 場攻可斬殺威脅（可合法打臉者合計）
            if face_atk >= self.hp[foe] > 0:
                score += sign * 6.0
            # 線LK255：護符/紋章計值（原不計，白銀巴哈姆特
            # 10804110 模式2/3 與模式1 同分恆取模式1——場上
            # 只有敵護符/紋章時亦不清除；獲得紋章的模式
            # 亦被低估）。倒數越近到期價值越高（謝幕曲將
            # 發）；信仰實體不計紋章值，信仰值另計小額。
            for _ent in self.amulet_entities[side]:
                _cd = _ent.get("countdown")
                score += sign * (0.8 + (0.6 / _cd
                                        if _cd else 0.0))
            for _emb in self.emblems[side]:
                if not _emb.get("is_faith"):
                    score += sign * 0.9
            score += sign * 0.06 * min(
                10, getattr(self, "faith_count", [0, 0])[side])
        for c in self.hands[p]:
            cost = int(c.get("cost", 0))
            score += 1.35 + 0.12 * min(cost, 8)
            score += 0.2 * min(3, int(c.get("cost_reduction", 0))
                               + int(c.get("cost_reduction_temp", 0))
                               + int(c.get("cost_reduction_opp_temp", 0)))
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

    def _pick_choose_branches(self, candidates, card, p, trigger, t_idx,
                              owner, self_follower, chosen_opp, chosen_my,
                              context_follower, context_card=None,
                              fanfare_refire=False,
                              candidate_indices=None, pick=1):
        """choose 分支評估取 max（Step25B，取代固定第一選項）。

        每個選項在 clone 上實際執行後以 _evaluate_state 評分；
        條件不滿足/素材不足/策動 PP 不足的選項不列入；同分取
        先出現者（舊行為）。clone 的 rng 與本體相同，隨機選項
        的評估結果與實際執行一致（determinized）。
        線AO254：choose_pick>1（任選2項）逐項貪婪選取——
        已選選項先在 clone 執行再評下一項，邊際價值正確；
        原 choose-two 被標 partial 整組抑制、效果全失。
        回傳選中 branch id 集合，無可執行選項回空集合。
        """
        # Step74：partial 選項不列入評估（與主迴圈抑制一致，
        # 原選中 partial 後整組失效）
        pairs = [(i, b) for i, b in enumerate(candidates)
                 if not b.get("partial")]
        if not pairs:
            return set()
        pick = max(1, int(pick or 1))
        if len(pairs) <= pick:
            return {id(b) for _i, b in pairs}
        if self._trigger_depth >= 6:
            # 連鎖觸發深度守衛：退回先出現的合法選項——原無條件
            # 取第一選項，首選條件不滿足時主迴圈跳過整組，
            # 其餘合法選項一併失效（線AO254 實測）。
            legal = [b for _i, b in pairs
                     if self._condition_met(
                         b, p, card, self_follower=self_follower)]
            return {id(b) for b in legal[:pick]}
        # 線G13：先烙實例鍵，fake 複本才與本體共用
        # once_per_turn/sequence 鍵（原 fake 自烙新 uid，
        # 護符/紋章已用選項在 clone 誤判可執行）。
        self._card_instance_key(card)
        chosen_pairs = []
        remaining = list(pairs)
        self._trigger_depth += 1
        try:
            while remaining and len(chosen_pairs) < pick:
                best_pair, best_score = None, None
                for _ci, br in remaining:
                    clone = self.clone()

                    def _map_follower(fol):
                        # 線F9：雙方場上皆映射（奪取/敵方持有者）；
                        # 已離場者（謝幕曲 self、交戰後 context）
                        # 以獨立複本傳入，保留 evolved/silenced 等
                        # 身分供 evolved_only/沉默守衛判定——原傳
                        # None 使 clone 與本體判定不一致，選中本體
                        # 會跳過的模式，整組模式全不執行。
                        if fol is None:
                            return None
                        for _side in (0, 1):
                            for i, f in enumerate(self.boards[_side]):
                                if f is fol and i < len(
                                        clone.boards[_side]):
                                    return clone.boards[_side][i]
                        return fol.clone()

                    clone_follower = _map_follower(self_follower)
                    # Step72B：context_follower（攻擊者等）須映射到
                    # clone，否則 choose 評估會改到本體從者。
                    clone_context = _map_follower(context_follower)
                    fake = dict(card)
                    # 線G13：保留原 branch 索引（once_key 含
                    # _br_idx），原 fake 單分支索引恆 0，已用
                    # 選項在 clone 誤判可執行、選中後本體跳過
                    # 整組不執行。已選選項一併置於原索引先執行，
                    # 評估候選的邊際價值（choose_pick>1）。
                    def _orig_idx(pair):
                        return (candidate_indices[pair[0]]
                                if candidate_indices else pair[0])
                    _slots = {}
                    for _pair in chosen_pairs + [(_ci, br)]:
                        _slots[_orig_idx(_pair)] = {
                            **_pair[1], "choose_group": 0}
                    fake["effects_v2"] = {
                        **(card.get("effects_v2") or {}),
                        "branches": [
                            _slots.get(
                                _i, {"trigger": "__none__",
                                     "actions": []})
                            for _i in range(max(_slots) + 1)]}
                    # 線F9：context_card（事件對象）與 fanfare
                    # 重發旗標須一併傳入，否則 event_filter 模式
                    # 在 clone 全被過濾、整組不執行；重發評估亦
                    # 會誤付爆能。
                    executed = clone.execute_compiled_branches(
                        fake, trigger=trigger, t_idx=t_idx, owner=owner,
                        self_follower=clone_follower,
                        chosen_opp=chosen_opp,
                        chosen_my=chosen_my,
                        context_follower=clone_context,
                        context_card=context_card,
                        _fanfare_refire=fanfare_refire)
                    # 已選選項在 clone 亦執行，executed 須超過
                    # 已選數才算候選本身可執行。
                    if executed <= len(chosen_pairs):
                        continue
                    score = clone._evaluate_state(p)
                    if best_score is None or score > best_score + 1e-9:
                        best_pair, best_score = (_ci, br), score
                if best_pair is None:
                    break
                chosen_pairs.append(best_pair)
                remaining = [pr for pr in remaining
                             if pr is not best_pair]
        finally:
            self._trigger_depth -= 1
        return {id(b) for _i, b in chosen_pairs}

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
        if self._normalized_card_type(card) == "follower":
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
               or "_set_cost_temp" in c
               for c in self.hands[side]):
            new_hand = []
            for c in self.hands[side]:
                if int(c.get("cost_reduction_temp", 0)) \
                        or "_set_cost_temp" in c:
                    c = dict(c)
                    c.pop("cost_reduction_temp", None)
                    c.pop("_set_cost_temp", None)  # 線JQ255
                new_hand.append(c)
            self.hands[side] = new_hand

    def _expire_cost_opp_temp(self, side: int):
        """到敵方回合結束為止的費用修正到期（Step99C）：
        只清該側手牌 cost_reduction_opp_temp（持有者回合
        結束到期；施放者回合結束時不清除，見 step 158）。
        dict 複製修改，避免污染 clone 共用的卡片 dict；
        permanent/temp/pending 不動。"""
        if any(int(c.get("cost_reduction_opp_temp", 0))
               for c in self.hands[side]):
            new_hand = []
            for c in self.hands[side]:
                if int(c.get("cost_reduction_opp_temp", 0)):
                    c = dict(c)
                    c.pop("cost_reduction_opp_temp", None)
                new_hand.append(c)
            self.hands[side] = new_hand

    def _expire_hand_temp_keywords(self, ending: int):
        """線C11：手牌暫時關鍵字到期。any=任一回合結束；
        own=持有者回合結束；next=撐過一次持有者回合結束
        後轉 own。只移除授予時新增者（原有關鍵字不登記）。"""
        for side in (0, 1):
            if not any(c.get("_hand_temp_keywords")
                       for c in self.hands[side]):
                continue
            new_hand = []
            for c in self.hands[side]:
                _tmp = list(c.get("_hand_temp_keywords") or [])
                if not _tmp:
                    new_hand.append(c); continue
                c = dict(c)
                _keep = []
                for kw, mode in _tmp:
                    if mode == "next" and side == ending:
                        _keep.append((kw, "own")); continue
                    if mode == "any" or (
                            mode == "own" and side == ending):
                        c["keywords"] = [
                            k for k in (c.get("keywords") or [])
                            if k != kw]
                        _v2 = dict(c.get("effects_v2") or {})
                        _v2["keywords"] = [
                            k for k in (_v2.get("keywords")
                                        or []) if k != kw]
                        c["effects_v2"] = _v2
                    else:
                        _keep.append((kw, mode))
                if _keep:
                    c["_hand_temp_keywords"] = _keep
                else:
                    c.pop("_hand_temp_keywords", None)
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
                 self_follower: Follower | None = None,
                 manual: bool = False) -> int:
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
        executed = 0
        while executed < 10:
            if self_follower is not None and (
                    self_follower.hp <= 0
                    or self_follower not in self.boards[owner]):
                break
            # 線C226：成本只計當下條件滿足分支（同 _engage_legal
            # 線H12）；原彙總全部 act 分支，未滿足分支的證據
            # 消耗使合法策動空轉不扣費不標記、可無限重選。
            # 可重複策動逐輪重評（條件隨消耗轉變）。
            _met = [br for br in act_branches
                    if self._condition_met(
                        br, owner, card,
                        self_follower=self_follower)]
            if not _met:
                break
            act_cost, evidence_cost = self._act_costs(_met)
            act_cost = max(0, act_cost)
            # Step136：證據策動須場上證據護符仍在且證據數足夠
            # 消耗（gain_evidence 負值）；護符已合併消失/破壞
            # 或證據耗盡時不可策動（舊版計數器可扣成負數續抽）。
            if evidence_cost > 0:
                if self._is_evidence_card(card) and not any(
                        e.get("card") is card
                        for e in self.amulet_entities[owner]):
                    break
                if self._metric("evidence_count", owner) \
                        < evidence_cost:
                    break
            if not manual and (act_cost > 0 or executed > 0):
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
            _act_snap = self._hand_snapshot_keys(owner)
            if not self.execute_compiled_branches(
                    card, trigger="act", owner=owner,
                    self_follower=self_follower):
                break
            executed += 1
            # Step87 護符/證據策動事件；線B7：從者策動
            # 不是護符策動，不計 amulet_acted、不發監視
            if self_follower is None and \
                    self._normalized_card_type(card) == "amulet":
                self.amulet_acted_this_turn[owner] += 1
                self._fire_board_triggers(
                    owner, "amulet_act", context_card=card)
                self._fire_hand_triggers(
                    owner, "hand_amulet_act", context_card=card,
                    snapshot_keys=_act_snap)
            if self._is_evidence_card(card):
                self.evidence_acted_this_turn[owner] += 1
                self._fire_board_triggers(
                    owner, "evidence_act", context_card=card)
                self._fire_hand_triggers(
                    owner, "hand_evidence_act", context_card=card,
                    snapshot_keys=_act_snap)
            if manual or not repeatable:
                break
        return executed

    def _damage_leader(self, side, amount, combat=False) -> int:
        """Step72B 統一主戰者傷害並觸發 leader_damaged。

        原版只有 dmg_face action 觸發，戰鬥打臉/舊版直傷/
        超進化打臉皆不觸發。amount<=0 不觸發。
        線AL254：主戰者屏障使下一次傷害變0並失去屏障
        （GameWith 屏障定義含主戰者、不可疊加）；戰鬥0傷
        亦消耗（比照從者屏障），能力0傷不消耗。屏障擋下
        時實傷0、不觸發 leader_damaged。
        """
        self._ensure_state()
        if amount < 0:
            return 0
        if amount == 0 and not combat:
            return 0
        if self.leader_barrier[side]:
            self.leader_barrier[side] = False
            return 0
        if amount == 0:
            return 0
        # 線AW254：主戰者屏障擋下一次傷害實例並消耗
        # （比照從者障壁；傷害歸零故不觸發 leader_damaged）
        self._ensure_state()
        if self.leader_barrier[side]:
            self.leader_barrier[side] = False
            return 0
        self.hp[side] -= amount
        if self.hp[side] <= 0:
            # Step111E：記錄本 step 首次致死方（只記第一次；
            # 後續傷害／回復皆不改寫，終局由 step() 末尾依此判定）。
            if getattr(self, "_first_lethal", None) is None:
                self._first_lethal = side
            return amount  # Step74：斬殺不觸發回血翻盤
        if self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                # 線B36：結算中離場/死亡監視者不幽靈觸發
                # （比照 _fire_board_triggers 線D6；原只看
                # 快照，前一監視者回手/破壞後者後仍發動，
                # 護符/紋章亦同）。
                for f in list(self.boards[side]):
                    if f.hp > 0 and f in self.boards[side]:
                        self.execute_compiled_branches(
                            f.card_data, trigger="leader_damaged",
                            owner=side, self_follower=f)
                # 護符/紋章的 leader_damaged 常駐效果（Step74）
                self._ensure_state()
                for entity in list(self.amulet_entities[side]):
                    if any(e is entity
                           for e in self.amulet_entities[side]):
                        self.execute_compiled_branches(
                            entity["card"], trigger="leader_damaged",
                            owner=side)
                for emblem in list(self.emblems[side]):
                    if any(e is emblem for e in self.emblems[side]):
                        self.execute_compiled_branches(
                            emblem, trigger="leader_damaged",
                            owner=side)
            finally:
                self._trigger_depth -= 1
        return amount

    def _heal_leader(self, side, amount) -> int:
        """Step169 統一主戰者回復並觸發 leader_healed。

        「當自己的主戰者回復生命值時」涵蓋一切回復來源；
        舊版只有 heal target=my_leader 與信仰分配分派，
        heal opp/both、戰鬥吸血、舊版 effects heal 皆漏。
        上限截斷、實際回復 >0 才分派該方 leader_healed；
        回傳實際回復量（19 血回 2 只回 1，Nai 確認）。
        gain_max_hp 屬回復（Step187），但回復前已滿血時
        回復量強制 0、不觸發。
        """
        if amount <= 0:
            return 0
        before = self.hp[side]
        # Step193：回復不得反扣——現值已超上限時維持不變
        self.hp[side] = max(before, min(
            self.max_hp_leader[side], before + amount))
        healed = self.hp[side] - before
        if healed > 0:
            self._fire_board_triggers(side, "leader_healed")
        return healed

    def _apply_evo_form(self, follower):
        """Step75：套用進化形態常駐關鍵字/靜態旗標
        （effects_v2.evo_keywords/evo_*，Step75 編譯器新增；
        舊資料無此欄位時 no-op）。"""
        v2 = (follower.card_data or {}).get("effects_v2") or {}
        for kw in v2.get("evo_keywords") or []:
            follower.apply_keyword(kw)
        # 線E24：evo_light_rune 原不在清單，進化形態光紋
        # （compile 已產出 evo_light_rune）永不套用。
        for flag in ("untargetable", "immune_damage",
                     "cannot_attack", "double_attack",
                     "cannot_be_attacked",
                     "cannot_be_destroyed_by_effects",
                     "must_be_targeted", "light_rune"):
            if v2.get("evo_" + flag):
                # Step199：走 apply_keyword 常駐登記——原 setattr
                # 不拉 attack_count（雙重攻擊打不出第二下），且
                # 同名暫時授予到期誤清進化形態旗標。
                follower.apply_keyword(flag)

    @staticmethod
    def _card_instance_key(card) -> tuple:
        """Step207：護符/紋章實例穩定鍵。

        once_per_turn/_seq_state 原以 id(card) 為鍵，env clone
        以 dict(e) 複製紋章後 id 改變，搜尋分支同回合可重複
        觸發每回合1次/依序分支回序號1。改在卡 dict 上烙
        _instance_uid（clone 淺複製跟隨）；首次使用才烙，
        clone 前未使用者兩分支各自獨立（狀態本就皆空）。
        """
        uid = card.get("_instance_uid") if isinstance(
            card, dict) else None
        if uid is None:
            uid = object()
            if isinstance(card, dict):
                card["_instance_uid"] = uid
        return ("uid", uid)

    def _is_invincible(self, side, follower) -> bool:
        """Step75 超進化無敵衍生判定：控制者回合中傷害歸零
        且不被能力破壞（官方規則，每個自己回合皆然，不限
        超進化當回合；沉默後失去）。原 immune_turn 旗標只在
        超進化當回合有效、感知層對雙方一律設旗標誤免傷。"""
        return bool(self._super_traits(follower)
                    and side == self.active)

    @staticmethod
    def _super_traits(follower) -> bool:
        """Step207：超進化系統特性是否生效（沉默順序判定）。

        先沉默後超進化：super_traits_active=True、silenced
        仍 True，特性生效。先超進化後沉默：旗標被 silence
        清除且 silenced=True，特性失去。手刻直接設
        super_evolved=True 未走超進化路徑者（旗標 False、
        未沉默）視為生效，相容既有測試/感知快照。
        """
        if getattr(follower, "super_traits_active", False):
            return True
        return bool(getattr(follower, "super_evolved", False)
                    and not getattr(follower, "silenced", False))

    def _damage_follower(self, side, follower, amount,
                         combat=False) -> int:
        """Step70 統一從者傷害：免傷/障壁（首次歸零並失去）。

        線S254：戰鬥傷害交換即使攻擊力 0 仍算受到傷害，
        障壁照樣消耗（GameWith 障壁說明）；能力 0 傷不算
        傷害實例，不消耗。免傷/超進化無敵（自己回合傷害
        歸零且不被能力破壞，官方規則）先攔截，障壁保留。
        """
        if amount < 0 or getattr(follower, "immune_damage", False) \
                or self._is_invincible(side, follower):
            return 0
        if getattr(follower, "barrier", False) and \
                (amount > 0 or combat):
            follower.barrier = False
            # Step166：障壁消耗後常駐登記一併移除，之後暫時
            # 授予障壁到期須正常清除，不誤保留。
            if "barrier" in getattr(follower, "perm_keywords", []):
                follower.perm_keywords.remove("barrier")
            _lost = getattr(follower, "lost_keywords", None)
            if _lost is None:
                follower.lost_keywords = _lost = []
            if "barrier" not in _lost:
                _lost.append("barrier")
            return 0
        if amount == 0:
            return 0
        # Step154：傷害上限（巨化熊：受到4點以上轉變為3點，
        # 每次皆然、戰鬥/能力傷害皆經此路徑；障壁先歸零、
        # 免傷/無敵先攔截，沉默後 damage_cap 已清除）。
        _cap = getattr(follower, "damage_cap", None)
        if _cap and amount >= _cap[0]:
            amount = max(0, _cap[1])
        if amount == 0:
            return 0
        follower.hp -= amount
        # Step199：全體/分配傷害同時結算——受傷觸發延後至
        # 全部傷害與死亡清理後分派，先受傷者 buff/障壁不救
        # 後續目標。
        _deferred = getattr(self, "_deferred_damaged", None)
        if follower.hp > 0 and _deferred is not None:
            _deferred.append((side, follower))
            return amount
        if follower.hp > 0 and self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                self.execute_compiled_branches(
                    follower.card_data, trigger="follower_damaged",
                    owner=side, self_follower=follower)
            finally:
                self._trigger_depth -= 1
        return amount

    def _begin_simultaneous_damage(self):
        if getattr(self, "_deferred_damaged", None) is None:
            self._deferred_damaged = []
            return True
        return False

    def _flush_simultaneous_damage(self, owner):
        if not owner:
            return
        deferred = getattr(self, "_deferred_damaged", None) or []
        self._deferred_damaged = None
        self._cleanup_dead_both(self.active)
        for side, f in deferred:
            if f.hp > 0 and f in self.boards[side] \
                    and self._trigger_depth < 8:
                self._trigger_depth += 1
                try:
                    self.execute_compiled_branches(
                        f.card_data, trigger="follower_damaged",
                        owner=side, self_follower=f)
                finally:
                    self._trigger_depth -= 1
        self._cleanup_dead_both(self.active)

    def _record_follower_entered(self, side, entered,
                                 fire_ally: bool = True,
                                 via: str = "進場"):
        """Step71 統一進場登記：同名歷史/連携計數與進場觸發。

        先記錄自身（同名條件 metric 再扣回自身，得「其他」張數），
        再執行自身 self_entered（打出/召喚/拉牌/復活/複製皆然，
        與只在打出時觸發的 fanfare 入場曲分開），最後觸發場上
        既有從者的 ally/opp entered。重複登記同一實例不重複計數。
        """
        if entered is None:
            return None
        self._ensure_state()
        _hand_snap = self._hand_snapshot_keys(side)
        # 線AG254：進場監視者快照——只有進場當下已在場者
        # 接收 ally/opp entered。原 _fire_entered_triggers
        # 分派時才掃當前場面，打出者入場曲（或 self_entered）
        # 中途召喚/獲得的監視者會誤收「打出者進場」觸發
        # （進場時它尚不在場）；手牌觸發 Step152 已有快照，
        # 場上監視者比照。回傳快照供打出路徑 fanfare 後分派。
        _watchers = (
            [f for f in self.boards[side] if f is not entered],
            list(self.amulet_entities[side]),
            list(self.emblems[side]),
            list(self.boards[1 - side]),
            list(self.amulet_entities[1 - side]),
            list(self.emblems[1 - side]))
        # Step171：進場紀錄（同名卡入場須走完整進場流程：
        # self_entered/ally/opp entered/連携/手牌進場觸發，
        # 不是僅僅把身材放上戰場；via 供回放標示來源）
        _log = getattr(self, "_entered_log", None)
        if _log is not None and not getattr(
                entered, "entered_recorded", False):
            _log.append({"player": int(side),
                         "name": entered.name, "via": via})
        # Step153：登記至當前結算的進場清單（巢狀結算各自
        # save/restore，不互染；結算外為 None 不登記）。
        _res = getattr(self, "_summoned_this_resolution", None)
        if _res is not None and entered not in _res:
            _res.append(entered)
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
            self._fire_entered_triggers(
                side, entered, snapshot_keys=_hand_snap,
                watchers=_watchers)
        return _watchers

    def _note_overflow_vanish(self, side, name, via):
        """Step172 滿場溢出消失：官方用語集「場に出す」——
        生成卡超出戰場上限者不進場、墓地不增加。先入場者
        保留、後入場（溢出）者直接消失：不觸發進場/謝幕曲、
        不計連携、不入墓地/已破壞池、不更新最後消失快照。
        僅記錄供回放標示「滿場消失」。"""
        self._ensure_state()
        log = getattr(self, "_vanished_log", None)
        if log is not None:
            log.append({"player": int(side), "name": name,
                        "via": via})

    def _fire_entered_triggers(self, side, entered, snapshot_keys=None,
                               watchers=None):
        """Step70 從者進場觸發：場上既有從者（排除進場者）。
        Step103B/D：護符／紋章同樣接收進場觸發（與
        _fire_board_triggers 同例）。此前只分派場上從者，
        紋章內的 ally_follower_entered 分支（如 10534110、
        10724110、10934110、10841130 掌海精靈紋章）與護符
        10911210 皆永不發動，後者 reading_notes 已載明待此擴充。
        """
        if entered is None or self._trigger_depth >= 8:
            return
        _hand_snap = snapshot_keys if snapshot_keys is not None \
            else self._hand_snapshot_keys(side)
        if watchers is None:
            # 直接呼叫（無進場快照）：以呼叫當下場面為準，
            # 行為同舊版。
            watchers = (
                [f for f in self.boards[side] if f is not entered],
                list(self.amulet_entities[side]),
                list(self.emblems[side]),
                list(self.boards[1 - side]),
                list(self.amulet_entities[1 - side]),
                list(self.emblems[1 - side]))
        (_ally_f, _ally_a, _ally_e,
         _opp_f, _opp_a, _opp_e) = watchers
        self._trigger_depth += 1
        try:
            # 線B13：結算中離場/死亡監視者不幽靈觸發
            # （比照 _fire_board_triggers 線D6 守衛；原入場
            # 分派只看快照，監視者被前一監視者回手/破壞後
            # 仍發動）。
            for f in _ally_f:
                if f.hp > 0 \
                        and f in self.boards[side]:
                    self.execute_compiled_branches(
                        f.card_data, trigger="ally_follower_entered",
                        owner=side, self_follower=f,
                        context_follower=entered)
            for entity in _ally_a:
                if any(e is entity
                       for e in self.amulet_entities[side]):
                    self.execute_compiled_branches(
                        entity["card"],
                        trigger="ally_follower_entered",
                        owner=side, context_follower=entered)
            for emblem in _ally_e:
                if any(e is emblem for e in self.emblems[side]):
                    self.execute_compiled_branches(
                        emblem, trigger="ally_follower_entered",
                        owner=side, context_follower=entered)
            for f in _opp_f:
                if f.hp > 0 and f in self.boards[1 - side]:
                    self.execute_compiled_branches(
                        f.card_data, trigger="opp_follower_entered",
                        owner=1 - side, self_follower=f,
                        context_follower=entered)
            for entity in _opp_a:
                if any(e is entity
                       for e in self.amulet_entities[1 - side]):
                    self.execute_compiled_branches(
                        entity["card"],
                        trigger="opp_follower_entered",
                        owner=1 - side, context_follower=entered)
            for emblem in _opp_e:
                if any(e is emblem
                       for e in self.emblems[1 - side]):
                    self.execute_compiled_branches(
                        emblem, trigger="opp_follower_entered",
                        owner=1 - side, context_follower=entered)
        finally:
            self._trigger_depth -= 1
        # Step152：手牌中「自己從者進場時」觸發（10634120
        # 天晶的魔手進場、10673310 原始消費5以上從者進場）。
        # 進場者卡資料作 context_card，分支以 event_filter_*
        # 過濾（名稱/原始消費）；打出/召喚/拉牌/復活/複製
        # 皆經 _record_follower_entered 統一進場登記到此。
        self._fire_hand_triggers(
            side, "hand_ally_entered",
            context_card=entered.card_data,
            snapshot_keys=_hand_snap)

    def _hand_snapshot_keys(self, side):
        self._ensure_state()
        return [self._card_instance_key(c)
                for c in self.hands[side]]

    @staticmethod
    def _has_trigger_branch(card, trigger) -> bool:
        """線C35：分派預過濾——卡無此 trigger 分支時
        execute_compiled_branches 除 _ctx_card 設定外無
        副作用（旗標/結算清單皆入口清零出口還原），
        呼叫端跳過並自行保留 _ctx_card 設定順序。"""
        v2 = card.get("effects_v2") if card else None
        if not v2:
            return False
        return any(br.get("trigger") == trigger
                   for br in v2.get("branches") or [])

    def _fire_hand_triggers(self, side, trigger, context_card=None,
                            snapshot_keys=None,
                            context_follower=None):
        """線B14：事件時快照、巢狀照常分派。"""
        self._ensure_state()
        if self._trigger_depth >= 8:
            return
        if trigger in ("unsupported", "accelerate",
                       "crystallize", "emblem"):
            return
        _keys = set(snapshot_keys) if snapshot_keys is not None \
            else set(self._hand_snapshot_keys(side))
        if not _keys:
            return
        if not any(self._has_trigger_branch(c, trigger)
                   for c in self.hands[side]):
            return
        self._trigger_depth += 1
        try:
            for c in list(self.hands[side]):
                _key = self._card_instance_key(c)
                if _key not in _keys:
                    continue
                _keys.discard(_key)
                if not any(x is c for x in self.hands[side]):
                    continue
                if not self._has_trigger_branch(c, trigger):
                    # 線C35：保留 execute 的 _ctx_card 設定
                    if context_card is not None:
                        self._ctx_card = context_card
                    continue
                self.execute_compiled_branches(
                    c, trigger=trigger, owner=side,
                    context_card=context_card,
                    context_follower=context_follower)
        finally:
            self._trigger_depth -= 1

    def _snapshot_vanished(self, f):
        """Step99 D2：消失從者快照（dict，供 summon_last_vanished）。

        複製近似：卡身分/能力以原卡 card_data（effects_v2）為準；
        攻血取消失當下現值（場上 buff、進化 +2/+2 已反映），
        關鍵字合併原卡 + 場上獲得者（temp_keywords 與常駐旗標
        ward/bane/drain/ambush/intimidate/barrier/light_rune/
        double_attack/triple_attack）；新實例為未進化、未沉默。token 亦同
        （card_data 即 token 模板）。
        """
        self._ensure_state()
        tpl = dict(getattr(f, "card_data", None) or {})
        kws = list(tpl.get("keywords", []) or [])
        for _k in (tpl.get("effects_v2") or {}).get("keywords") or []:
            if _k not in kws:
                kws.append(_k)
        for _k in (list(getattr(f, "temp_keywords", []) or [])
                   + list(getattr(
                       f, "temp_keywords_opp_end", []) or [])
                   + list(getattr(
                       f, "temp_keywords_next_end", []) or [])):
            if _k not in kws:
                kws.append(_k)
        for _flag, _kw in (
                ("ward", "ward"), ("bane", "bane"),
                ("drain", "drain"), ("ambush", "ambush"),
                ("intimidate", "intimidate"), ("barrier", "barrier"),
                ("light_rune", "light_rune"),
                ("double_attack", "double_attack"),
                # Step103 A1：三回攻擊快照跟隨
                ("triple_attack", "triple_attack")):
            if getattr(f, _flag, False) and _kw not in kws:
                kws.append(_kw)
        tpl["keywords"] = kws
        return {"card": tpl,
                "atk": int(getattr(f, "atk", tpl.get("atk", 1)) or 0),
                "hp": int(getattr(f, "hp", tpl.get("hp", 1)) or 1),
                "max_hp": int(getattr(
                    f, "max_hp", tpl.get("hp", 1)) or 1)}

    def _dispatch_enhance_played(self, side, card):
        """線LA255（Nai定版）：一張爆能卡只觸發一次
        enhance_played（信仰+1/張，不依爆能金額/段數）。
        同一卡實例同一步入場曲重發/複製體共用 card_data
        重入不得重複分派（截圖32-33步純真報童爆能4信仰
        2->4 +2 bug）；不同卡實例各自+1。標記隨 deepcopy
        複製，擋複製體；回手後重打回合/連擊已變，
        可再觸發。"""
        if isinstance(card, dict):
            _mark = (getattr(self, "turn", 0),
                     self.combo_count[side]
                     if getattr(self, "combo_count", None)
                     else 0)
            if card.get("_enhance_played_mark") == _mark:
                return
            card["_enhance_played_mark"] = _mark
        self._fire_board_triggers(
            side, "enhance_played", context_card=card)

    def _fire_board_triggers(self, side, trigger,
                             context_follower=None,
                             context_card=None):
        """Step87 場上/護符/紋章常駐事件觸發。"""
        self._ensure_state()
        if self._trigger_depth >= 8:
            return
        if trigger in ("unsupported", "accelerate",
                       "crystallize", "emblem"):
            return
        self._trigger_depth += 1
        try:
            for f in list(self.boards[side]):
                # 線D6：結算中離場/死亡者不幽靈觸發
                # （比照 Step209 回合觸發守衛）
                if f.hp > 0 and f in self.boards[side]:
                    # 線C35：無匹配分支/沉默者跳過 execute
                    # （沉默原在 _ctx_card 設定前返回）
                    if getattr(f, "silenced", False):
                        continue
                    if not self._has_trigger_branch(
                            f.card_data, trigger):
                        if context_card is not None:
                            self._ctx_card = context_card
                        continue
                    self.execute_compiled_branches(
                        f.card_data, trigger=trigger, owner=side,
                        self_follower=f,
                        context_follower=context_follower,
                        context_card=context_card)
            for entity in list(self.amulet_entities[side]):
                if any(e is entity
                       for e in self.amulet_entities[side]):
                    if not self._has_trigger_branch(
                            entity["card"], trigger):
                        if context_card is not None:
                            self._ctx_card = context_card
                        continue
                    self.execute_compiled_branches(
                        entity["card"], trigger=trigger,
                        owner=side,
                        context_follower=context_follower,
                        context_card=context_card)
            for emblem in list(self.emblems[side]):
                if any(e is emblem
                       for e in self.emblems[side]):
                    if not self._has_trigger_branch(
                            emblem, trigger):
                        if context_card is not None:
                            self._ctx_card = context_card
                        continue
                    self.execute_compiled_branches(
                        emblem, trigger=trigger, owner=side,
                        context_follower=context_follower,
                        context_card=context_card)
        finally:
            self._trigger_depth -= 1

    def _fire_evolved_watchers(self, side, follower, sup=False, snapshot_keys=None):
        """線E12：進化/超進化監視統一分派。

        無括號「進化時」監視含效果進化與超進化（Nai
        確認）；「超進化時」監視只在超進化。敵方監視
        （opp_evolved/opp_super_evolved）原無分派，編譯
        路徑一律 unsupported。括號【進化時】/【超進化時】
        本體分支不在此（耗點路徑另行執行）。"""
        _evo_snap = snapshot_keys if snapshot_keys is not None \
            else self._hand_snapshot_keys(side)
        self._fire_board_triggers(
            side, "ally_evolved", context_follower=follower)
        self._fire_board_triggers(
            1 - side, "opp_evolved", context_follower=follower)
        if sup:
            self._fire_board_triggers(
                side, "ally_super_evolved",
                context_follower=follower)
            self._fire_board_triggers(
                1 - side, "opp_super_evolved",
                context_follower=follower)
        self._fire_hand_triggers(
            side, "hand_ally_evolved",
            context_card=follower.card_data,
            snapshot_keys=_evo_snap)
        if sup:
            self._fire_hand_triggers(
                side, "hand_ally_super_evolved",
                context_card=follower.card_data,
                snapshot_keys=_evo_snap)

    def _hand_sacrifice_score(self, side, card, for_discard=False):
        """指定捨棄/洗回/變身的犧牲選牌啟發式（[近似] 批次）。

        玩家指定無動作編碼，近似玩家挑「最卡手」者：有效費用
        越高、越打不出（>最大 PP）、手牌已有同名重複者優先
        犧牲；身材攻血高者保護。分數高＝先犧牲。

        for_discard（指定捨棄專屬）：帶 discarded 觸發且分支
        條件當下成立者優先犧牲——棄掉即賺效果（授予天刀棄
        4 費回 2 費副本、古老天刀召喚），玩家必先棄它；
        原評分不看觸發，天刀與 6 費吉爾沃同分擲骰誤棄後者
        （Nai 2026-12-19 回放）。洗回/變身不觸發 discarded，
        不給此優先分；條件不成立（如天刀已降至 2 費，
        self_cost==4 不滿足）亦不給。
        """
        cost = self._effective_cost(card)
        score = cost * 2.0
        if for_discard and any(
                br.get("trigger") == "discarded"
                and self._condition_met(br, side, card)
                for br in (card.get("effects_v2") or {}).get(
                    "branches", [])):
            score += 100.0
        if cost > self.max_pp[side]:
            score += 10.0
        score += 3.0 * sum(
            1 for c in self.hands[side]
            if c is not card and c.get("name") == card.get("name"))
        score -= 0.5 * (int(card.get("atk", 0) or 0)
                        + int(card.get("hp", 0) or 0))
        return score

    def _pick_hand_sacrifice(self, side, pool, for_discard=False):
        best = max(self._hand_sacrifice_score(
            side, self.hands[side][i], for_discard) for i in pool)
        cand = [i for i in pool if self._hand_sacrifice_score(
            side, self.hands[side][i], for_discard) == best]
        return cand[self.rng.randrange(len(cand))]

    def _discard_card_at(self, side, idx):
        """Step87 統一捨棄：觸發 discarded（不計墓地）。

        線AT254：捨棄後另分派 hand_discarded 給捨棄當下仍在
        手牌的監視卡（快照為捨棄前手牌扣除被捨棄卡本身；
        被捨棄卡走 discarded，不再收監視觸發）。順序為先
        discarded 後監視，官方同時誘發選序未查證（未知）。
        """
        _watch_keys = set(self._hand_snapshot_keys(side))
        card = self.hands[side].pop(idx)
        # 線Z254：捨棄不計墓地（Step194），身分標記
        # 未計數，回收此身分不扣墓地數
        self.graveyard_cards[side].append(
            {**card, "_graveyard_uncounted": True})
        _watch_keys.discard(self._card_instance_key(card))
        self.last_discarded_count[side] = getattr(
            self, "last_discarded_count", [0, 0])[side] + 1
        if self._normalized_card_type(card) == "spell":
            if not hasattr(self, "last_discarded_spell_count"):
                self.last_discarded_spell_count = [0, 0]
            self.last_discarded_spell_count[side] += 1
        if self._trigger_depth < 8 and any(
                br.get("trigger") == "discarded"
                for br in (card.get("effects_v2") or {}).get(
                    "branches", [])):
            self._trigger_depth += 1
            _prev_disc = getattr(
                self, "_in_discarded_trigger", False)
            self._in_discarded_trigger = True
            try:
                self.execute_compiled_branches(
                    card, trigger="discarded", owner=side)
            finally:
                self._trigger_depth -= 1
                self._in_discarded_trigger = _prev_disc
        self._fire_hand_triggers(
            side, "hand_discarded", context_card=card,
            snapshot_keys=_watch_keys)
        return card

    def _expire_emblem(self, side, emblem):
        # 線G8：identity 移除，同內容紋章不誤移他張
        for _i, _e in enumerate(self.emblems[side]):
            if _e is emblem:
                del self.emblems[side][_i]
                break
        else:
            return
        # Step209：紋章非卡片，到期不進墓地身分池
        # （原 append 使墓地回收可把紋章回收入手）
        # Step194：紋章到期不計墓地
        self.execute_compiled_branches(
            emblem, trigger="last_words", owner=side)

    @staticmethod
    def _emblem_key(name) -> str:
        """線H11：紋章同名鍵——重複去除「紋章：」前綴。

        gain_emblem token_name 含前綴時舊版產出雙重前綴名
        （紋章：紋章：X），removeprefix 只去一層使同名
        去重失效（同紋章可重複獲得、與打出路徑互不認）。
        """
        key = str(name or "").strip()
        while key.startswith("紋章："):
            key = key[len("紋章："):].strip()
        return key

    def _add_emblem(self, side, emblem) -> bool:
        """線F8：紋章上限5/同名去重共用守衛（gain_emblem
        原有、打出紋章型法術/護符原直接 append 繞過）。"""
        self._ensure_state()
        key = self._emblem_key(emblem.get("name"))
        if len(self.emblems[side]) >= 5:
            return False
        if key and any(self._emblem_key(e.get("name")) == key
                       for e in self.emblems[side]):
            return False
        # 線H11：倒數只寫在 effects_v2 的紋章卡亦實體化
        # （打出路徑已先寫 card["countdown"]，此為防漏）。
        if emblem.get("countdown") is None:
            _cd = self._card_countdown(emblem)
            if _cd is not None:
                emblem["countdown"] = _cd
        self.emblems[side].append(emblem)
        return True

    def _note_fused_kind(self, card: dict, mat: dict) -> None:
        """Step99B：融合素材種類登記（90073110 破滅的創造物α）。

        素材卡名記入 card["fused_kinds"]（同名不重複記）；
        讀取由 _metric self_fusion_kind_count 以 set 去重計數。
        只重新綁定新列表、不原地 append：fused_kinds 列表可能
        與另一份 dict 共用（env.clone 淺複製手牌、dict(card)
        淺複製），原地 append 會污染另一份。
        """
        if not card or not mat:
            return
        kinds = list((card.get("fused_kinds") or []))
        name = str(mat.get("name") or "")
        if name and name not in kinds:
            kinds.append(name)
        card["fused_kinds"] = kinds

    def _fuse_material_side_effect(self, mat: dict, target_card: dict,
                                    p: int):
        """Step99B：融合素材的自身效果（90071210/20 未來/過往之核）。

        素材被消耗時，在素材副本上執行其 hand_fused_as_material
        分支（context_card=融合目標）；若分支含
        transform_self_in_hand 使素材改名，即素材變身——回傳
        變身後 dict（呼叫端使其留手牌，不送墓地）；否則回傳
        None（呼叫端照常送墓地）。融合計數（fused_count /
        fused_cost_sum / fused_kinds）由呼叫端照算：融合確實
        發生，變身只是素材不消失。

        注意：只執行 hand_fused_as_material（素材角色），不執行
        hand_fusion（目標角色）：素材若沿用 hand_fusion，瑟霏
        等卡被當素材時會誤觸其「被融合進來時」的效果。
        深度守衛防 hand_fusion 內再融合的遞迴。
        """
        mat = dict(mat)
        if isinstance(mat.get("fused_kinds"), list):
            mat["fused_kinds"] = list(mat["fused_kinds"])
        before = mat.get("name")
        branches = (mat.get("effects_v2") or {}).get("branches", [])
        if any(br.get("trigger") == "hand_fused_as_material"
               for br in branches) and self._trigger_depth < 8:
            self._trigger_depth += 1
            try:
                self.execute_compiled_branches(
                    mat, trigger="hand_fused_as_material", owner=p,
                    context_card=target_card)
            finally:
                self._trigger_depth -= 1
        if mat.get("name") != before:
            return mat
        return None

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
        _fanfare_refire: bool = False,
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
        # 線U254：先沉默後（超）進化，【進化時】/【超進化時】
        # 為進化形態新獲得能力（同 evo_keywords 與 Step207
        # 超進化特性皆生效），不被先前沉默擋下；本體其他
        # 分支仍沉默。結算中再受沉默（silence_gen 變化）
        # 則後續分支停止。
        _evo_trigger = trigger in ("evolve", "super_evolve")
        _silence_gen0 = int(getattr(
            self_follower, "silence_gen", 0) or 0) \
            if self_follower is not None else 0
        if self_follower is not None and getattr(
                self_follower, "silenced", False) \
                and not _evo_trigger:
            return 0
        p = self.active if owner is None else owner
        opp = 1 - p
        # 線JQ255/HP255：紋章常駐抑制自己從者入場曲/爆能
        if trigger == "fanfare" and \
                self._normalized_card_type(card) == "follower" and \
                any(e.get("suppress_fanfare_enhance")
                    for e in self.emblems[p]):
            return 0
        if context_card is not None:
            self._ctx_card = context_card
        v2 = card.get("effects_v2")
        if not v2:
            return 0
        # Step99A：目標旗標（target_is_my_amulet）生命週期——
        # 本次 execute 入口清零、出口還原舊值。巢狀 execute
        # （如被破壞護符的謝幕曲在 destroy 動作的 cleanup 內
        # 觸發）不覆寫外層旗標：destroy 動作在 cleanup 返回
        # 後才設定旗標，獎勵分支隨後讀取。execute 外旗標恆為
        # False（_condition_met 在 mask 靜態評估時讀到 False，
        # 保守不發動）。
        _saved_target_flag = list(getattr(
            self, "_last_target_is_my_amulet", [False, False]))
        self._last_target_is_my_amulet[p] = False
        # Step153：just_summoned_all 結算範圍——入口開新清單、
        # 出口還原外層（巢狀觸發的召喚不算進外層結算）。
        _saved_resolution = getattr(
            self, "_summoned_this_resolution", None)
        self._summoned_this_resolution = []

        if trigger == "fanfare" and v2.get("is_earth_sigil"):
            # Step137：土之印護符進場已由 _enter_amulet_
            # entity 登記並合計；獨立呼叫 fanfare（無實體）
            # 時補登記，避免只加計數不佔格。
            if not any(_e.get("card") is card for _e in
                       self.amulet_entities[p]):
                self._enter_amulet_entity(p, card)

        chosen_choose = {}  # group -> 選中 branch id（Step25B）
        chosen_random = {}  # Step99C：random_group -> 選中 branch id 集合
        _group_cond_paid = set()  # 線JS2b 同群組消耗條件只付一次
        _seq_snapshot = dict(getattr(self, "_seq_state", {}))
        # Step99 D2：此 trigger 的依序分支總數（循環上限；
        # 無依序分支時為 0，不影響舊行為）
        _seq_max = max(
            (int(b.get("sequence_index", 0) or 0)
             for b in v2.get("branches", [])
             if b.get("trigger") == trigger),
            default=0)
        _enhance_paid = False  # Step74：爆能差額只扣一次
        # Step111D：多段爆能強化（10624110，_7／_8）互斥——一次出牌只付
        # 一種爆能費用、只發動該段效果（官方：付「其值」PP 打出；舊制
        # 逐段扣差額且 _enhance_paid 只擋扣費不擋效果，9 PP 以上三士兵
        # 只扣 7 費）。預選最高可付段數；無可付段數時為 None，各段照舊
        # 由條件判定（皆不通過）。段數選擇權殘留近似：實機或許允許選較
        # 低段，見 REPORT_D.md U4。
        _chosen_enhance = None
        _enhance_base_cost = None  # Step211：打出時有效費用
        if trigger == "fanfare" and _fanfare_refire:
            # 線A：入場曲重發（trigger_fanfare）不重付爆能：
            # 原打出時付了哪段就重發哪段（不扣 PP、不重發
            # enhance_played）；原未爆能者重發亦不補發爆能段，
            # 即使當下 PP 已足夠。
            _chosen_enhance = int(
                card.get("_enhance_tier", 0) or 0) or None
            _enhance_paid = True
        elif trigger == "fanfare":
            # 打出前 PP = 現 PP（基礎費已扣）+ 已付有效費用；
            # 減費/增費不平移爆能門檻，總付 = 爆能值。
            _enhance_base_cost = int(card.pop(
                "_paid_play_cost", self._effective_cost(card)))
            _pp_before = self.cur_pp[p] + _enhance_base_cost
            _affordable = [
                int(b.get("condition_threshold", 0))
                for b in v2.get("branches", [])
                if b.get("trigger") == "fanfare"
                and b.get("condition_type") == "enhance"
                and int(b.get("condition_threshold", 0))
                <= _pp_before]
            if _affordable:
                _chosen_enhance = max(_affordable)
            if any(b.get("trigger") == "fanfare"
                   and b.get("condition_type") == "enhance"
                   for b in v2.get("branches", [])):
                card["_enhance_tier"] = _chosen_enhance or 0
        _act_paid = False  # Step74：策動費用只扣一次
        # Step108A：同 trigger 是否有 evolved_only 分支的
        # 全表掃描，舊版在每個已進化從者的分支都重掃一次
        # （O(B^2)）；此判定只取決於 (branches, trigger)，
        # 迴圈內不變，改為首次需要時算一次並快取；未進化
        # 從者短路在前，永不觸發掃描，行為與舊版逐字相同。
        _has_evolved_only = None
        executed_count = 0
        # Step99 D1：strike 攻擊目標是否為從者（10704110
        # strike_vs_follower 條件用）。step() 攻擊流程以
        # chosen_opp=tgt_idx-1（從者 >=0、主戰者 -1）與
        # context_follower=defender（主戰者為 None）雙重
        # 傳遞，任一訊號為從者即成立；非 strike trigger
        # 不傳（_condition_met 內 None 視為不滿足）。
        _strike_vs_follower = None
        if trigger == "strike":
            _strike_vs_follower = (
                context_follower is not None
                or (isinstance(chosen_opp, int) and chosen_opp >= 0))
        for _br_idx, br in enumerate(v2.get("branches", [])):
            # Step211：牌庫抽乾敗北後整體停止結算，後續分支
            # 的信仰/爆能/策動扣費亦不執行（Step210 殘留）。
            if getattr(self, "_deck_out", None) is not None:
                break
            if self_follower is not None and getattr(
                    self_follower, "silenced", False) and (
                    not _evo_trigger or int(getattr(
                        self_follower, "silence_gen", 0) or 0)
                    != _silence_gen0):
                break  # 執行中被（再）沉默：後續分支不再發動
            if br.get("trigger") != trigger:
                continue
            # Step111D：多段爆能只取預選段數（見上方 _chosen_enhance）；
            # 未預選（皆付不起）時不擋，各段照舊由條件判定。
            # 爆能段數於打出時決定：未選中段（含付不起、
            # 重發未爆能）一律不發，基礎段回復 PP 後亦不補發。
            if (trigger == "fanfare"
                    and br.get("condition_type") == "enhance"
                    and (_chosen_enhance is None
                         or int(br.get(
                             "condition_threshold", 0) or 0)
                         != _chosen_enhance)):
                continue
            # 線F254：enhance_below 互斥基礎段——已付到該段
            # 時不發（爆能段全量單段取代）；未付到（含付不
            # 起、重發未爆能）照常發，基礎段回復 PP 不翻案。
            if (trigger == "fanfare"
                    and br.get("condition_type") == "enhance_below"
                    and _chosen_enhance is not None
                    and _chosen_enhance >= int(br.get(
                        "condition_threshold", 0) or 0)):
                continue
            # Step75 F2：進化形態分支（evolved_only）只在已
            # 進化時生效；已進化且有同 trigger 進化形態分支
            # 時，本體分支被取代不重複執行（謝幕曲抽1+抽2）。
            _evolved = bool(self_follower is not None and getattr(
                self_follower, "evolved", False))
            if br.get("evolved_only") and not _evolved:
                continue
            if _evolved and not br.get("evolved_only") \
                    and trigger not in ("evolve", "super_evolve"):
                if _has_evolved_only is None:
                    _has_evolved_only = any(
                        b.get("evolved_only")
                        and b.get("trigger") == trigger
                        for b in v2.get("branches", []))
                if _has_evolved_only:
                    continue
            # Step87 進化前限定
            if br.get("unevolved_only") and _evolved:
                continue
            # Step87 事件對象過濾（進場/使用/融合等 context）
            if (br.get("event_filter_name")
                    or br.get("event_filter_trait")
                    or br.get("event_filter_type")
                    or self._filter_int(
                        br.get("event_filter_cost_min")) >= 0
                    or self._filter_int(
                        br.get("event_filter_cost_max")) >= 0
                    or self._filter_int(
                        br.get("event_filter_class_id")) >= 0
                    or br.get("event_other")
                    or br.get("event_self")
                    or br.get("event_own_turn")
                    # Step103B：10864110 躍進的姊妹紋章過濾
                    or br.get("event_filter_super_evolved")
                    or br.get("event_target_is_follower")):
                if br.get("event_own_turn") and p != self.active:
                    continue
                # Step103B：攻擊者須為已超進化。ally_attack 時攻擊者
                # 為 context_follower、strike 時為 self_follower；
                # 其餘觸發無攻擊者語意，視為不滿足（不臆測發動）。
                if br.get("event_filter_super_evolved"):
                    _attacker = (context_follower
                                 if trigger == "ally_attack"
                                 else self_follower
                                 if trigger == "strike" else None)
                    if _attacker is None or not getattr(
                            _attacker, "super_evolved", False):
                        continue
                # Step103B：攻擊目標須為從者（非主戰者）。僅
                # ally_attack 觸發有效，讀 step() 攻擊流程所設
                # _last_attack_vs_follower；其餘觸發視為不滿足。
                if br.get("event_target_is_follower"):
                    if trigger != "ally_attack" or not getattr(
                            self, "_last_attack_vs_follower", False):
                        continue
                _ctx_card = context_card
                if _ctx_card is None and context_follower is not None:
                    _ctx_card = context_follower.card_data
                if _ctx_card is None:
                    # 線JQ255/GX255：僅 event_own_turn 過濾
                    # （上方已判定）無卡片 context 亦可發動
                    # （card_drawn 紋章）；有卡片過濾欄位才擋。
                    if (br.get("event_filter_name")
                            or br.get("event_filter_trait")
                            or br.get("event_filter_type")
                            or self._filter_int(br.get(
                                "event_filter_cost_min")) >= 0
                            or self._filter_int(br.get(
                                "event_filter_cost_max")) >= 0
                            or self._filter_int(br.get(
                                "event_filter_class_id")) >= 0
                            or br.get("event_other")
                            or br.get("event_self")
                            or br.get("event_filter_super_evolved")
                            or br.get("event_target_is_follower")):
                        continue
                else:
                    _ev_act = {
                        "filter_name": br.get("event_filter_name", ""),
                        "filter_trait": br.get("event_filter_trait", ""),
                        "filter_type": br.get("event_filter_type", ""),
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
                            (context_follower is not None
                             and context_follower is self_follower)
                            or _ctx_card is card):
                        continue
                    # 線JT255B：event_self=事件對象須為自身
                    # （10724110 當這張卡片進化時 ally_evolved；
                    # 他人進化不召喚鐵甲騎士，自身進化才召喚）。
                    if br.get("event_self") and not (
                            (context_follower is not None
                             and context_follower is self_follower)
                            or _ctx_card is card):
                        continue
            # Step87 依序發動：只執行當前序號
            _seq = int(br.get("sequence_index", 0) or 0)
            _seq_key = None
            if _seq > 0:
                _seq_key = (p, self._card_instance_key(card),
                            trigger)
                _cur = getattr(self, "_seq_state", None)
                if _cur is None:
                    self._seq_state = {}
                    _cur = self._seq_state
                _seq_cur = _seq_snapshot.get(_seq_key, 1)
                # Step99 D2：依序循環——取完後回到 1（10964120
                # 官網 Q&A：能力(3)發動後，下次護符被破壞仍
                # 發動能力(1)）。Step99 時全庫尚無 sequence_index
                # 覆寫，故循環不影響既有卡。
                if _seq_max > 0 and _seq_cur > _seq_max:
                    _seq_cur = 1
                if _seq_cur != _seq:
                    continue
            # Step87 每回合限1次；Step184：現行覆寫 4 筆
            # （10812110/10814120/10822110/11021120）卡文
            # 皆「每個自己的回合僅限1次」——敵方回合不
            # 發動亦不消耗（舊版敵回合 self_buffed 誤觸，
            # 且回合開始重置後同輪可再發動一次）。線CN255
            # 稽核：覆寫共 9 筆，另 5 筆紋章筆記簡寫「每
            # 回合1次」；其中波搖花/焦灰弒滅者紋章英文
            # 查證為 once on each of your turns（GameWith
            # 69080），與自己回合語意一致；瑟霏（實驗體
            # 進場）/奈茵赫倫（策動，固有自己回合）紋章
            # 原文未查證，維持不翻、待實機定版。從者
            # 以實例集合判定（同名複本各自1次）；無
            # self_follower 者（護符/紋章）以卡實體 id
            # 為鍵（舊版卡名鍵使同名複本互擋）。
            _once_key = None
            _once_set = None
            if br.get("once_per_turn"):
                if p != self.active:
                    continue
                if self_follower is not None:
                    _once_set = getattr(
                        self_follower, "once_used_branches", None)
                    if _once_set is None:
                        _once_set = set()
                        self_follower.once_used_branches = _once_set
                    _once_key = (trigger, _seq, _br_idx)
                    if _once_key in _once_set:
                        continue
                else:
                    _once_key = (p, self._card_instance_key(card),
                                 trigger, _seq, _br_idx)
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
                              "cost_increase_hand",
                              "set_cost_hand"}
                if int(br.get("choose_group", 0)) > 0 or any(
                        a.get("action_type") in _cost_acts
                        for a in br.get("actions", [])):
                    continue
            group = int(br.get("choose_group", 0))
            if group > 0:
                if group not in chosen_choose:
                    _cand_pairs = [
                        (i, b) for i, b in enumerate(
                            v2.get("branches", []))
                        if b.get("trigger") == trigger
                        and int(b.get("choose_group", 0)) == group]
                    chosen_choose[group] = \
                        self._pick_choose_branches(
                            [b for _i, b in _cand_pairs], card, p,
                            trigger, t_idx, owner,
                            self_follower, chosen_opp, chosen_my,
                            context_follower,
                            context_card=context_card,
                            fanfare_refire=_fanfare_refire,
                            candidate_indices=[
                                i for i, _b in _cand_pairs],
                            pick=max(
                                (int(b.get("choose_pick", 0) or 0)
                                 for _i, b in _cand_pairs),
                                default=0))
                if id(br) not in chosen_choose[group]:
                    continue  # choose-one：只執行評估最佳選項
            # Step99C：random_group 隨機挑選（與 choose_group
            # 的 clone 擇優選一不同）：同 random_group 的候選
            # 分支以 sim rng 無放回抽 random_pick 個執行，
            # 未抽中者跳過；每層 execute_compiled_branches
            # 呼叫獨立重抽（超進化時重抽、trigger_fanfare
            # 遞迴時重抽）。random_pick 取同組最大值，
            # <=0 視為 1，>= 候選數全取；抽中但條件未滿足
            # 的分支不執行且名額不遞補（隨機挑選即發動）。
            rgroup = int(br.get("random_group", 0) or 0)
            if rgroup > 0:
                if rgroup not in chosen_random:
                    cands = [
                        b for b in v2.get("branches", [])
                        if b.get("trigger") == trigger
                        and int(b.get("random_group", 0) or 0) == rgroup]
                    pick = max(
                        (int(b.get("random_pick", 0) or 0)
                         for b in cands),
                        default=0)
                    if pick <= 0:
                        pick = 1
                    if any(b.get("random_unactivated")
                           for b in cands):
                        # 線JQ255/HP255：隨機未發動能力
                        if not hasattr(self, "_random_unactivated_used"):
                            self._random_unactivated_used = {}
                        _ru_key = (p, self._card_instance_key(card),
                                   trigger, rgroup)
                        _ru_used = self._random_unactivated_used.setdefault(_ru_key, set())
                        _branches = v2.get("branches", [])
                        _avail = [b for b in cands
                                  if _branches.index(b) not in _ru_used]
                        _picked = self.rng.sample(
                            _avail, min(pick, len(_avail))) if _avail else []
                        for _b in _picked:
                            _ru_used.add(_branches.index(_b))
                        chosen_random[rgroup] = {id(b) for b in _picked}
                    else:
                        chosen_random[rgroup] = {
                            id(b) for b in self.rng.sample(
                                cands, min(pick, len(cands)))}
                if id(br) not in chosen_random[rgroup]:
                    continue  # random：未抽中不執行
            # Step25B 策動費用：PP 不足不觸發，且在消耗型條件
            # （土印/墓地）檢查前先擋，避免白消耗資源。
            act_cost = max(0, int(br.get("act_cost", 0) or 0)) \
                if trigger == "act" and not _act_paid else 0
            if act_cost > self.cur_pp[p]:
                continue

            ctype = br.get("condition_type", "none")
            _raw_th = br.get("condition_threshold", 0)
            if isinstance(_raw_th, bool) or _raw_th is None:
                thresh = 0
            else:
                try:
                    thresh = int(_raw_th)
                except (TypeError, ValueError):
                    thresh = 0
            # 線F10：消耗型門檻負值不反增資源
            if ctype in ("earth_rite", "necromancy", "faith",
                         "enhance", "enhance_below"):
                thresh = max(0, thresh)
            # Step26D（simulator 小修正，Gemini 審查 Step25）：
            # fuse 素材檢查前置於消耗型條件扣除之前，素材
            # 不足整段不執行且不白消耗土印/墓地。
            fuse_acts = [a for a in br.get("actions", [])
                         if a.get("action_type") == "fuse"]
            if fuse_acts:
                # 線A20：素材類型依 filter_type（無欄位維持
                # 舊制只計從者）；卡片=不限類型。
                _pool = list(self.hands[p])
                _ok = True
                for _fa in fuse_acts:
                    _ft = _fa.get("filter_type") or "follower"
                    _need = int(_fa.get("value", 1))
                    _idx = [i for i, c in enumerate(_pool)
                            if _ft == "card" or
                            self._normalized_card_type(c) == _ft]
                    if len(_idx) < _need:
                        _ok = False
                        break
                    for i in sorted(_idx[:_need], reverse=True):
                        _pool.pop(i)
                if not _ok:
                    continue
            # 線JS2b：random/choose 群組多分支共用同一消耗條件
            # （土秘_2隨機2項）只付一次；原逐分支扣，第二項
            # 土印不足被跳過或雙倍消耗。
            _grp_id = int(br.get("random_group", 0) or 0) or \
                int(br.get("choose_group", 0) or 0)
            _grp_key = (_grp_id, ctype, thresh) if _grp_id else None
            _grp_paid = _grp_key in _group_cond_paid \
                if _grp_key else False
            if ctype in ("earth_rite", "necromancy"):
                if not _grp_paid and not self._condition_met(
                        br, p, card, self_follower=self_follower,
                        strike_vs_follower=_strike_vs_follower):
                    continue
                if _grp_paid:
                    pass
                elif ctype == "earth_rite":
                    self._adjust_earth_sigils(p, -thresh)
                    self._fire_hand_triggers(p, "hand_earth_rite")
                elif ctype == "necromancy":
                    self.graveyard[p] = max(
                        0, self.graveyard[p] - max(0, thresh))
                    # Step144：死靈術消耗的是墓地「影子」計數，
                    # 墓地中的卡片身分不消失（亡者召還/複製
                    # 類效果仍可參照）；舊版刪除最舊身分錯誤。
                    # destroyed_followers 歷史亦不動。
                if _grp_key:
                    _group_cond_paid.add(_grp_key)
            elif not ((ctype == "enhance" and (
                      _fanfare_refire
                      or _chosen_enhance is not None))
                      # 線F254：fanfare 的 enhance_below 已由
                      # 上方預選段數判定，不再以當下 PP 重判
                      # （基礎段回復 PP 不得使基礎段消失）。
                      or (ctype == "enhance_below"
                          and trigger == "fanfare")) and not \
                    self._condition_met(
                        br, p, card, self_follower=self_follower,
                        strike_vs_follower=_strike_vs_follower):
                continue

            if ctype == "enhance" and thresh > 0 \
                    and not _enhance_paid:
                # 爆能總付 = 爆能值：補扣爆能值與已付有效
                # 費用的差額（增費使有效費用高於爆能值時
                # 退回差額；多 branch 只扣一次）
                # Step211：差額以打出時有效費用計，前置分支
                # 改 PP/費用不影響已鎖定的爆能段總付。
                diff = thresh - (_enhance_base_cost
                                 if _enhance_base_cost is not None
                                 else self._effective_cost(card))
                self.cur_pp[p] -= diff
                _enhance_paid = True
                self._dispatch_enhance_played(p, card)
            _faith_credit = 0
            # 線D15：死靈術條件已消耗影子，抵扣同分支
            # gain_graveyard 負值段，避免雙重消耗（同信仰）。
            _necro_credit = thresh if ctype == "necromancy" else 0
            if ctype == "faith":
                if not _grp_paid:
                    # 線JZ255：信仰值無累計上限（Nai定版），
                    # 消耗只夾下限0，不封頂。
                    self.faith_count[p] = max(
                        0, self.faith_count[p] - thresh)
                    # Step360 信仰儀器：faith 條件分支執行=完成1次
                    _fc = getattr(self, "faith_completions", None)
                    if _fc is not None:
                        _fc[p] += 1
                    if _grp_key:
                        _group_cond_paid.add(_grp_key)
                # 線B8：條件已消耗者抵扣同分支 gain_faith
                # 負值段，避免雙重消耗（條件+動作同寫 -N）。
                _faith_credit = thresh
            if act_cost:
                self.cur_pp[p] -= act_cost  # 策動扣費（條件通過後）
                _act_paid = True
            executed_count += 1
            if _once_key is not None:
                if _once_set is not None:
                    _once_set.add(_once_key)
                else:
                    self.once_per_turn_used.add(_once_key)
            if _seq_key is not None:
                self._seq_state[_seq_key] = _seq + 1

            # Step156：同一隨機目標快取（11052110 長居守墓人
            # 「使1張隨機死者從者獲得+2/+2與突進」同一張；
            # 後續 action 標 same_target_as_previous 時沿用
            # 本分支前一隨機選取，不再獨立抽選）。
            _prev_random_targets = []
            for act in br.get("actions", []):
                # 線C4：牌庫抽乾立即敗北，後續動作不結算
                if getattr(self, "_deck_out", None) is not None:
                    break
                # Step199：付費型 restore_pp 負值（瑟霏融合
                # 消耗 PP2 召喚實驗體）PP 不足時整段不發：
                # 只剩 1PP 融合不召喚、不扣 PP。
                # Step209（Nai）：信仰付費段不足時不給
                # 任務獎勵（後續 action 跳過），其餘分支
                # 照常發動。
                atype = act.get("action_type", "")
                val = int(act.get("value", 0) or 0)
                sec = int(act.get("secondary_value", 0) or 0)
                kw = act.get("keyword", "")
                target = act.get("target", "")
                if act.get("value_source"):
                    val = self._resolve_act_value(
                        act, p, card,
                        self_follower=self_follower)
                if act.get("secondary_source"):
                    # 線AU254：secondary 偏移（+X/+X 且 X=來源+N）；
                    # 線BT255：secondary 同含 value_divisor 除法
                    _sdiv = int(act.get("value_divisor", 1) or 1)
                    sec = int(act.get("secondary_base_value", 0)
                              or 0) + (self._metric(
                        act["secondary_source"], p, card,
                        self_follower=self_follower)
                        // (_sdiv if _sdiv > 0 else 1)) * (sec or 1)
                if act.get("target_count_source"):
                    act = {**act, "target_count": max(0, self._metric(
                        act["target_count_source"], p, card,
                        self_follower=self_follower))}
                # 線B8：付費檢查以解析後 val 為準（value_source
                # 負值原以原始 value 檢查，不足仍給獎勵）；
                # 信仰條件已消耗額抵扣同分支負值段。
                # 線D14：抵扣僅限自己信仰池，side=opp
                # 扣敵方信仰不得用自己條件消耗額抵扣。
                if atype == "gain_faith" and val < 0 \
                        and act.get("side") != "opp" \
                        and _faith_credit > 0:
                    _use = min(_faith_credit, -val)
                    val += _use
                    _faith_credit -= _use
                if atype == "gain_graveyard" and val < 0 \
                        and _necro_credit > 0 \
                        and act.get("side") != "opp":
                    _use = min(_necro_credit, -val)
                    val += _use
                    _necro_credit -= _use
                _faith_side = opp if act.get("side") == "opp" else p
                if atype == "gain_faith" and val < 0 \
                        and getattr(self, "faith_count",
                                    [0, 0])[_faith_side] < -val:
                    break
                _pp_side = opp if act.get("side") == "opp" \
                    or target == "opp_leader" else p
                if atype == "restore_pp" and val < 0 \
                        and self.cur_pp[_pp_side] < -val:
                    break

                def targets(default):
                    # Step156：沿用同分支前一隨機目標（仍在場
                    # 者）；無快取時退回正常解析。
                    if act.get("same_target_as_previous") and \
                            _prev_random_targets:
                        return [(s_, f_) for s_, f_ in
                                _prev_random_targets
                                if f_ in self.boards[s_]]
                    got = self._resolve_targets(
                        act, p, t_idx, chosen_opp, chosen_my,
                        self_follower, context_follower, default,
                        # Step102A：chosen_*_card 需執行中卡片身分
                        # （排除自身「其他卡片」）與 trigger（同
                        # trigger 獎勵分支啟發式用）。
                        executing_card=card, trigger=trigger,
                        # 線JU255B：exclude_chosen 以同分支前一
                        # 指定實體身分排除（死亡位移不誤排）。
                        exclude_follower=(
                            _prev_random_targets[0][1]
                            if act.get("exclude_chosen")
                            and _prev_random_targets else None))
                    # 線H28：chosen 目標亦快取（進化並給予其
                    # 【X】進化後攻防改變，啟發式重選可能換人）
                    if str(act.get("target", "")).startswith(
                            ("random_", "chosen_")) and got:
                        _prev_random_targets[:] = list(got)
                    return got

                if atype == "draw":
                    if target == "both_players":
                        # Step182：自己抽到的登記 just_added_hand
                        self._last_added_hand = \
                            self._draw_cards(p, val)
                        if getattr(self, "_deck_out",
                                   None) is None:
                            self._draw_cards(opp, val)
                    elif target == "opp_leader":
                        # Step182：只抽敵方時清登記，後續
                        # just_added_hand 不誤作用於舊登記卡
                        self._last_added_hand = []
                        self._draw_cards(opp, val)
                    else:
                        # Step158：自己抽到的卡登記
                        # _last_added_hand，供後續分支
                        # cost_reduce_hand target=just_added_hand
                        # 只減費剛抽到的卡（如蛻變的波流
                        # 超進化解禁回合抽2張消費-1）；此前
                        # draw 不登記，just_added 只涵蓋生成/
                        # 複製卡，抽牌減費無從表達。對手/雙方
                        # 抽牌不登記（語意為自己剛加入手牌）。
                        self._last_added_hand = \
                            self._draw_cards(p, val)
                elif atype == "draw_until":
                    # Step182：抽到的卡登記 just_added_hand
                    # Step225：逐張判定手牌張數——card_drawn
                    # 觸發生成/捨棄會改變手牌，預算張數一次
                    # 算死會超抽或少抽。
                    # 線D23：target 敵方/雙方原遺失只抽自己；
                    # 比照 draw 依 target 選邊，雙方先自己
                    # 後敵方，just_added 只登記自己抽到的。
                    _du = []
                    _sides = ([p, opp] if target == "both_players"
                              else [opp] if target == "opp_leader"
                              else [p])
                    for _side in _sides:
                        while len(self.hands[_side]) < min(
                                val, MAX_HAND) and \
                                getattr(self, "_deck_out",
                                        None) is None:
                            _one = self._draw_cards(_side, 1)
                            if not _one:
                                break
                            if _side == p:
                                _du.extend(_one)
                    self._last_added_hand = _du
                elif atype == "draw_then_summon_drawn":
                    # Step99E（11014120 播撒生命的異種）：抽 1 張；
                    # 若為精靈（class_id==1，可由 filter_class_id
                    # 覆寫）從者卡，召喚到戰場（不觸發入場曲，
                    # 觸發進場類能力，與 summon_from_deck 同例）；
                    # 否則留手牌。發動 2 次時同一分支內寫 2 次
                    # （每次獨立抽牌、獨立判定；value=每寫一次
                    # 的抽牌張數，預設 1）。手牌滿/牌庫空時未抽
                    # 到卡，不發動、不報錯（官網 Q&A：手牌滿時
                    # 抽到的卡消失，不召喚）；戰場滿時精靈從者
                    # 留手牌（官網 Q&A）。以 _draw_cards 回傳值
                    # 判定剛抽到的卡（_last_drawn 會被巢狀抽牌
                    # 覆寫，見 _draw_cards 說明）。
                    self._last_summoned = []
                    for _dc in self._draw_cards(p, max(0, val)):  # 線B11
                        if self._normalized_card_type(
                                _dc) != "follower":
                            continue
                        _want_class = self._filter_int(
                            act.get("filter_class_id"))
                        if _want_class < 0:
                            _want_class = 1  # 預設精靈
                        _have = next(
                            (_dc[k] for k in (
                                "class_id", "clan", "class",
                                "raw_class")
                             if _dc.get(k) is not None), None)
                        try:
                            _is_want = int(_have) == _want_class
                        except (TypeError, ValueError):
                            _is_want = False
                        if not _is_want:
                            continue
                        if self._board_full(p):
                            continue  # 戰場滿：留手牌
                        _idx = next(
                            (i for i, c in enumerate(self.hands[p])
                             if c is _dc), None)
                        if _idx is None:
                            continue  # 已不在手牌（巢狀效果移走）
                        self.hands[p].pop(_idx)
                        new_f = Follower(
                            self._reset_cost_mods(dict(_dc)),
                            summon_sick=True)
                        self.boards[p].append(new_f)
                        self._last_summoned.append(new_f)
                        self._record_follower_entered(p, new_f)
                elif atype == "discard_hand":
                    # Step87：filter 全面過濾（名稱/特徵/類型/費用/
                    # 職業）。Step161：指定捨棄（玩家選擇）以啟發式
                    # 捨費用最高（最卡手）者，同費用 rng；僅
                    # random_choice（卡文明示隨機捨棄）才 rng 選牌。
                    # 舊版無 filter 一律隨機，指定捨棄誤捨關鍵低費卡。
                    # val>=99 或 value_source 手牌數 = 全部。
                    sides = ([p, opp] if target == "both_players"
                             else [opp] if target == "opp_leader"
                             else [p])
                    # Step199：雙邊/敵方捨棄計數一併歸零，
                    # 不漏敵方、不跨效果累積
                    # 線E9：discarded 連鎖捨棄不重置計數，
                    # 累計本次結算總捨棄數。
                    if not getattr(self,
                                   "_in_discarded_trigger",
                                   False):
                        for _s in sides:
                            self.last_discarded_count[_s] = 0
                            if hasattr(self, "last_discarded_spell_count"):
                                self.last_discarded_spell_count[_s] = 0
                    for side in sides:
                        # 延後清單5：先快照待捨集合，discarded
                        # 觸發加回手牌的卡不在快照內，不重捨
                        # （捨棄全部 value=9 連鎖重捨修正）。
                        _snapshot = {id(c) for c in
                                     self.hands[side]}
                        for _ in range(val):
                            pool = [i for i, c in enumerate(
                                self.hands[side])
                                if id(c) in _snapshot
                                and self._card_filter_ok(act, c)
                                and c is not card]
                            if not pool:
                                # 全部捨棄含自身觸發卡不在手牌，
                                # pool 空即結束
                                break
                            if act.get("random_choice"):
                                idx = pool[self.rng.randrange(
                                    len(pool))]
                            else:
                                idx = self._pick_hand_sacrifice(
                                    side, pool, for_discard=True)
                            self._discard_card_at(side, idx)
                elif atype == "banish_hand":
                    # Step91：手牌消失（90061140 地害之兔）：從手牌
                    # 移除，不進墓地、不觸發 discarded；選取消費
                    # 最低者，同費用隨機（rng 近似玩家選擇）。
                    # val>=99 = 全部（比照 discard_hand 語意）。
                    for _ in range(val):
                        pool = [i for i, c in enumerate(self.hands[p])
                                if self._card_filter_ok(act, c)
                                and c is not card]
                        if not pool:
                            break
                        # 線B226：「消費最低」指當下有效費用
                        # （含手牌減費/增幅減費），非印刷費用
                        # ——原以印刷費用選，5費減至0者反被
                        # 1費卡擠掉。原始消費另有明文。
                        _min_cost = min(
                            self._effective_cost(self.hands[p][i])
                            for i in pool)
                        _cand = [i for i in pool if
                                 self._effective_cost(
                                     self.hands[p][i]) == _min_cost]
                        self.hands[p].pop(
                            _cand[self.rng.randrange(len(_cand))])
                elif atype == "shuffle_hand_to_deck":
                    # Step87 指定返回近似：選費用最高（最卡手）者
                    # Step99 D1：記錄本次實際洗回張數（仿
                    # discard_hand/last_discarded_count：先歸零
                    # 再計實際 pop 數；手牌不足 val 時以實際數為
                    # 準，供後續 draw 以 value_source=
                    # last_shuffled_count 抽取同數）。
                    self.last_shuffled_count[p] = 0
                    for _ in range(val):
                        pool = [i for i, c in enumerate(self.hands[p])
                                if self._card_filter_ok(act, c)
                                and c is not card]
                        if not pool:
                            break
                        # 線JS3：random_choice（卡文明示隨機
                        # 返回，如 10561310/10563210/10564120）
                        # 以 rng 真隨機選牌；原一律選費用最高
                        # 者，隨機語意遺失。指定返回維持啟發式。
                        idx = (pool[self.rng.randrange(len(pool))]
                               if act.get("random_choice")
                               else self._pick_hand_sacrifice(
                                   p, pool))
                        _shuf = dict(self.hands[p].pop(idx))
                        _shuf["_restore_buff_base"] = True
                        self.decks[p].append(
                            self._reset_cost_mods(_shuf))
                        self.last_shuffled_count[p] += 1
                    # Step211：無卡洗回時不洗牌庫（不打亂已知牌序）
                    if self.last_shuffled_count[p] > 0:
                        self.rng.shuffle(self.decks[p])
                elif atype == "dmg_face":
                    if target == "my_leader":
                        self._damage_leader(p, val)
                    elif target == "both_leaders":
                        self._damage_leader(p, val)
                        self._damage_leader(opp, val)
                    elif target == "lowest_hp_leaders":
                        # 線JP255：生命值最低的全部主戰者（同血皆受）
                        _low = min(self.hp[p], self.hp[opp])
                        for _s in (p, opp):
                            if self.hp[_s] == _low:
                                self._damage_leader(_s, val)
                    else:
                        self._damage_leader(opp, val)
                    # Step111B：潛行從者以能力對敵方主戰者造成
                    # 傷害後解除（法術來源 self_follower 為 None，
                    # 不受影響）。
                    if val > 0 and target != "my_leader" \
                            and self_follower is not None:
                        self_follower.lose_ambush()
                        # Step212（Nai）：吸血能力傷害亦回復，
                        # 回復量看從者攻擊力。
                        if getattr(self_follower, "drain", False):
                            self._heal_leader(
                                p, self_follower.atk)
                elif atype in ("dmg_follower", "dmg_all_opp"):
                    # 線JO255：指定敵從者或主戰者，t_idx=1 主戰者
                    if target == "chosen_opp_follower_or_leader" \
                            and t_idx == 1:
                        self._damage_leader(opp, val)
                        continue
                    default = ("all_opp_followers" if atype == "dmg_all_opp"
                               else "chosen_opp_follower")
                    _dealt = False
                    _sim_owner = self._begin_simultaneous_damage()
                    _dmg_targets = targets(default)
                    if target == "random_other_follower_or_leader":
                        # 線JQ255：隨機其他從者或任一主戰者（威猛戰車）
                        _pool = [(s, f) for s in (p, opp)
                                 for f in self.boards[s]
                                 if f.hp > 0 and f is not self_follower]
                        _pool += [(p, None), (opp, None)]
                        _pick = _pool[self.rng.randrange(len(_pool))]
                        if _pick[1] is None:
                            self._damage_leader(_pick[0], val)
                            _dealt = val > 0 and _pick[0] == opp
                            _dmg_targets = []
                        else:
                            _dmg_targets = [_pick]
                    for _side, f in _dmg_targets:
                        _d = self._damage_follower(_side, f, val)
                        _dealt = _dealt or (_side == opp and _d > 0)
                        # Step212（Nai）：必殺能力傷害亦破壞
                        # 對方從者（僅從者之間）。
                        if _d > 0 and _side == opp \
                                and self_follower is not None \
                                and getattr(self_follower,
                                            "bane", False) \
                                and not self._is_invincible(
                                    _side, f) \
                                and not getattr(
                                    f,
                                    "cannot_be_destroyed_by_effects",
                                    False):
                            f.hp = 0
                    self._flush_simultaneous_damage(_sim_owner)
                    if _dealt and self_follower is not None \
                            and getattr(self_follower,
                                        "drain", False):
                        self._heal_leader(p, self_follower.atk)
                    # Step111B：潛行從者以能力對敵方從者造成傷害後解除。
                    if _dealt and self_follower is not None:
                        self_follower.lose_ambush()
                    self._cleanup_dead_both(p)
                elif atype == "heal":
                    # Step169：opp/both 回復亦分派該方
                    # leader_healed（統一走 _heal_leader）
                    if target in ("", "my_leader"):
                        self._heal_leader(p, val)
                    elif target == "opp_leader":
                        self._heal_leader(opp, val)
                    elif target == "both_leaders":
                        self._heal_leader(p, val)
                        self._heal_leader(opp, val)
                    else:
                        for _side, f in targets("chosen_my_follower"):
                            # Step193：回復不得反扣（hp>max_hp
                            # 時維持）；負值維持原扣血語意
                            f.hp = (max(f.hp, min(f.max_hp,
                                                  f.hp + val))
                                    if val > 0 else
                                    min(f.max_hp, f.hp + val))
                        # Step199：負值回復致 hp<=0 立即清理，
                        # 不留殭屍從者佔格/守護。
                        self._cleanup_dead_both(p)
                elif atype == "ramp":
                    # 線G12：side=opp 作用敵方；max_pp 夾
                    # 0..10（負值不使上限變負）
                    _side = opp if act.get("side") == "opp" \
                        or target == "opp_leader" else p
                    self.max_pp[_side] = max(
                        0, min(10, self.max_pp[_side] + val))
                elif atype == "restore_pp":
                    # Step193：Bonus PP 使 cur_pp 可為 max+1，
                    # 回復截斷不得反扣回 max_pp；已超上限
                    # 維持不變，未超者回復至上限為止
                    _side = opp if act.get("side") == "opp" \
                        or target == "opp_leader" else p
                    if val > 0:
                        self.cur_pp[_side] = max(
                            self.cur_pp[_side],
                            min(self.max_pp[_side],
                                self.cur_pp[_side] + val))
                    else:
                        self.cur_pp[_side] = max(
                            0, self.cur_pp[_side] + val)
                elif atype == "reduce_opp_pp":
                    # Step23: 下回合 PP 鎖定（原永久扣 max_pp 嚴重高估）
                    self._ensure_state()
                    self.pp_lock_next[opp] += max(0, val)  # 線G12 負值不反增 PP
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
                        # 線C11：手牌 hp 下限1（同 buff_hand）
                        card["hp"] = max(1, int(
                            card.get("hp", 0) or 0) + sec)
                    for _side, f in _got:
                        _old = (f.atk, f.hp, f.max_hp)
                        f.atk = max(0, f.atk + val)
                        f.hp += sec
                        f.max_hp = max(1, f.max_hp + sec)
                        if f.hp > f.max_hp and sec < 0:
                            f.hp = f.max_hp
                        if act.get("duration") not in (
                                "", "permanent", None):
                            # Step209：記實際套用差額（clamp 後），
                            # 到期還原不多還（1攻-2到期原變2攻）
                            # 線B9：opp/next 軌第四欄標記，
                            # 只在持有者回合結束到期（原未登記
                            # 變永久增益）
                            f.temp_buffs.append((
                                f.atk - _old[0], f.hp - _old[1],
                                f.max_hp - _old[2],
                                # 線C11：next 且授予於持有者
                                # 回合中先撐一次自己回合結束；
                                # 敵方回合中授予者下個自己
                                # 回合結束即到期（True）。
                                # 未知 duration 保守本回合。
                                "next" if act.get("duration")
                                == "until_next_turn_end"
                                and _side == self.active
                                else True if act.get("duration")
                                in ("until_opp_end_of_turn",
                                    "until_end_of_opponent_turn",
                                    "until_next_turn_end")
                                and (_side != p or act.get(
                                    "duration")
                                    == "until_next_turn_end")
                                else False if act.get("duration")
                                in ("until_opp_end_of_turn",
                                    "until_end_of_opponent_turn")
                                else None))
                        if (val > 0 or sec > 0) and f.hp > 0:
                            self.execute_compiled_branches(
                                f.card_data, trigger="self_buffed",
                                owner=_side, self_follower=f)
                    self._cleanup_dead_both(p)
                elif atype in ("destroy_opp_follower", "destroy_follower"):
                    # Step102A：chosen_*_card 可解析出護符實體
                    # （dict）；依實體類型分派——護符走單體護符破壞
                    # 路徑（謝幕曲/進墓地/旗標），從者走既有路徑。
                    _own_amulet_destroyed = False
                    for _side, f in targets("chosen_opp_follower"):
                        if self._is_amulet_target(f):
                            # Step137：土之印護符不能被能力破壞
                            if self._is_earth_sigil_card(
                                    f.get("card")):
                                continue
                            if self._destroy_amulet_entity(_side, f) \
                                    and _side == p:
                                _own_amulet_destroyed = True
                            continue
                        # Step75：超進化者於控制者回合不被能力
                        # 破壞（官方規則；Step72B 註解有誤）。
                        if not getattr(
                                f, "cannot_be_destroyed_by_effects",
                                False) and not self._is_invincible(
                                _side, f):
                            f.hp = 0
                    self._cleanup_dead_both(p)
                    # Step99A：破壞的是從者，指定目標不是自己
                    # 的護符卡（target_is_my_amulet 讀取；置於
                    # cleanup 之後，巢狀謝幕曲不覆寫——見
                    # execute_compiled_branches 入口/出口說明）。
                    # Step102A：破壞自己護符實體時為 True。
                    self._last_target_is_my_amulet[p] = \
                        _own_amulet_destroyed
                elif atype == "banish_follower":
                    for side, f in targets("chosen_opp_follower"):
                        # Step102A：chosen_*_card 可解析出護符實體：
                        # 單體放逐——不進墓地、不觸發謝幕曲
                        # （官方「消失」）；放逐不更新
                        # _last_vanished_opp_follower（從者專用）。
                        # Step136：經 _banish_amulet_entity，
                        # 同步證據數、清策動佇列、觸發該卡
                        # banished 分支與雙方消失觸發。
                        if self._is_amulet_target(f):
                            # Step137：土之印不能被對手能力指定
                            if side != p and \
                                    self._is_earth_sigil_card(
                                        f.get("card")):
                                continue
                            self._banish_amulet_entity(side, f)
                            continue
                        if f in self.boards[side]:
                            self._vanish_follower(side, f)
                elif atype == "mark_vanish":
                    # Step99 D1（10704110 特別註記目標‧赫萊
                    # 哈妮）：使交戰對象獲得「無法攻擊從者或
                    # 主戰者」與「自己的回合結束時，使這張卡片
                    # 消失」。預設 target="attacker"，即 strike/
                    # clash 的 context_follower（交戰對象）。
                    # cannot_attack 不經 temp_keywords：若以
                    # gain_keyword + until_end_of_turn 授予，
                    # 攻擊者回合結束的 remove_temp_effects 會
                    # 提前清除，被標記者在其自己回合仍須無法
                    # 攻擊；改以 vanish_at_own_turn_end 旗標綁
                    # 定生命週期——持有者回合結束時由 step()
                    # action 158 連同 cannot_attack 一併以消失
                    # 終結（消失本身即移除該從者，無殘留）。
                    # 沉默會清 cannot_attack（silence() 語意），
                    # 但 vanish 旗標保留，回合結束仍消失。
                    for _side, f in targets("attacker"):
                        f.cannot_attack = True
                        f.vanish_at_own_turn_end = True
                elif atype == "bounce_follower":
                    # Step182：回自己手牌者登記 just_added_hand；
                    # 回敵方手牌/滿手消失/離場消失皆不登記
                    # （先清空，舊登記不殘留誤作用）。
                    _bounced_own = []
                    for side, f in targets("chosen_opp_follower"):
                        if self._is_amulet_target(f):
                            # 線A8：土之印不能被對手能力指定
                            # （回手同放逐；線C5 護符回手漏擋）
                            if side != p and \
                                    self._is_earth_sigil_card(
                                        f.get("card")):
                                continue
                            # 線C5：護符回持有者手牌
                            _card = f.get("card") or {}
                            # 線D12：滿手回手護符消失，觸發
                            # banished/雙方監視（原靜默移除）
                            if len(self.hands[side]) >= MAX_HAND:
                                self._banish_amulet_entity(side, f)
                                continue
                            if self._remove_amulet_entity(side, f):
                                if self._is_evidence_card(_card):
                                    self._sync_evidence_count(
                                        side, force=True)
                                if self._is_earth_sigil_card(
                                        _card):
                                    self._sync_earth_sigils(
                                        side, force=True)
                                if len(self.hands[side]) < MAX_HAND:
                                    _bc = self._restore_alt_form(
                                        self._stamp_skybound(
                                            self._reset_cost_mods(
                                                dict(_card)), side))
                                    self.hands[side].append(_bc)
                                    self._fire_left_field(
                                        side, _card)
                                    if side == p:
                                        _bounced_own.append(_bc)
                            continue
                        # 線H23：謝幕曲回手自身——自身已離場，
                        # 仍回手（墓地/影子已於破壞時登記，
                        # 不回滾）；滿手直接不回，不發消失監視。
                        _lw_self = (f is self_follower
                                    and trigger == "last_words"
                                    and f not in self.boards[side])
                        if f not in self.boards[side] \
                                and not _lw_self:
                            continue
                        if not _lw_self:
                            self.boards[side].remove(f)
                        # Step189 Nai 確認：「離場消失」指血量
                        # 歸 0 時消失，返回手牌不消失、照常回手。
                        # Step165：手牌已滿（9 張）時返回手牌者
                        # 亦消失（官方手牌上限規則），不進墓地、
                        # 不計影子、不留身分供已破壞池複製——
                        # 舊版塞 graveyard 與其他加入手牌路徑
                        # （add_to_hand/copy/tutor 滿手直接不加入）
                        # 不一致，且回手不是破壞。消失依 banish
                        # 路徑登記快照並分派雙方消失觸發。
                        if len(self.hands[side]) >= MAX_HAND:
                            if not _lw_self:
                                self._vanish_follower(side, f)
                        else:
                            _back = dict(f.card_data)
                            _back["_restore_buff_base"] = True
                            _back_card = self._stamp_skybound(
                                self._reset_cost_mods(_back), side)
                            self.hands[side].append(_back_card)
                            if not _lw_self:
                                self._fire_left_field(
                                    side, f.card_data, f)
                            if side == p:
                                _bounced_own.append(_back_card)
                    self._last_added_hand = _bounced_own
                elif atype == "transform_follower":
                    # 線AE254：(1) 指定戰場任意卡（chosen_*_card）
                    # 可變身護符實體——舊版 targets 回護符 dict
                    # 後以 boards 成員判定跳過，靜默無效。護符
                    # 變身不觸發謝幕曲/消失（變身≠破壞/消失），
                    # 證據/土印計數依剩餘實體同步。(2) source=
                    # deck_copy/opp_deck_copy：變身為牌堆隨機
                    # 從者卡的複製（複製不移除牌堆真卡、每名
                    # 目標獨立隨機、身分重置費用修正/進化/沉默，
                    # 如壯美明越花全體變身）。牌堆無從者時不變身。
                    for side, f in targets("chosen_opp_follower"):
                        _is_amulet = isinstance(f, dict)
                        if _is_amulet:
                            if f not in self.amulet_entities[side]:
                                continue
                        elif f not in self.boards[side]:
                            continue
                        if act.get("source") in (
                                "deck_copy", "opp_deck_copy"):
                            _deck = self.decks[
                                opp if act.get("source")
                                == "opp_deck_copy" else p]
                            _pool = [c for c in _deck
                                     if self._normalized_card_type(c)
                                     == "follower"
                                     and self._card_filter_ok(act, c)]
                            if not _pool:
                                continue
                            tpl = self._fresh_hand_copy(
                                _pool[self.rng.randrange(
                                    len(_pool))], side)
                            for _k in ("evolved", "super_evolved",
                                       "silenced",
                                       "_entered_field",
                                       "_instance_uid"):
                                tpl.pop(_k, None)
                        else:
                            tpl = self._token_template(
                                act, val, kw, "變身衍生物")
                        new_f = Follower(tpl, summon_sick=True)
                        # Step211（推翻 Step72B，pending-batch 查證）：
                        # WB 術語表「変身する」不繼承受傷/效果/
                        # 本回合攻擊・策動狀態；變身為從者後下
                        # 一回合才能攻擊，疾馳/突進依新形態例外
                        # （Follower 初始化已依新形態關鍵字算
                        # can_attack/can_face）。站場未攻擊者變身
                        # 普通形態不可攻擊；已攻擊者變身疾馳可再攻。
                        new_f.entered_this_turn = True
                        new_f.entered_recorded = getattr(
                            f, "entered_recorded", False)
                        new_f.attacked_this_turn = False
                        new_f.acted_this_turn = False
                        if _is_amulet:
                            _acard = f.get("card") or {}
                            _was_ev = self._is_evidence_card(_acard)
                            _was_sig = self._is_earth_sigil_card(
                                _acard)
                            self._remove_amulet_entity(side, f)
                            if _was_ev:
                                self._sync_evidence_count(
                                    side, force=True)
                            if _was_sig:
                                self._sync_earth_sigils(
                                    side, force=True)
                            self.boards[side].append(new_f)
                        else:
                            idx = self.boards[side].index(f)
                            self.boards[side][idx] = new_f
                elif atype == "transform_hand_card":
                    # Step99E（10602210 蒙受侵略的世界，護符策動）：
                    # 指定 1 張自己手牌中的卡片，原地改寫為敵方
                    # 牌堆隨機 1 張卡的複製（身分/費用/攻血/
                    # 效果皆以原卡為準；複製不移除敵方牌堆真卡；
                    # 隨機用 sim rng）。敵方牌堆為空、手牌為空
                    # （官網 Q&A：手牌 0 張仍可策動，無效果）、
                    # 無符合 filter 的手牌時皆不發動、不報錯。
                    # 手牌指定語意：ACTION_SIZE 編碼無手牌指定槽
                    # （t_idx 只編戰場目標；tutor/cost_reduce_hand/
                    # discard_hand 皆以 filter+rng/費用啟發選牌），
                    # 故以 filter 過濾後取印刷費用最低者（同費用
                    # rng 隨機，仿 banish_hand/fuse「犧牲最廉價
                    # 者」近似玩家選擇——變身即捨棄原卡，低費者
                    # 損失最小）；無 filter 時同樣取最低費者。
                    # value=變身張數（預設 1；已變身者不再重選）。
                    _opp_deck = list(self.decks[opp])
                    # Step182：變身成功者累積登記；無敵牌堆/
                    # 無可變身手牌時清空，舊登記不殘留。
                    _transformed = []
                    if _opp_deck:
                        _done_idx = set()
                        # 線B226：明文 value=0/value_source
                        # 解析為 0 不變身（原 max(1,val) 仍
                        # 變 1 張，同線D11 召喚守衛）；缺欄位
                        # 維持預設 1。
                        for _ in range(
                                max(0, val) if (
                                    act.get("value_source")
                                    or "value" in act) else 1):
                            _pool = [i for i, c in enumerate(
                                self.hands[p])
                                if i not in _done_idx
                                and c is not card
                                and self._card_filter_ok(act, c)]
                            if not _pool:
                                break
                            _idx = self._pick_hand_sacrifice(
                                p, _pool)
                            _chosen = _opp_deck[self.rng.randrange(
                                len(_opp_deck))]
                            _nc = self._fresh_hand_copy(_chosen, p)
                            self.hands[p][_idx] = _nc
                            _done_idx.add(_idx)
                            # 變身後的手牌登記 _last_added_hand
                            # （與 copy_to_hand 同例，供同分支
                            # cost_reduce_hand just_added_hand 命中）
                            _transformed.append(_nc)
                    self._last_added_hand = _transformed
                elif atype == "transform_same_name_hand_deck":
                    # 線JT255B（10741310 厭倦的睥睨）：自己手牌與
                    # 牌堆中全部 filter_name（缺省=執行中卡名）同名
                    # 卡變身為 token_name 新形態（焦龍的午睡 3費
                    # 法術，identity/effects 由 _generated_card 依
                    # override 承載）。執行中卡本身除外（打出中的
                    # 那張不變身）；每張獨立生成不共享 dict；手牌
                    # 變身者登記 _last_added_hand 供同分支後續作用。
                    _src_name = (act.get("filter_name")
                                 or card.get("name"))
                    _transformed = []
                    for _zone in (self.hands[p], self.decks[p]):
                        for _i, _c in enumerate(_zone):
                            if _c is card or \
                                    _c.get("name") != _src_name:
                                continue
                            _nc = self._generated_card(
                                {"token_name":
                                 act.get("token_name"),
                                 "filter_type":
                                 act.get("filter_type")
                                 or "spell"}, card)
                            _zone[_i] = _nc
                            if _zone is self.hands[p]:
                                _transformed.append(_nc)
                    self._last_added_hand = _transformed
                elif atype == "transform_self_in_hand":
                    # Step99B：手牌/出牌前變身（90073110 破滅α
                    # 的 hand_fusion、90071210/20 核的
                    # hand_fused_as_material 分支用）：原地改寫
                    # 執行中卡片 dict 本身為 token_name 形態
                    # （身分/身材/關鍵字/effects_v2 取自 token
                    # 模板；融合記錄 fused_count/cost_sum/kinds
                    # 跟隨新形態）。呼叫端須傳入自有 dict
                    # （step 自動融合已 dict(card) 複製；素材路徑
                    # 由 _fuse_material_side_effect 複製）。
                    # 場上從者變身仍用 transform_follower：本
                    # action 不改 Follower 實例欄位（atk/hp/
                    # name），在場上用會造成 dict 與實例不一致。
                    # target 欄位忽略，一律作用於執行中卡片。
                    _tpl = self._token_template(act, val, kw,
                                                "變身衍生物")
                    for _k in ("fused_count", "fused_cost_sum"):
                        if _k in card:
                            _tpl[_k] = card[_k]
                    if "fused_kinds" in card:
                        _tpl["fused_kinds"] = list(
                            card["fused_kinds"])
                    # 線M254：變身模板缺職業/特徵時沿用原卡
                    # 身分（核→進攻/堡壘、α→Ω 同職業同特徵），
                    # 回手/再融合判定不遺失
                    for _k in ("class_id", "tribes"):
                        if _k not in _tpl and card.get(_k):
                            _tpl[_k] = (list(card[_k])
                                        if _k == "tribes"
                                        else card[_k])
                    card.clear()
                    card.update(_tpl)
                elif atype == "steal_follower":
                    for side, f in targets("chosen_opp_follower"):
                        if side != opp or f not in self.boards[opp]:
                            continue
                        if not self._board_full(p):
                            self.boards[opp].remove(f)
                            # 線D226：奪取為新進場，疾馳/突進例外
                            # 比照召喚/複製/變身（原無條件清攻擊權，
                            # 疾馳被奪不可打臉、突進不可攻擊）。
                            _storm, _rush = f._storm_rush_state()
                            f.can_attack = _storm or _rush
                            f.can_face = _storm
                            # 線A9：奪取為新進場，攻擊預算重置
                            # （原繼承前控制者 attacks_used/
                            # attacked 殘留，授予雙重攻擊可
                            # 借舊預算在奪取當回合攻擊）。
                            f.attacks_used = 0
                            f.attacked_this_turn = False
                            # 線A226：奪取未在本回合進化，
                            # 不繼承進化攻擊權
                            f.evo_attack_this_turn = False
                            f.extra_attack_used = False
                            f.entered_this_turn = True
                            self.boards[p].append(f)
                            # Step209（Nai）：奪取進自己場上
                            # 計連携/協作（同物異名，雙方
                            # 各自計數），進場監視觸發。
                            # 線C8：走統一進場登記——自身
                            # self_entered/同名歷史/創造物
                            # 種類一併登記（原僅手動計連携
                            # +監視，自身進場效果漏發）。
                            # 線D16：授予分支只屬原實例
                            # （見 granted_branches 說明：
                            # 奪取後不繼承），原同實例移動
                            # 殘留授予謝幕曲等。
                            f.granted_branches = []
                            # 線AD254：暫時奪取（duration=
                            # until_end_of_turn）記歸還方，
                            # 回合結束歸還；永久奪取清舊標記
                            # （暫奪後再被永久奪取不歸還）。
                            f.temp_steal_return_to = (
                                opp if act.get("duration")
                                == "until_end_of_turn" else None)
                            f.entered_recorded = False
                            self._record_follower_entered(
                                p, f, via="奪取")
                elif atype == "summon_follower" and (
                        # 線I254/Y254：已知護符 token 即使舊資料/
                        # compile 缺 filter_type 亦登記護符實體，
                        # 不建成 1/1 從者
                        act.get("filter_type") in (
                            "amulet", "countdown_amulet")
                        or act.get("token_name")
                        in AMULET_SUMMON_MAP
                        or act.get("token_name") in (
                            "神域的物證", "理想鄉‧尼坎赫亞",
                            "理想鄉·尼坎赫亞",
                            "理想郷・ニーゲルヘリア",
                            "大地之魔片", "大地の魔片",
                            "Magic Sediment",
                            # 線JO255：未來/過往之核護符 token
                            "未來之核", "過往之核")):
                    # 線Y254：具名證據/土之印護符召喚不依賴
                    # filter_type（舊版僅神域的物證特例，大地
                    # 之魔片/理想鄉被召喚成 1/1 從者）。
                    # Step87 護符衍生物召喚（如神域的物證）：
                    # 登記護符實體而非從者；證據護符策動抽1、
                    # 證據-1（官網原文）
                    side = opp if act.get("side") == "opp" else p
                    # 線D11：secondary_source 解析<=0/明確負數
                    # 不召喚；缺欄位 sec=0 維持預設1。
                    for _ in range(
                            max(0, sec) if (
                                act.get("secondary_source")
                                or sec != 0) else 1):
                        amulet_card = {
                            "id": "token_amulet",
                            "name": act.get("token_name") or "護符",
                            "type": "amulet", "cost": int(
                                act.get("filter_cost", 1)
                                if int(act.get("filter_cost", -1)) >= 0
                                else 1),
                            "atk": 0, "hp": 0, "keywords": [],
                            "tribes": (
                                [21] if act.get("token_name") in (
                                    "神域的物證",
                                    "理想鄉‧尼坎赫亞",
                                    "理想鄉·尼坎赫亞",
                                    "理想郷・ニーゲルヘリア")
                                else [8] if act.get(
                                    "token_name") in (
                                        "大地之魔片", "大地の魔片",
                                        "Magic Sediment")
                                else []),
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
                                    if act.get("token_name") in (
                                        "神域的物證",
                                        "理想鄉‧尼坎赫亞",
                                        "理想鄉·尼坎赫亞",
                                        "理想郷・ニーゲルヘリア")
                                    else []),
                                "is_earth_sigil": act.get(
                                    "token_name") in (
                                        "大地之魔片", "大地の魔片",
                                        "Magic Sediment")},
                        }
                        if act.get("token_name") in (
                                "理想鄉‧尼坎赫亞",
                                "理想鄉·尼坎赫亞",
                                "理想郷・ニーゲルヘリア"):
                            # 線Y254：消失回復2（override
                            # 11003210），召喚版同帶 banished。
                            amulet_card["effects_v2"][
                                "branches"].insert(0, {
                                    "trigger": "banished",
                                    "condition_type": "none",
                                    "actions": [{
                                        "action_type": "heal",
                                        "value": 2,
                                        "target": "my_leader"}]})
                        _am = AMULET_SUMMON_MAP.get(
                            act.get("token_name") or "")
                        if _am is not None:
                            amulet_card["effects_v2"] = copy.deepcopy(
                                _am["effects_v2"])
                            # Step149：具名護符官方費用（黑/白之章
                            # 3費，原預設1費誤計原始消費條件）
                            if _am.get("cost") is not None:
                                amulet_card["cost"] = int(_am["cost"])
                            # 線K254：關鍵字同步到卡頂層（月影
                            # 指環光紋原只在 effects_v2，指定
                            # 過濾/顯示讀頂層 keywords 時遺失）
                            amulet_card["keywords"] = list(
                                amulet_card["effects_v2"].get(
                                    "keywords") or [])
                            if "light_rune" in \
                                    amulet_card["keywords"]:
                                amulet_card["light_rune"] = True
                                amulet_card["effects_v2"][
                                    "light_rune"] = True
                        # 線N254：具名召喚護符補本體 effects
                        # （策動分支/target_mode）；召喚不觸發
                        # 入場曲，fanfare 分支去除（同
                        # AMULET_SUMMON_MAP 語意）。查無本體
                        # 維持原 branches（神域特例/空）。
                        _fx = (_override_amulet_effects(
                            act.get("token_name"))
                            if _am is None else None)
                        if _fx is not None:
                            _fx["branches"] = [
                                b for b in _fx.get("branches") or []
                                if b.get("trigger") != "fanfare"]
                            amulet_card["effects_v2"] = _fx
                            amulet_card["keywords"] = list(
                                _fx.get("keywords") or [])
                        # Step136：經 _enter_amulet_entity 登記；
                        # 神域的物證進場使舊證據護符合併消失、
                        # 證據數合計（+1），不再自由計數 +1；
                        # 滿場但有舊證據護符騰格時仍可進場。
                        if self._enter_amulet_entity(
                                side, amulet_card,
                                countdown=(
                                    _am["countdown"]
                                    if _am is not None
                                    else None)) is None:
                            self._note_overflow_vanish(
                                side, amulet_card.get("name"),
                                "召喚護符")
                            continue
                        # 線AM254：無策動分支護符（海賊旗等
                        # 召喚表）不入 pending_act 佇列污染
                        if any(br.get("trigger") == "act"
                               for br in (amulet_card.get(
                                   "effects_v2") or {}).get(
                                       "branches", [])):
                            self.pending_act[side].append(
                                amulet_card)
                elif atype == "summon_follower":
                    side = opp if act.get("side") == "opp" else p
                    count = max(0, sec) if (
                        act.get("secondary_source")
                        or sec != 0) else 1  # 線D11
                    if act.get("token_names"):  # 線JQ255/GX255
                        act = dict(act)
                        _tn = list(act["token_names"])
                        act["token_name"] = _tn[self.rng.randrange(len(_tn))]
                    tpl = self._token_template(act, val, kw, "衍生物")
                    if act.get("token_name") and card.get("name") \
                            and act["token_name"] == card["name"]:
                        # 線JS3：召喚同名複本保留來源身分
                        # （10562110 聖騎士 8費/主教/守護/
                        # 入場曲；原 token 模板缺費用/職業/
                        # 效果，回手重打落佔位）。比照
                        # _generated_card 同名自複製；明文
                        # 身材（value/hp_value）仍優先於
                        # 來源攻防，費用修正重置。
                        _src = self._reset_cost_mods(
                            self._copy_card_dict(card))
                        if card.get("alt_form"):
                            # 線KK255：結晶護符謝幕曲召喚本體
                            # ——來源 effects_v2 已換成替代
                            # 分支（謝幕曲召喚自己），整份複
                            # 製使本體繼承護符謝幕曲無限重
                            # 生（月兔妖連攻四次，Nai 回放）。
                            # 身分欄位照來源、費用回印刷費、
                            # 效果/關鍵字以覆寫本體為準（無
                            # 覆寫維持 token 模板，不臆測）。
                            for _k in ("id", "card_id",
                                       "class_id", "clan",
                                       "class", "tribes",
                                       "target"):
                                if _src.get(_k) is not None:
                                    tpl[_k] = _src[_k]
                            if _src.get("original_cost") \
                                    is not None:
                                tpl["cost"] = _src[
                                    "original_cost"]
                            tpl["type"] = "follower"
                            _entry = find_override_by_name(
                                act["token_name"])
                            if _entry:
                                _fx = apply_override(
                                    {}, _entry)
                                tpl["effects_v2"] = _fx
                                tpl["keywords"] = list(
                                    _fx.get("keywords")
                                    or [])
                        else:
                            for _k in ("id", "card_id", "cost",
                                       "class_id", "clan",
                                       "class", "tribes",
                                       "effects_v2",
                                       "keywords", "target"):
                                if _src.get(_k) is not None:
                                    tpl[_k] = _src[_k]
                            if val == 0 and not act.get(
                                    "hp_value"):
                                tpl["atk"] = int(
                                    _src.get("atk", 1) or 0)
                                tpl["hp"] = int(
                                    _src.get("hp", 1) or 1)
                        for _k in ("evolved", "super_evolved",
                                   "silenced", "_entered_field",
                                   "_instance_uid"):
                            tpl.pop(_k, None)
                    if act.get("remove_last_words") and tpl.get(
                            "effects_v2"):
                        tpl = {**tpl, "effects_v2": {
                            **tpl["effects_v2"], "branches": [
                                b for b in tpl["effects_v2"].get(
                                    "branches", [])
                                if b.get("trigger") != "last_words"]}}
                    self._last_summoned = []
                    for _ in range(count):
                        if self._board_full(side):
                            self._note_overflow_vanish(
                                side, tpl.get("name"), "召喚")
                        if not self._board_full(side):
                            new_f = Follower(tpl, summon_sick=True)
                            new_f.atk = max(0, new_f.atk + int(
                                act.get("bonus_atk", 0) or 0))
                            new_f.hp += int(act.get("bonus_hp", 0) or 0)
                            new_f.max_hp = max(1, new_f.max_hp + int(
                                act.get("bonus_hp", 0) or 0))
                            self.boards[side].append(new_f)
                            self._last_summoned.append(new_f)
                            self._record_follower_entered(side, new_f)
                    # 線D10：負 bonus 使 hp<=0 者立即清理，
                    # 不留殭屍佔格（同 Step199 負回復）
                    self._cleanup_dead_followers(side)
                elif atype == "summon_self_from_deck":
                    # Step163 瞬念召喚（10904110 間斷的輪迴‧
                    # 澤勒爾：牌堆中自己回合結束、已使用原始
                    # 消費含 1～8 全部時召喚自身）：執行中卡片
                    # 本身須仍在自己牌堆（身分比對，同名複本
                    # 各自觸發各自召喚）；場滿留牌堆 no-op；
                    # 召喚不觸發入場曲、觸發進場類能力，
                    # 與 summon_from_deck 同例。
                    if not self._board_full(p):
                        for _i, _c in enumerate(self.decks[p]):
                            if _c is card:
                                self.decks[p].pop(_i)
                                new_f = Follower(
                                    self._reset_cost_mods(
                                        self._copy_card_dict(_c)),
                                    summon_sick=True)
                                self.boards[p].append(new_f)
                                self._last_summoned = [new_f]
                                self._record_follower_entered(
                                    p, new_f)
                                break
                elif atype == "summon_from_deck":
                    # Step70 牌組/手牌拉怪（徒姬）：隨機抽符合
                    # 費用/職業過濾的從者；distinct_name 時本次
                    # 召喚不重複卡名（同名副本留在原區域）。
                    # 召喚不觸發其入場曲，但觸發進場類能力。
                    # Step173：牌堆/手牌拉怪超出上限者不移動
                    # （官方「場に出す」：手札/デッキから場に
                    # 出す場合、上限を超えるカードは移動しない），
                    # 留在原區域，非消失。
                    self._last_summoned = []
                    # 線G22：side=opp 為從敵方牌組/手牌拉到
                    # 自己場上（compile 僅明示到自己戰場時編）
                    _src_p = 1 - p if act.get("side") == "opp" else p
                    # 線A31：target=opp 為落敵方場（來源 side
                    # 另計）；進場登記/連携歸落場方
                    _dest_p = opp if act.get("target") == "opp" else p
                    zone = self.hands[_src_p] \
                        if act.get("source") in ("hand", "hand_copy") \
                        else self.decks[_src_p]
                    want_class = self._filter_int(
                        act.get("filter_class_id"))
                    excluded_names = set()
                    # Step176：拉怪張數 secondary_value 優先
                    # （徒姬 value=0/sec=2 召喚 2 種，舊版只拉 1）
                    _pull_count = sec if sec > 0 else val
                    for _ in range(max(1, _pull_count)):
                        # 線AM254：滿場拉怪原則不移動（Step173），
                        # 但證據/土之印護符與場上舊者合併消失
                        # 騰格、淨佔格不變（同打出/召喚/已破壞
                        # 池複本路徑），滿場時池只留可合併者；
                        # 無可合併者 pool 空 break 留原區域。
                        _full = self._board_full(_dest_p)
                        pool = []
                        for i, c in enumerate(zone):
                            # 線D31：filter_type=amulet/
                            # countdown_amulet 原池硬編 follower
                            # 永遠拉不到護符（compile 已承載）
                            _ft = act.get("filter_type") or "follower"
                            if self._normalized_card_type(c) != (
                                    "amulet" if _ft in (
                                        "amulet", "countdown_amulet")
                                    else _ft):
                                continue
                            if _ft == "countdown_amulet" and \
                                    self._card_countdown(c) is None:
                                continue
                            if act.get("distinct_name") and \
                                    c.get("name") in excluded_names:
                                continue
                            if not self._card_filter_ok(act, c):
                                continue
                            if _full and not (
                                    self._normalized_card_type(c)
                                    == "amulet" and (
                                        (self._is_evidence_card(c)
                                         and self._evidence_entities(
                                             _dest_p))
                                        or (self._is_earth_sigil_card(c)
                                            and self._earth_sigil_entities(
                                                _dest_p)))):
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
                        # 線JQ255：hand_copy 複製召喚不移除手牌原卡
                        chosen = zone[idx] if act.get(
                            "source") == "hand_copy" else zone.pop(idx)
                        excluded_names.add(chosen.get("name"))
                        if self._normalized_card_type(
                                chosen) == "amulet":
                            # 線D31：拉出的護符登記實體（倒數/
                            # act 分支），不作從者進場
                            _am = self._reset_cost_mods(
                                self._copy_card_dict(chosen),
                                keep_fused=act.get(
                                    "source") in ("hand", "hand_copy"))
                            _am.pop("_entered_field", None)
                            if self._enter_amulet_entity(
                                    _dest_p, _am,
                                    countdown=self._card_countdown(
                                        _am)) is None:
                                zone.insert(idx, chosen)
                                break
                            if any(br.get("trigger") == "act"
                                   for br in (_am.get("effects_v2")
                                              or {}).get(
                                                  "branches", [])):
                                self.pending_act[_dest_p].append(_am)
                            continue
                        new_f = Follower(
                            self._reset_cost_mods(
                                self._copy_card_dict(chosen),
                                keep_fused=act.get(
                                    "source") in ("hand", "hand_copy")),
                            summon_sick=True)
                        self.boards[_dest_p].append(new_f)
                        self._last_summoned.append(new_f)
                        self._record_follower_entered(
                            _dest_p, new_f, via="拉怪召喚")
                elif atype == "copy_follower":
                    # Step172：先清 just_summoned，滿場複製消失
                    # 時後續 just_summoned 授予不誤作用於舊召喚體
                    self._last_summoned = []
                    # 線D11：複製張數 sec優先（偵探 val0/sec1）、
                    # source解析<=0或明確0/負不複製、缺欄位預設1
                    _copy_n = (
                        max(0, sec if act.get(
                            "secondary_source") else val)
                        if (act.get("value_source")
                            or act.get("secondary_source"))
                        else sec if sec > 0
                        else val if val > 0
                        else 0 if ("value" in act
                                   or "secondary_value" in act)
                        else 1)
                    # 線C21：side=opp 複製落敵方場（原一律自己場，
                    # 進場登記/連携亦歸錯邊）
                    _dest = opp if act.get("side") == "opp" else p
                    for _side, f in targets("chosen_my_follower"):
                        for _ in range(_copy_n):
                            if self._board_full(_dest):
                                self._note_overflow_vanish(
                                    _dest, f.name, "複製召喚")
                                continue
                            clone = f.clone()
                            # 線H23：謝幕曲複製自身——原體已死亡，
                            # 複製體以當下上限進場（攻/上限含
                            # buff 沿用 clone；活者受傷複製維持
                            # 當下血量不變）。
                            if clone.hp <= 0:
                                clone.hp = max(1, clone.max_hp)
                            _v2 = (clone.card_data.get(
                                "effects_v2") or {})
                            kws = list(clone.card_data.get(
                                "keywords", [])) + list(
                                _v2.get("keywords", []))
                            # Step164：授予的突進/疾馳跟隨複製——
                            # temp 授予在 temp_keywords 清單、進化
                            # 形態關鍵字在 evo_keywords，常駐授予
                            # 無清單記錄，以原體本回合進場仍可打臉
                            # 推定疾馳（進化/突進皆不給 can_face）。
                            # Step199：常駐授予疾馳/突進跟隨複製
                            # （Step166 後已有 perm 清單）
                            kws += list(getattr(
                                clone, "perm_keywords", []))
                            kws += list(getattr(
                                clone, "temp_keywords", []))
                            kws += list(getattr(
                                clone, "temp_keywords_opp_end", []))
                            kws += list(getattr(
                                clone, "temp_keywords_next_end", []))
                            if getattr(clone, "evolved", False):
                                kws += list(
                                    _v2.get("evo_keywords", []))
                            if getattr(f, "entered_this_turn",
                                       False) and f.can_face:
                                kws.append("storm")
                            # Step211：已失去的常駐關鍵字不因複製
                            # 復活（lost_keywords 扣除）
                            _lost = set(getattr(
                                clone, "lost_keywords", []) or [])
                            if _lost:
                                kws = [k for k in kws
                                       if k not in _lost]
                            if getattr(clone, "silenced", False):
                                # 線D226：卡面疾馳/突進被沉默不算，
                                # 但沉默後新授予者仍生效且跟隨複製
                                # （原無條件清攻擊權）。
                                _storm, _rush = \
                                    clone._storm_rush_state()
                                clone.can_attack = _storm or _rush
                                clone.can_face = _storm
                            else:
                                clone.can_attack = \
                                    "storm" in kws or "rush" in kws
                                clone.can_face = "storm" in kws
                            clone.extra_attack_used = False
                            # Step164：複製體是新實例，攻擊預算
                            # 重置（原體已攻擊次數不繼承，雙重
                            # 攻擊複製體仍可攻擊兩次）。
                            clone.attacks_used = 0
                            clone.attacked_this_turn = False
                            # 線A226：複製體未在本回合進化
                            clone.evo_attack_this_turn = False
                            # Step71：複製體是新進場實例，不繼承
                            # 原體的 entered_recorded 歷史登記。
                            clone.entered_recorded = False
                            # Step209：複製體新實例，限1次/策動
                            # 已用不繼承（Step184 註解原意）
                            clone.once_used_branches = set()
                            clone.acted_this_turn = False
                            clone.entered_this_turn = True
                            self.boards[_dest].append(clone)
                            self._last_summoned.append(clone)
                            self._record_follower_entered(
                                _dest, clone, via="複製召喚")
                elif atype == "summon_last_vanished":
                    # Step99 D2（11064120 亞教的偶像）：召喚最後
                    # 消失的敵方從者複製體到我方場上。快照現時攻血
                    # （buff/進化加值已反映）；能力以原卡 effects_v2
                    # 為準，新實例未進化、未沉默；無記錄或場滿時
                    # no-op（記錄只由 banish_follower 同步寫入，
                    # 故此動作只在 opp_card_vanished 分支內有意義）。
                    _snap = getattr(
                        self, "_last_vanished_opp_follower", None)
                    if _snap and self._board_full(p):
                        self._note_overflow_vanish(
                            p, (_snap.get("card") or {}).get(
                                "name"), "消失者召喚")
                    if _snap and not self._board_full(p):
                        new_f = Follower(
                            dict(_snap["card"]), summon_sick=True)
                        new_f.atk = max(
                            0, int(_snap.get("atk", new_f.atk)))
                        new_f.hp = max(
                            1, int(_snap.get("hp", new_f.hp)))
                        new_f.max_hp = max(new_f.hp, int(_snap.get(
                            "max_hp", new_f.max_hp)))
                        new_f.entered_recorded = False
                        new_f.entered_this_turn = True
                        self.boards[p].append(new_f)
                        self._last_summoned = [new_f]
                        self._record_follower_entered(p, new_f)
                elif atype == "copy_to_hand":
                    src_card = card
                    if target:
                        got = targets("self")
                        if got:
                            src_card = got[0][1].card_data
                        else:
                            # Step199：指定目標落空不複製執行卡本身
                            src_card = None
                    _copied = []
                    for _ in range(max(0, val)):  # 線E10
                        if src_card is not None and \
                                len(self.hands[p]) < MAX_HAND:
                            _nc = self._fresh_hand_copy(src_card, p)
                            for _k in ("evolved", "super_evolved",
                                       "silenced",
                                       "_entered_field"):
                                _nc.pop(_k, None)  # Step212D
                            self.hands[p].append(_nc)
                            _copied.append(_nc)
                    # Step91：登記最後加入手牌者（90074320 天斧的
                    # 深淵），使同分支的 cost_reduce_hand
                    # target=just_added_hand 能命中複製卡；與
                    # add_to_hand / copy_opp_deck_to_hand 一致。
                    # Step182：複製失敗（滿手/池空）亦清空，
                    # 後續 just_added_hand 不誤作用於舊登記卡
                    self._last_added_hand = _copied
                elif atype == "copy_leftmost_hand":
                    # 線JS2b：自己手牌由左數來 value 張各複製1張
                    # 入手。先快照來源（複本加在右側不遞迴複製），
                    # 手牌上限截斷；複本為新實例（_fresh_hand_copy
                    # 重置費用修正，同 copy_to_hand）。
                    _srcs = list(self.hands[p][:max(0, val)])
                    _copied = []
                    for _src in _srcs:
                        if len(self.hands[p]) >= MAX_HAND:
                            break
                        _nc = self._fresh_hand_copy(_src, p)
                        for _k in ("evolved", "super_evolved",
                                   "silenced", "_entered_field"):
                            _nc.pop(_k, None)
                        self.hands[p].append(_nc)
                        _copied.append(_nc)
                    self._last_added_hand = _copied
                elif atype == "copy_from_destroyed":
                    # Step99A：已破壞池複製入手（10803110 遺忘的
                    # 純潔‧雅卡、10871130 器械操縱者‧吉爾克）。
                    # 隨機選 1 張（value 張）符合 filter 的已破壞
                    # 卡複製入手；不移除墓地真卡、不扣墓地計數
                    # （與 add_to_hand source=graveyard 不同）。
                    # 破壞池為空或無符合過濾卡時不發動、不報錯；
                    # 隨機用 sim rng（determinized）；手牌滿跳過；
                    # 複製登記 _last_added_hand（與 copy_to_hand
                    # 同例）。distinct_name 時不同名各 1 張。
                    _pool = self._graveyard_pool(act, p)
                    _by_name = {}
                    for _c in _pool:
                        _by_name.setdefault(
                            _c.get("name"), []).append(_c)
                    _copied = []
                    if _by_name:
                        if act.get("distinct_name"):
                            _pick = self.rng.sample(
                                list(_by_name),
                                min(max(0, val), len(_by_name)))
                            _chosen_list = []
                            for _nm in _pick:
                                _cands = _by_name[_nm]
                                _chosen_list.append(_cands[
                                    self.rng.randrange(len(_cands))])
                        else:
                            _chosen_list = [
                                _pool[self.rng.randrange(len(_pool))]
                                for _ in range(max(0, val))]
                        for _chosen in _chosen_list:
                            if len(self.hands[p]) >= MAX_HAND:
                                break
                            _nc = self._fresh_hand_copy(_chosen, p)
                            _nc.pop("_entered_field", None)
                            for _k in ("evolved", "super_evolved",
                                       "silenced"):
                                _nc.pop(_k, None)  # Step212D
                            self.hands[p].append(_nc)
                            _copied.append(_nc)
                    # Step182：複製失敗（滿手/池空）亦清空，
                    # 後續 just_added_hand 不誤作用於舊登記卡
                    self._last_added_hand = _copied
                elif atype == "summon_from_destroyed":
                    # Step99A：已破壞池召喚（10663210 崇高的天書、
                    # 10664110 崇高的憎惡‧坎蒂瑪、10903210 崩亂的
                    # 監獄‧阿茲弗特）。隨機召喚符合 filter 的已破壞
                    # 卡複本到戰場；不移除墓地真卡（Step136 起
                    # reanimate 同例：召喚同名複本，不動紀錄）。
                    # value=種類數、distinct_name=不同名各 1 張；
                    # filter_type=amulet 時登記為護符實體（含倒數/
                    # 謝幕曲）；filter_last_words 只取有謝幕曲者。
                    # 召喚不觸發入場曲，但觸發進場類能力（與
                    # summon_from_deck 同例）；破壞池為空、無符合
                    # 卡或滿場時不發動、不報錯。
                    self._last_summoned = []
                    _pool = self._graveyard_pool(act, p)
                    _by_name = {}
                    for _c in _pool:
                        _by_name.setdefault(
                            _c.get("name"), []).append(_c)
                    if _by_name:
                        if act.get("distinct_name"):
                            _pick = self.rng.sample(
                                list(_by_name),
                                min(max(0, val) if act.get(
                                    "value_source") or val != 0
                                    else 1, len(_by_name)))
                            _chosen_list = []
                            for _nm in _pick:
                                _cands = _by_name[_nm]
                                _chosen_list.append(_cands[
                                    self.rng.randrange(len(_cands))])
                        else:
                            _chosen_list = [
                                _pool[self.rng.randrange(len(_pool))]
                                for _ in range(
                                    max(0, val) if act.get(
                                        "value_source")
                                    or val != 0 else 1)]
                        for _chosen in _chosen_list:
                            # Step173：滿場者逐張消失記錄，
                            # 不因第一張溢出漏記其餘
                            self._summon_graveyard_copy(
                                _chosen, p)
                elif atype == "summon_same_name":
                    # Step99E：召喚與 context 從者同名的卡片複本
                    # （僅供 granted last_words 分支內部使用；
                    # context_follower 為死亡的被授予從者，由
                    # _cleanup_dead_followers 傳遞）。全新實例：
                    # 印刷身材/效果（card_data 模板），不繼承場上
                    # buff/進化/授予；召喚不觸發入場曲，觸發進場
                    # 類能力（與 summon_from_deck 同例）。無
                    # context 或戰場滿時不發動、不報錯。
                    if (context_follower is not None
                            and getattr(context_follower,
                                        "card_data", None)):
                        self._last_summoned = []
                        for _ in range(
                                max(0, val) if act.get(
                                    "value_source")
                                or val != 0 else 1):
                            if self._board_full(p):
                                self._note_overflow_vanish(
                                    p, context_follower.name,
                                    "同名召喚")
                                continue
                            new_f = Follower(
                                self._restore_printed_identity(
                                    self._reset_cost_mods(dict(
                                        context_follower
                                        .card_data))),
                                summon_sick=True)
                            self.boards[p].append(new_f)
                            self._last_summoned.append(new_f)
                            self._record_follower_entered(
                                p, new_f, via="同名召喚")
                elif atype == "add_to_hand":
                    # Step182：實際加入者全數登記 just_added_hand
                    # （多張生成/墓地回收皆然；滿手或墓地空
                    # 加入失敗時清空，舊登記不殘留誤作用，
                    # 如組裝失敗滿手時授予誤落舊卡）。
                    _added = []
                    for _ in range(max(0, val)):  # 線E10
                        if len(self.hands[p]) >= MAX_HAND:
                            break
                        if act.get("source") == "graveyard":
                            # Step212D：墓地數只計被破壞從者；
                            # 回收法術/護符身分不需也不扣墓地數。
                            # 線Z254：捨棄/融合的未計數從者身分
                            # 同理（入池時未增計數，回收不扣、
                            # 計數為 0 亦可回收真身分）
                            if self.graveyard[p] <= 0 and not any(
                                    self._normalized_card_type(c)
                                    != "follower"
                                    or c.get("_graveyard_uncounted")
                                    for c in self.graveyard_cards[p]):
                                break
                            # Step72B：墓地有身分時回收真卡
                            # （依 filter_type/token_name 隨機抽），
                            # 無身分才維持生成卡近似。
                            pool = [c for c in
                                    self.graveyard_cards[p]
                                    if (not act.get("filter_type")
                                        or self._normalized_card_type(c)
                                        == self._normalized_card_type(
                                            {"type": act.get(
                                                "filter_type")}))
                                    and (not act.get("token_name")
                                         or c.get("name") == act.get(
                                             "token_name"))
                                    # 線Z254：計數為 0 時只回收
                                    # 不扣數身分（法術/未計數），
                                    # 不隨機抽中計數身分整段失敗
                                    and (self.graveyard[p] > 0
                                         or self._normalized_card_type(
                                             c) != "follower"
                                         or c.get(
                                             "_graveyard_uncounted"))]
                            if pool:
                                chosen = pool[self.rng.randrange(
                                    len(pool))]
                                if self._normalized_card_type(
                                        chosen) == "follower" and \
                                        not chosen.get(
                                            "_graveyard_uncounted"):
                                    if self.graveyard[p] <= 0:
                                        break
                                    self.graveyard[p] -= 1
                                self.graveyard_cards[p].remove(chosen)
                                _rec_src = dict(chosen)
                                _rec_src.pop(
                                    "_graveyard_uncounted", None)
                                _rec = self._stamp_skybound(
                                    self._reset_cost_mods(
                                        _rec_src), p)
                                self.hands[p].append(_rec)
                                _added.append(_rec)
                                continue
                            elif self.graveyard_cards[p] and not (
                                    # Step207：影子計數（只計被破壞
                                    # 從者）超過已知從者身分數時，
                                    # 仍有未識別從者在墓地，回收
                                    # 從者維持生成近似（如剛打出的
                                    # 法術身分在清單、影子為從者）。
                                    self.graveyard[p] > sum(
                                        1 for _c in
                                        self.graveyard_cards[p]
                                        if self._normalized_card_type(
                                            _c) == "follower"
                                        and not _c.get(
                                            "_graveyard_uncounted"))
                                    and (not act.get("filter_type")
                                         or self._normalized_card_type(
                                             {"type": act.get(
                                                 "filter_type")})
                                         == "follower")):
                                # Step207：已知身分已涵蓋墓地且
                                # 無一符合 filter/token_name 時
                                # 不發動——原落入生成卡路徑憑空
                                # 生成假卡且扣墓地、身分與計數
                                # 脫節。法術/護符身分清單為準，
                                # 影子計數不代表有法術可回收。
                                break
                            else:
                                self.graveyard[p] -= 1
                        _gen = self._generated_card(act, card)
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
                        _added.append(_gen)
                    self._last_added_hand = _added
                elif atype == "tutor":
                    # 線A29：檢索受益方——target=opp_leader/both_players
                    # 原 sim 一律歸執行者（compile
                    # 敵方/雙方檢索誤入自己手牌）。逐邊執行，
                    # just_added 只登記自己入手者。
                    _tutor_sides = ([p, opp] if target == "both_players"
                                    else [opp] if target == "opp_leader"
                                    else [p])
                    _executor = p
                    _own_tutored = []
                    for p in _tutor_sides:
                        # Step25B：依費用曲線/手牌需求評分選檢索目標
                        # （_tutor_score），取代牌頂第一張符合者；多張
                        # 檢索逐張重評（手牌曲線隨之更新）。同分取近
                        # 牌頂者（index 大），保留舊行為決勝。
                        ftype = act.get("filter_type", "")
                        # Step182：檢索入手者登記 just_added_hand
                        # （此前未登記，後續授予/減費誤落舊登記卡；
                        # 無符合/滿手時清空）。
                        _tutored = []
                        _tutor_seen = []  # Step211：含燒牌名（distinct）
                        # 延後清單4：卡文「抽出/抽取」者算抽牌
                        # （counts_as_draw）：滿手燒牌、計
                        # drawn_this_turn、觸發 card_drawn；
                        # 「加入手牌」者滿手不取、不計、不觸發。
                        _as_draw = bool(act.get("counts_as_draw"))
                        if _as_draw:
                            # 線JS3：抽取型檢索未抽到（如
                            # 10541310 牌堆無從者）X 須為 0；
                            # 原 _last_drawn 殘留上次抽牌，
                            # last_drawn_cost 誤用舊費用。先清
                            # 除，抽到再登記。
                            self._last_drawn = []
                        for _ in range(max(0, val)):
                            if len(self.hands[p]) >= MAX_HAND \
                                    and not _as_draw:
                                break
                            hit, hit_key = None, None
                            for i, c in enumerate(self.decks[p]):
                                if not self._card_filter_ok(act, c):
                                    continue
                                # Step203：distinct_name 檢索須
                                # 不同名稱（原 tutor 未實作）。
                                if act.get("distinct_name") and any(
                                        str(_t.get("name") or "")
                                        == str(c.get("name") or "")
                                        for _t in _tutor_seen):
                                    continue
                                key = (self._tutor_score(c, p), i)
                                if hit_key is None or key > hit_key:
                                    hit, hit_key = i, key
                            if hit is None:
                                break
                            _hit_card = self._stamp_skybound(
                                self._reset_cost_mods(
                                    self._copy_card_dict(
                                        self.decks[p].pop(hit))), p)
                            _tutor_seen.append(_hit_card)
                            if _as_draw:
                                # 線JP255：抽取型檢索登記 last_drawn_cost
                                self._last_drawn = [_hit_card]
                                # 線JS3：同步 last_drawn_cost
                                # 陣列（紋章奇偶等讀陣列者），
                                # 原只登記 _last_drawn。
                                if not hasattr(
                                        self, "last_drawn_cost"):
                                    self.last_drawn_cost = [0, 0]
                                try:
                                    self.last_drawn_cost[p] = int(
                                        _hit_card.get("cost", 0)
                                        or 0)
                                except (TypeError, ValueError):
                                    self.last_drawn_cost[p] = 0
                            if len(self.hands[p]) >= MAX_HAND:
                                self.burned_cards[p].append(
                                    _hit_card)
                                # 線AB254：counts_as_draw 燒牌
                                # 同 _draw_cards 計入本回合
                                # 抽牌張數（貪婪）。
                                if _as_draw:
                                    self.drawn_this_turn[p] += 1
                                continue
                            self.hands[p].append(_hit_card)
                            _tutored.append(_hit_card)
                            if _as_draw:
                                self.drawn_this_turn[p] += 1
                                self._fire_card_drawn(p)
                        self._last_added_hand = _tutored
                        # 線D9：檢索看過牌庫後洗牌，牌序不保留
                        # （已知牌序外洩會讓後續抽牌可預測）。
                        if val > 0 and self.decks[p]:
                            self.rng.shuffle(self.decks[p])
                        if p == _tutor_sides[0] and target != "opp_leader":
                            _own_tutored = list(_tutored)
                    p = _executor
                    self._last_added_hand = _own_tutored
                elif atype == "gain_keyword" and kw:
                    got = []
                    if kw == "barrier" and target in (
                            "my_leader", "opp_leader", "both_leaders",
                            "leader", "self_leader"):
                        # 線AL254/AW254：主戰者屏障授予（不可疊加）
                        self._ensure_state()
                        for _ls in ((opp,) if target == "opp_leader"
                                    else (p, opp) if target
                                    == "both_leaders" else (p,)):
                            self.leader_barrier[_ls] = True
                    elif target:
                        got = targets("self")
                    elif 8 <= t_idx <= 12 and (t_idx - 8) < len(self.boards[p]):
                        got = [(p, self.boards[p][t_idx - 8])]  # 舊行為
                    elif self_follower is not None:
                        got = [(p, self_follower)]
                    else:
                        got = []
                    for _side, f in got:
                        # Step26B：舊 target 空字串路徑同樣過濾費用
                        # 線JQ255：filter_trait/name 亦過濾（如妖精全體必殺）
                        if self._cost_filter_ok(
                                act, self._follower_cost(f)) and \
                                self._card_filter_ok(act, f.card_data):
                            _dur = act.get("duration", "")
                            if _dur == "until_next_turn_end" \
                                    and _side != self.active:
                                # 敵方回合中授予：下個自己
                                # 回合結束即到期
                                _dur = "until_opp_end_of_turn"
                            f.apply_keyword(kw, _dur)
                elif atype == "gain_random_keywords":
                    # Step99C：10603110 徘徊黑暗的野獸——由
                    # keyword_pool 無放回隨機抽 value 個授予
                    # 此從者（沿用 Follower.apply_keyword，
                    # 重複授予同一關鍵字不重複計；池去重後
                    # 小於 value 時全取，池空或 value<=0 不
                    # 執行不報錯）。rng determinized（clone
                    # 複製狀態，同一搜尋分支結果一致）。
                    pool = list(dict.fromkeys(
                        act.get("keyword_pool") or []))
                    n = max(0, min(int(val), len(pool)))
                    if n and pool:
                        if target:
                            got = targets("self")
                        elif 8 <= t_idx <= 12 and (t_idx - 8) < len(
                                self.boards[p]):
                            got = [(p, self.boards[p][t_idx - 8])]
                        elif self_follower is not None:
                            got = [(p, self_follower)]
                        else:
                            got = []
                        if got:
                            picked = self.rng.sample(pool, n)
                            for _side, f in got:
                                if self._cost_filter_ok(
                                        act, self._follower_cost(f)):
                                    _dur = act.get("duration", "")
                                    if _dur == \
                                            "until_next_turn_end" \
                                            and _side != self.active:
                                        _dur = \
                                            "until_opp_end_of_turn"
                                    for kw2 in picked:
                                        f.apply_keyword(kw2, _dur)
                elif atype == "grant_last_words":
                    # Step99E（10953310 驅趕死神）：指定 1 張自己戰場
                    # 上的從者，使其獲得謝幕曲「召喚 1 張與這張卡片
                    # 同名的卡片到自己的戰場上」。授予存入目標從者
                    # 的 granted_branches（Follower 動態欄位，非
                    # card_data——見 __slots__ 說明）；破壞離場時由
                    # _cleanup_dead_followers 執行（summon_same_name
                    # 以 context_follower 取死亡從者身分，召喚全新
                    # 複本：印刷身材/效果，不繼承 buff 與授予本身）。
                    # value=召喚張數（預設 1）。重複授予同一從者時
                    # 追加分支（謝幕曲發動兩次，各召喚 1 張——官方
                    # 同名謝幕曲疊加即各發動一次）。回合結束不清除；
                    # 沉默清除（silence() 語意，暫時沉默到期還原）；
                    # 變身/返回手牌/放逐時隨舊實例消失。目標選擇與
                    # gain_keyword 同例（指定/t_idx/self_follower）。
                    if target:
                        got = targets("chosen_my_follower")
                    elif 8 <= t_idx <= 12 and (t_idx - 8) < len(self.boards[p]):
                        got = [(p, self.boards[p][t_idx - 8])]
                    elif self_follower is not None:
                        got = [(p, self_follower)]
                    else:
                        got = []
                    for _side, f in got:
                        if f not in self.boards[_side]:
                            continue
                        if not self._cost_filter_ok(
                                act, self._follower_cost(f)):
                            continue
                        # 線H31：重新授予清除「已移除謝幕曲」
                        # 記錄（同 apply_keyword 常駐授予語意）
                        _lost = getattr(f, "lost_keywords", None)
                        if _lost and "last_words" in _lost:
                            _lost.remove("last_words")
                        _granted = list(getattr(
                            f, "granted_branches", []) or [])
                        _granted.append({
                            "trigger": "last_words",
                            "condition_type": "none",
                            "actions": [{
                                "action_type": "summon_same_name",
                                "value": max(1, val)}]})
                        f.granted_branches = _granted
                elif atype == "add_earth_sigil":
                    # 線D14：side=opp 作用於敵方土之印
                    # （同 gain_faith/gain_combo，原誤加自己）。
                    self._adjust_earth_sigils(
                        opp if act.get("side") == "opp" else p,
                        val)
                elif atype == "spellboost_hand":
                    # 線H13：side=opp 增幅敵方手牌
                    self._apply_spellboost_to_hand(
                        opp if act.get("side") == "opp" else p, val)
                elif atype == "spellboost_hand_single":
                    # Step103A2（10931120 造鑰之靈進化時）：
                    # 指定 1 張自己手牌中擁有【魔力增幅時】的卡片
                    # （_has_spellboost_trigger：含 hand_spellboost
                    # 分支者），使其發動 value 次魔力增幅。
                    # 手牌指定無 ACTION_SIZE 槽位，故以啟發式近似
                    # 玩家選擇：印刷費用最高者（最值得增幅/減費
                    # 的卡），次高攻血合計，全同取手牌中最前者。
                    # 無符合卡時不發動（官方：無可指定對象時效果
                    # 不發動）。其餘手牌計數與觸發皆不受影響
                    # （見 _apply_spellboost_to_hand_card）。
                    _sb_side = opp if act.get("side") == "opp" else p
                    _pool = [c for c in self.hands[_sb_side]
                             if self._has_spellboost_trigger(c)
                             and self._card_filter_ok(act, c)]
                    if _pool:
                        _best = max(
                            _pool,
                            key=lambda c: (
                                int(c.get("cost", 0) or 0),
                                int(c.get("atk", 0) or 0)
                                + int(c.get("hp", 0) or 0)))
                        self._apply_spellboost_to_hand_card(
                            _sb_side, _best, val)
                elif atype in ("cost_reduce_hand", "cost_increase_hand",
                               "set_cost_hand"):
                    # Step25B/26B duration 三軌+雙軌：
                    # until_end_of_turn→temp（任一玩家回合結束
                    # 到期，含對手回合中觸發者）、next_turn→
                    # pending（下個持有者回合開始生效、該回合
                    # 結束到期）、until_next_turn_end→temp+pending
                    # （本回合與下個自己回合皆可用）、空/permanent
                    # →cost_reduction（舊行為永久）。未知 duration
                    # 字串保守視為本回合，不再靜默當永久高估。
                    # Step99C：until_opp_end_of_turn（舊拼法
                    # until_end_of_opponent_turn 同義）→
                    # cost_reduction_opp_temp 新軌：任一回合
                    # 結束皆不清，只在持有該手牌者的回合結束
                    # 時到期（90044310 銀冰吐息「到敵方回合
                    # 結束為止」；注意舊版此字串誤映 temp，
                    # 會在施放者回合結束即到期，現已修正——
                    # 舊版無任何覆寫使用此字串，行為不回溯）。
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
                            ("cost_reduction_opp_temp",),
                        "until_opp_end_of_turn":
                            ("cost_reduction_opp_temp",),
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
                    side = opp if target == "opp_leader" \
                        or act.get("side") == "opp" else p
                    delta = -val if atype == "cost_increase_hand" \
                        else val
                    # Step209：secondary_value>0 為張數上限
                    # （編譯器「手牌中1張卡片費用-N」secondary=1，
                    # 原不讀而全手牌減費）；指定近似取印刷費用
                    # 最高者（玩家選擇近似，同 spellboost_single）
                    _limit = sec if sec > 0 else None
                    _pick_ids = None
                    if _limit is not None:
                        _pool = [c for c in self.hands[side]
                                 if self._card_filter_ok(act, c)
                                 and (target != "just_added_hand"
                                      or any(c is _x for _x in getattr(
                                          self, "_last_added_hand",
                                          [])))]
                        # 線A36：pick_lowest_cost 取費用最低者
                        _pool.sort(
                            key=lambda c: int(
                                c.get("cost", 0) or 0),
                            reverse=not act.get(
                                "pick_lowest_cost"))
                        _pick_ids = {id(c)
                                     for c in _pool[:_limit]}
                    new_hand = []
                    _replaced = {}
                    for c in self.hands[side]:
                        # Step158：身分比對（dict 相等會誤傷
                        # 手牌中同名同費的既有卡）。
                        if target == "just_added_hand" and all(
                                c is not _x for _x in getattr(
                                    self, "_last_added_hand", [])):
                            new_hand.append(c)
                            continue
                        if self._card_filter_ok(act, c) and (
                                _pick_ids is None
                                or id(c) in _pick_ids):
                            _old = c
                            c = dict(c)
                            # 線C9：複本 fused_kinds 獨立，
                            # 後續融合 append 不污染原實例
                            if isinstance(c.get("fused_kinds"),
                                          list):
                                c["fused_kinds"] = list(
                                    c["fused_kinds"])
                            if atype == "set_cost_hand":
                                # 線G28：費用變為 value 存實例
                                # 覆寫（同 set_cost_self，區域
                                # 變更由 _reset_cost_mods 清除；
                                # 既有減費軌仍在其上扣減）
                                c["_set_cost"] = max(0, val)
                            else:
                                for key in keys:
                                    c[key] = int(
                                        c.get(key, 0)) + delta
                            _replaced[id(_old)] = c
                        new_hand.append(c)
                    self.hands[side] = new_hand
                    # Step182：減費以 dict 複本替換手牌實例，
                    # just_added_hand 登記同步換新身分，後續
                    # 第二次 just_added 作用仍命中同一批卡。
                    if _replaced and getattr(
                            self, "_last_added_hand", None):
                        self._last_added_hand = [
                            _replaced.get(id(_x), _x)
                            for _x in self._last_added_hand]
                elif atype in ("cost_reduce_self", "set_cost_self"):
                    # Step87 手牌觸發時實際累積減費；fanfare 靜態
                    # 分支仍由 _effective_cost 讀取（trigger 區分，
                    # 避免打出時重複扣減）
                    if trigger.startswith("hand_"):
                        if atype == "cost_reduce_self":
                            # Step152：duration=until_end_of_turn
                            # 走 temp 軌（回合結束到期，如
                            # 10673310）；無 duration 永久累積。
                            # Step211：next_turn 走 pending 軌
                            # （下個自己回合才生效、該回合結束
                            # 到期）；未知 duration 保守本回合，
                            # 不靜默變永久（同 cost_reduce_hand）。
                            _dur = act.get("duration") or ""
                            _keys = {
                                "": ("cost_reduction",),
                                "permanent": ("cost_reduction",),
                                "until_end_of_turn":
                                    ("cost_reduction_temp",),
                                "next_turn":
                                    ("cost_reduction_next_pending",),
                                "until_next_turn_end": (
                                    "cost_reduction_temp",
                                    "cost_reduction_next_pending"),
                            }.get(_dur, ("cost_reduction_temp",))
                            for _key in _keys:
                                card[_key] = int(
                                    card.get(_key, 0)) + val
                        else:
                            # Step203：不改寫印刷費用（污染
                            # used_costs/原始消費/回手還原），
                            # 改存手牌實例覆寫欄位，區域變更
                            # 由 _reset_cost_mods 清除。
                            if act.get("duration") == "until_end_of_turn":
                                card["_set_cost_temp"] = val  # 線JQ255
                            else:
                                card["_set_cost"] = val
                elif atype == "gain_max_hp":
                    # Step187 Nai 確認：上限與現值同增屬回復，
                    # 觸發 leader_healed；但回復前已滿血時
                    # 回復量強制 0、不觸發（現值仍隨上限增）
                    _side = opp if act.get("side") == "opp" else p
                    _was_full = self.hp[_side] >= \
                        self.max_hp_leader[_side]
                    # 線B10：負值不得使上限/現值變負
                    self.max_hp_leader[_side] = max(
                        1, self.max_hp_leader[_side] + val)
                    self.hp[_side] = min(
                        self.hp[_side],
                        self.max_hp_leader[_side]) if val < 0 \
                        else self.hp[_side] + val
                    if val > 0 and not _was_full:
                        self._fire_board_triggers(
                            _side, "leader_healed")
                elif atype == "gain_evidence":
                    # Step136：調整場上證據護符攜帶數，歸零
                    # 破壞該護符（見 _adjust_evidence）。
                    # 線D14：side=opp 作用於敵方證據。
                    self._adjust_evidence(
                        opp if act.get("side") == "opp" else p,
                        val)
                elif atype in ("gain_ep", "gain_sep"):
                    # Step34A：EP 回復，上限 2（初始值/encode /2）
                    # Step35A：下限 0，負 value（LLM 異常輸出）
                    # 不使 EP/SEP 變負數污染 encode
                    # Step193：回復不得反扣（同 restore_pp）
                    # 線H25：side=opp 作用於敵方（原一律自己，
                    # 敵方回復進化點誤給自己）
                    _arr = self.ep if atype == "gain_ep" else self.sep
                    _t = opp if act.get("side") == "opp" else p
                    _arr[_t] = (max(_arr[_t], min(
                        2, _arr[_t] + val)) if val > 0
                        else max(0, _arr[_t] + val))
                elif atype in ("evolve_follower",
                               "super_evolve_follower"):
                    # 效果自動進化：不耗 EP/SEP、不觸發【進化時】/
                    # 【超進化時】括號分支（須使用進化點，Nai
                    # 2026-12-14 確認）；無括號「進化時」監視
                    # （ally_evolved/hand_ally_evolved）包含
                    # 自動進化與超進化，照常分派。
                    sup = atype == "super_evolve_follower"
                    for side, f in targets("chosen_my_follower"):
                        # Step75：已進化者不可再（超）進化
                        # （原效果超進化可疊加+5/+5）
                        # Step209：快照逐一執行，中途被監視效果
                        # 破壞/回手離場者不進化、不計數、不復活
                        if f not in self.boards[side] or f.hp <= 0:
                            continue
                        if f.evolved or getattr(
                                f, "cannot_evolve", False):
                            continue
                        gain = 3 if sup else 2
                        # 線JP255：進化並+N/+N（索菲娜模式2）bonus 承載
                        _ba = int(act.get("bonus_atk") or 0)
                        _bh = int(act.get("bonus_hp") or 0)
                        f.atk += gain + _ba; f.hp += gain + _bh
                        f.max_hp += gain + _bh
                        # 線A9：進化恢復只看預算（移除雙重
                        # 攻擊後 attacked 已清除，進化原復活）
                        if getattr(f, "attacks_used", 0) \
                                < getattr(f, "attack_count", 1):
                            f.can_attack = True
                        if getattr(f, "entered_this_turn", False):
                            f.evo_attack_this_turn = True
                        f.evolved = True
                        self._apply_evo_form(f)
                        if sup:
                            f.super_evolved = True
                            f.super_traits_active = True  # Step207
                            # 線P254：immune_turn 為編碼通道，
                            # 只在控制者回合為真（效果於敵方
                            # 回合超進化時保護尚未生效）。
                            f.immune_turn = self._is_invincible(
                                side, f)
                            self.has_super_evolved[side] = True
                        self.evolve_count[side] += 1
                        self._fire_evolved_watchers(side, f, sup)
                elif atype == "reanimate":
                    # Step136 亡者召還_N：從本局「已被破壞的
                    # 從者」池（destroyed_followers，見
                    # _cleanup_dead_followers）中，取原始消費
                    # <=N 的最高費用層隨機召喚同名複本；無 N
                    # 費被破壞者就往下遞補次高費用層。複本
                    # 不移除被破壞紀錄、不扣墓地數，同一效果
                    # 多次發動可再次拉同名。無合格者不發動
                    # （舊版以墓地清單為池、移除真卡扣墓地，
                    # 池空還生成 N/N 通用佔位，皆已移除）。
                    self._ensure_state()
                    self._last_summoned = []
                    for _ in range(max(1, sec)):
                        if self._board_full(p):
                            # Step176：多重亡者召還溢出逐張消失
                            self._note_overflow_vanish(
                                p, "亡者召還同名卡", "亡者召還")
                            continue
                        # Step175：只拉入過場後被破壞者；
                        # 僅爆牌（燒牌/捨棄/融合素材）或
                        # 未入場紀錄混入池中者不具資格。
                        pool = [c for c in
                                self.destroyed_followers[p]
                                if c.get("_entered_field")
                                and int(c.get("cost", 0) or 0)
                                <= val]
                        if not pool:
                            break
                        top = max(int(c.get("cost", 0) or 0)
                                  for c in pool)
                        pool = [c for c in pool
                                if int(c.get("cost", 0) or 0)
                                == top]
                        chosen = pool[self.rng.randrange(
                            len(pool))]
                        tpl = self._restore_printed_identity(
                            self._reset_cost_mods(dict(chosen)))
                        tpl.pop("_entered_field", None)
                        for _k in ("evolved", "super_evolved",
                                   "silenced"):
                            tpl.pop(_k, None)  # Step212D
                        tpl["type"] = "follower"
                        # 線AQ254：亡者召還複本獲得「死者」
                        # 特徵（Departed，tribes 6；官方職業
                        # 說明「作為死者復甦」/GameWith 亡者
                        # 召還機制）。原特徵保留、聯集加入；
                        # 原版缺此步，死者進場監視（如卡戎
                        # 給守護）對召還的非死者從者不觸發。
                        _tribes = list(tpl.get("tribes") or [])
                        if 6 not in _tribes:
                            _tribes.append(6)
                        tpl["tribes"] = _tribes
                        new_f = Follower(tpl, summon_sick=True)
                        self.boards[p].append(new_f)
                        self._last_summoned.append(new_f)
                        # Step171：亡者召還同名卡完整入場
                        self._record_follower_entered(
                            p, new_f, via="亡者召還")
                elif atype == "destroy_amulet":
                    # 護符無完整實體：以 amulet_count/土之印計數近似
                    # Step72B：self=自己護符（策動自毀）；任一
                    # 指定優先破壞敵方護符；隨機任一依護符數
                    # 比例抽陣營（原版 self/任一誤作雙方全拆）。
                    if target in ("chosen_my_follower",
                                  "chosen_my_card",
                                  "random_my_follower",
                                  "all_my_followers", "self",
                                  # 線G32：其他自己護符/其他
                                  # 自己全體護符原落預設（同側
                                  # 巧合正確，明示承載）
                                  "chosen_other_my_follower",
                                  "all_other_my_followers"):
                        sides = [p]
                    elif target in ("chosen_opp_follower",
                                    "chosen_opp_card",
                                    "random_opp_follower",
                                    "all_opp_followers"):
                        sides = [opp]
                    elif target in ("chosen_any_follower",
                                    "chosen_any_card",
                                    # 線G32：其他任一護符原落
                                    # 預設只拆自己
                                    "chosen_other_any_follower"):
                        sides = [opp] if self.amulet_count[opp] \
                            else [p]
                    elif target in ("all_followers",
                                    # 線G32：自身以外全部護符
                                    # 含雙方，原落預設只拆自己
                                    "all_other_followers"):
                        # 線C10：全部護符含雙方（編譯器
                        # 「破壞全部護符」），原落入預設只拆自己。
                        sides = [p, opp]
                    elif target == "random_follower":
                        # 線A11：隨機池只含可破壞護符（土之印
                        # 免疫不入池），依可破壞數加權選陣營；
                        # 原以 amulet_count 加權，僅有土之印的
                        # 一方仍可能被抽中使效果落空。
                        def _destructible(_s):
                            _unk = max(0, self.amulet_count[_s]
                                       - len(self.amulet_entities[_s]))
                            return _unk + sum(
                                1 for _e in self.amulet_entities[_s]
                                if not self._is_earth_sigil_card(
                                    _e.get("card")))
                        total_p = _destructible(p)
                        total_o = _destructible(opp)
                        if total_p + total_o == 0:
                            sides = []
                        else:
                            sides = [opp if self.rng.randrange(
                                total_p + total_o) < total_o else p]
                    else:
                        # Step74：無 target 安全預設只拆自己
                        sides = [p]
                    # Step99A：追蹤本次是否破壞了自己的護符
                    # 實體（target_is_my_amulet 旗標）。
                    _amulet_destroyed = False
                    _own_amulet_destroyed = False
                    for side in sides:
                        # Step137：土之印護符免疫能力破壞，
                        # 不計入可破壞護符數。
                        # Step159：無身分護符（amulet_count
                        # 超出實體數，如感知匯入狀態）同為
                        # 可破壞護符；舊版只算實體，翼天
                        # 進化破壞全部自己護符時未知護符
                        # 不被破壞、ally_amulet_destroyed
                        # 亦不分派。self 自毀只拆自身實體。
                        _unknown = 0 if target == "self" else max(
                            0, self.amulet_count[side]
                            - len(self.amulet_entities[side]))
                        total = sum(
                            1 for _e in self.amulet_entities[side]
                            if not self._is_earth_sigil_card(
                                _e.get("card"))) + _unknown
                        # 線A11：明文 target_count=0 不破壞
                        # （原 max(1,...) 仍拆 1 張，同 Step99
                        # 隨機目標 count=0 語意）；未填維持 1。
                        n = total if str(target).startswith("all") \
                            else min(total, max(
                                0, int(act["target_count"]) if act.get("target_count") is not None else 1))  # 線JX255
                        # 線G19：self 自毀身分守衛——執行卡非場上
                        # 護符實體（從者破壞這張卡片等）時不誤拆
                        # 最後登記的其他護符。
                        if target == "self" and not any(
                                _e.get("card") is card
                                for _e in
                                self.amulet_entities[side]):
                            n = 0
                        # Step72B：已知身分護符優先被破壞並觸發
                        # 其謝幕曲、進墓地（原版只扣計數）；
                        # 其次土之印，最後未知計數。
                        _snap = {id(_e) for _e in
                                 self.amulet_entities[side]}
                        while n > 0 and any(
                                id(_e) in _snap and
                                not self._is_earth_sigil_card(
                                    _e.get("card"))
                                for _e in
                                self.amulet_entities[side]):
                            # Step74：self 自毀拆自身實體（以
                            # 執行中卡片身分比對），非最後登記
                            _idx = max(
                                _i for _i, _e in enumerate(
                                    self.amulet_entities[side])
                                if id(_e) in _snap)
                            if str(target).startswith("random"):
                                # 線A11：隨機破壞須在可破壞實體
                                # 中均勻抽選，原永遠拆最後登記者。
                                _cands = [
                                    _i for _i, _e in enumerate(
                                        self.amulet_entities[side])
                                    if id(_e) in _snap and
                                    not self._is_earth_sigil_card(
                                        _e.get("card"))]
                                _idx = _cands[self.rng.randrange(len(_cands))]
                            if target == "self":
                                for _i, _e in enumerate(
                                        self.amulet_entities[side]):
                                    if _e["card"] is card:
                                        _idx = _i
                                        break
                            if self._is_earth_sigil_card(
                                    self.amulet_entities[side][
                                        _idx].get("card")):
                                _idx = next(
                                    _i for _i, _e in enumerate(
                                        self.amulet_entities[side])
                                    if not self._is_earth_sigil_card(
                                        _e.get("card")))
                            entity = self.amulet_entities[side].pop(
                                _idx)
                            self.amulet_count[side] = max(
                                0, self.amulet_count[side] - 1)
                            # Step99A：實體護符被破壞才計旗標
                            # （土之印/未知計數的扣除不計）。
                            _amulet_destroyed = True
                            if side == p:
                                _own_amulet_destroyed = True
                            self._note_destroyed_card(
                                side, entity["card"])
                            for _i, _c in enumerate(
                                    self.pending_act[side]):
                                if _c is entity["card"]:
                                    del self.pending_act[side][_i]
                                    break
                            n -= 1
                            if self._is_evidence_card(
                                    entity["card"]):
                                self._sync_evidence_count(
                                    side, force=True)
                            if self._is_earth_sigil_card(
                                    entity["card"]):
                                self._sync_earth_sigils(
                                    side, force=True)
                            self.execute_compiled_branches(
                                entity["card"],
                                trigger="last_words", owner=side)
                            self._fire_left_field(
                                side, entity["card"])
                            # Step99 D2：護符被破壞——謝幕曲後
                            # 分派 ally_amulet_destroyed（10964120；
                            # 仿 _cleanup_dead_followers 先謝幕曲
                            # 後 ally_follower_destroyed 的順序）
                            self._fire_board_triggers(
                                side, "ally_amulet_destroyed",
                                context_card=entity["card"])
                            self._fire_board_triggers(
                                1 - side, "opp_amulet_destroyed",
                                context_card=entity["card"])
                        # Step159：實體破壞後剩餘名額破壞
                        # 無身分護符：逐張扣計數、進墓地
                        # 計數、分派 ally_amulet_destroyed
                        # （身分未知故無謝幕曲/context，
                        # 名稱過濾自然不命中）。土之印實體
                        # 免疫，不在此扣除攜帶數。
                        while n > 0 and _unknown > 0:
                            _unknown -= 1
                            n -= 1
                            self.amulet_count[side] = max(
                                len(self.amulet_entities[side]),
                                self.amulet_count[side] - 1)
                            _amulet_destroyed = True
                            if side == p:
                                _own_amulet_destroyed = True
                            self._fire_board_triggers(
                                side, "ally_amulet_destroyed")
                            self._fire_board_triggers(
                                1 - side, "opp_amulet_destroyed")
                    # Step99A：有實體護符被破壞才設定旗標
                    # （未破壞任何實體時保留原值——通常為入口
                    # 清零的 False）；自己的護符被破壞為 True，
                    # 否則 False。置於迴圈之後，巢狀謝幕曲已
                    # 執行完畢，不被覆寫。
                    if _amulet_destroyed:
                        self._last_target_is_my_amulet[p] = \
                            _own_amulet_destroyed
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
                    # Step72B 連携數+N（編譯器約定）；線C8
                    # 負值不扣成負數（計數下限 0，同連擊）
                    _rs = opp if act.get("side") == "opp" else p
                    self.rally_count[_rs] = max(
                        0, self.rally_count[_rs] + val)
                    # Step217（Nai）：本回合連携只計入場
                    # 從者，連携數+N 不計入本回合。
                elif atype == "gain_faith":
                    # 線JZ255：信仰值無累計上限（Nai定版，
                    # 可超過5/10持續累積；佔格計入領袖區
                    # 上限5是另一件事）；負值段夾下限0。
                    # 線B8：side=opp 作用於敵方信仰。
                    _fs = opp if act.get("side") == "opp" else p
                    self.faith_count[_fs] = max(
                        0, self.faith_count[_fs] + val)
                    # Step360 信仰儀器：峰值＋負值付費完成
                    # （天槍-10/天劍-5；不足時上方已 break 不計）
                    _fp = getattr(self, "faith_peak", None)
                    if _fp is not None:
                        _fp[_fs] = max(_fp[_fs],
                                       self.faith_count[_fs])
                    if val < 0:
                        _fc = getattr(
                            self, "faith_completions", None)
                        if _fc is not None:
                            _fc[_fs] += 1
                elif atype == "faith_random_split":
                    # Step99B：天晶的深淵（90034330）：將當前
                    # faith_count 隨機拆為 X+Y+Z。均勻隨機組合
                    # （stars-and-bars：自 range(n+2) 無放回抽 2
                    # 個切點，切點間距即三份；每種組合等機率）；
                    # 合計嚴格等於 faith_count；faith=0 時三份
                    # 皆 0 且不消耗 rng。隨後：本分支剛召喚者
                    # +X/+X（永久增益；無剛召喚者時此段跳過，
                    # 回復/傷害照常）、回復主戰者 Y、敵主戰者
                    # 受 Z 傷。信仰值不消耗（原文未寫消耗）。
                    # rng 用 env.rng（determinized：clone 複製
                    # rng 狀態，同分支同拆分）。
                    _faith = max(0, int(getattr(
                        self, "faith_count", [0, 0])[p]))
                    # Step146：官方 Q&A 每點信仰獨立均勻分配
                    # 至三項（非 stars-and-bars 組合均勻）
                    _x = _y = _z = 0
                    for _ in range(_faith):
                        _r = self.rng.randrange(3)
                        if _r == 0:
                            _x += 1
                        elif _r == 1:
                            _y += 1
                        else:
                            _z += 1
                    for _side, _f in targets("just_summoned"):
                        if _x > 0:
                            _f.atk = max(0, _f.atk + _x)
                            _f.hp += _x
                            _f.max_hp = max(1, _f.max_hp + _x)
                            self.execute_compiled_branches(
                                _f.card_data, trigger="self_buffed",
                                owner=_side, self_follower=_f)
                    if _y > 0:
                        self._heal_leader(p, _y)
                    if _z > 0:
                        self._damage_leader(opp, _z)
                        # 線E26：信仰分配屬能力傷害，潛行
                        # 從者造成傷害後解除（同 dmg_face；
                        # 原只補吸血漏解除）。
                        if self_follower is not None:
                            self_follower.lose_ambush()
                        if self_follower is not None and getattr(
                                self_follower, "drain", False):
                            self._heal_leader(
                                p, self_follower.atk)

                # --- Step87 新 actions ---
                elif atype == "gain_emblem":
                    side = opp if act.get("side") == "opp" else p
                    # Step111D：紋章上限與同名去重（官方：領袖區最多 5 個，
                    # 同名紋章不重複獲得；第 6 個／重複者不獲得，其餘效果照常）。
                    # 以 token_name 去「紋章：」前綴比對（覆寫檔寫法不一：
                    # 11012310 含前綴、11064110 不含；既有 emblem name 亦
                    # 可能雙重前綴，故比對時雙方皆去前綴）。
                    _new_crest = str(
                        act.get("token_name") or card.get("name"))
                    _new_key = self._emblem_key(_new_crest)
                    _dup = bool(_new_key) and any(
                        self._emblem_key(e.get("name")) == _new_key
                        for e in self.emblems[side])
                    if len(self.emblems[side]) >= 5 or _dup:
                        pass
                    else:
                        emblem = {
                            "id": "emblem",
                            # 線H11：名稱只留一層前綴
                            "name": "紋章：" + _new_key,
                            "type": "amulet", "cost": 0, "atk": 0,
                            "hp": 0, "keywords": [],
                            "effects_v2": {
                                "target_mode": "none", "keywords": [],
                                "is_emblem": True,
                                "branches": act.get(
                                    "emblem_branches") or []},
                        }
                        try:
                            cd = int(act.get(
                                "emblem_countdown", -1))
                        except (TypeError, ValueError):
                            cd = -1
                        if cd >= 0:
                            emblem["countdown"] = cd
                        if act.get("emblem_suppress_fanfare_enhance"):
                            emblem["suppress_fanfare_enhance"] = True
                        self.emblems[side].append(emblem)
                elif atype == "remove_emblems":
                    sides = ([opp] if act.get("side") == "opp"
                             else [p] if act.get("side") == "my"
                             else [p, opp])
                    for side in sides:
                        _matched = [
                            e for e in self.emblems[side]
                            if not e.get("is_faith")
                            and (not act.get("filter_name")
                                 or act["filter_name"]
                                 in e.get("name", ""))]
                        if act.get("destroy_emblem"):
                            # 線JQ255：破壞紋章觸發謝幕曲（難眠魔女）
                            for _e in _matched:
                                self._expire_emblem(side, _e)
                        else:
                            self.emblems[side] = [
                                e for e in self.emblems[side]
                                if e not in _matched]
                elif atype == "banish_amulet":
                    # Step136：依 filter_trait/filter_name 精確
                    # 消失對象（舊版不論 filter 清空全部護符，
                    # 洛克塔的審問會誤放逐非證據護符）。消失
                    # 觸發 banished 分支（如理想鄉回血），不
                    # 進墓地、不觸發謝幕曲。
                    sides = ([opp] if act.get("side") == "opp"
                             else [p] if act.get("side") == "my"
                             else [p, opp])
                    for side in sides:
                        for entity in list(
                                self.amulet_entities[side]):
                            ecard = entity.get("card") or {}
                            if act.get("filter_trait") and not \
                                    self._trait_ok(
                                        ecard,
                                        act["filter_trait"]):
                                continue
                            if act.get("filter_name") and \
                                    act["filter_name"] not in \
                                    str(ecard.get("name") or ""):
                                continue
                            self._banish_amulet_entity(
                                side, entity)
                        if act.get("filter_trait") == "證據" \
                                and not self._evidence_entities(
                                    side):
                            # 無實體身分（感知快照）時證據估計
                            # 值一併歸零。
                            self.evidence_count[side] = 0
                elif atype == "adjust_countdown":
                    # target=self：自身護符/紋章；filter_name：同名；
                    # all_my_followers：自己全部護符；side=opp 敵方
                    sides = [opp] if act.get("side") == "opp" else [p]
                    for side in sides:
                        _ents = list(self.amulet_entities[side])
                        _embs = list(self.emblems[side])
                        # Step154：明文 target_count＝隨機指定 N 張
                        # （羅德歐進化隨機1張月影指環倒數+1，此前
                        # 全部同名一併+1）；無 target_count 維持
                        # 全部符合者（既有覆寫皆未填，行為不變）。
                        if "target_count" in act:
                            # 線G8：隨機池含紋章（無
                            # target_count 時紋章本就一併
                            # 調整，原 target_count 路徑
                            # 誤排除紋章）。
                            _pool = [("amulet", e) for e in _ents
                                     if e.get("countdown")
                                     is not None
                                     and (target != "self"
                                          or e["card"] is card)
                                     and (not act.get("filter_name")
                                          or act["filter_name"] in
                                          e["card"].get("name", ""))]
                            _pool += [("emblem", e) for e in _embs
                                      if e.get("countdown")
                                      is not None
                                      and (target != "self"
                                           or e is card)
                                      and (not act.get("filter_name")
                                           or act["filter_name"] in
                                           e.get("name", ""))]
                            try:
                                _n = max(0, int(act.get(
                                    "target_count") or 0))
                            except (TypeError, ValueError):
                                _n = 0
                            _picked = self.rng.sample(
                                _pool, min(_n, len(_pool))) \
                                if _pool and _n else []
                            _ents = [e for k, e in _picked
                                     if k == "amulet"]
                            _embs = [e for k, e in _picked
                                     if k == "emblem"]
                        for entity in _ents:
                            # 線C：前一張歸零謝幕曲可能已破壞
                            # 本張，已離場者不重複調整/移除
                            if not any(e is entity for e in
                                       self.amulet_entities[side]):
                                continue
                            if target == "self" and entity[
                                    "card"] is not card:
                                continue
                            if act.get("filter_name") and act[
                                    "filter_name"] not in entity[
                                    "card"].get("name", ""):
                                continue
                            if entity.get("countdown") is not None:
                                entity["countdown"] += val
                                # 線H15：調整0不觸發歸零破壞
                                # （倒數0實體待回合開始結算，
                                # 零調整原誤拆並發謝幕曲）。
                                if val < 0 and \
                                        entity["countdown"] <= 0:
                                    self.amulet_entities[side].remove(
                                        entity)
                                    self.amulet_count[side] = max(
                                        0, self.amulet_count[side] - 1)
                                    self._note_destroyed_card(
                                        side, entity["card"])
                                    if entity["card"] in \
                                            self.pending_act[side]:
                                        self.pending_act[side].remove(
                                            entity["card"])
                                    if self._is_evidence_card(
                                            entity["card"]):
                                        self._sync_evidence_count(
                                            side, force=True)
                                    if self._is_earth_sigil_card(
                                            entity["card"]):
                                        self._sync_earth_sigils(
                                            side, force=True)
                                    self.execute_compiled_branches(
                                        entity["card"],
                                        trigger="last_words",
                                        owner=side)
                                    self._fire_left_field(
                                        side, entity["card"])
                                    # Step99 D2：倒數歸零破壞亦分派
                                    # ally_amulet_destroyed（同上）
                                    self._fire_board_triggers(
                                        side, "ally_amulet_destroyed",
                                        context_card=entity["card"])
                                    self._fire_board_triggers(
                                        1 - side,
                                        "opp_amulet_destroyed",
                                        context_card=entity["card"])
                        for emblem in _embs:
                            if not any(e is emblem for e in
                                       self.emblems[side]):
                                continue
                            if target == "self" and emblem is not card:
                                continue
                            if act.get("filter_name") and act[
                                    "filter_name"] not in emblem.get(
                                    "name", ""):
                                continue
                            if not emblem.get("is_faith") and \
                                    emblem.get("countdown") is not None:
                                emblem["countdown"] += val
                                if val < 0 and \
                                        emblem["countdown"] <= 0:
                                    self._expire_emblem(side, emblem)
                elif atype == "distribute_damage":
                    # 分配傷害（Nai 定版）：自己視角看對手
                    # 由右到左（boards 清單順序）依序分配，
                    # 每隻最多分配到目前體質；障壁只分 1 點；
                    # 傷害上限者分配額照體質計、實際傷害轉換
                    # （巨化熊 5/5 分配 5、實傷 3，餘 1 往左）。
                    # 含主戰者時餘量打主戰者；僅從者時總體質
                    # 不足的餘量全部分配給最左邊從者。
                    _dist_dealt = False
                    remaining = val
                    include_leader = target in (
                        "all_opp_followers_and_leader",
                        "all_my_followers_and_leader",
                        "all_followers_and_leaders")
                    # 線AH254：自方/雙方分配原忽略 target 一律
                    # 誤打敵方。己方場面自己視角右到左＝進場
                    # 順序反序；雙方序官方未定版[近似]：先敵方
                    # 右到左、再己方右到左，含主戰者餘量先打
                    # 敵主戰者（all_my 則打自己主戰者）。
                    if target in ("all_my_followers",
                                  "all_my_followers_and_leader"):
                        _sides = [(p, list(reversed(
                            self.boards[p])))]
                        _leader_side = p
                    elif target in ("all_followers",
                                    "all_followers_and_leaders",
                                    "all_other_followers"):
                        _sides = [(opp, list(self.boards[opp])),
                                  (p, list(reversed(
                                      self.boards[p])))]
                        _leader_side = opp
                    else:
                        _sides = [(opp, list(self.boards[opp]))]
                        _leader_side = opp
                    _alloc = []
                    for _side, _board in _sides:
                        for f in _board:
                            if remaining <= 0:
                                break
                            if f.hp <= 0:
                                continue
                            if target == "all_other_followers" \
                                    and f is self_follower:
                                continue
                            # Step199：免傷/超進化無敵比照障壁只分
                            # 1 點，餘額往左/打主戰者，不整額浪費。
                            # 超進化無敵僅控制者自己回合（官方：
                            # 自己回合傷害歸零且不被能力破壞），
                            # _is_invincible 已含 side==active。
                            _capped = getattr(f, "barrier", False) or \
                                getattr(f, "immune_damage", False) or \
                                self._is_invincible(_side, f)
                            dmg = min(remaining,
                                      1 if _capped else f.hp)
                            _alloc.append([_side, f, dmg])
                            remaining -= dmg
                    if remaining > 0 and _alloc \
                            and not include_leader:
                        _alloc[-1][2] += remaining
                        remaining = 0
                    _sim_owner = self._begin_simultaneous_damage()
                    for _side, f, dmg in _alloc:
                        dealt = self._damage_follower(
                            _side, f, dmg)
                        _dist_dealt = _dist_dealt or dealt > 0
                        # 線A14（Step212 Nai）：分配傷害同屬
                        # 能力傷害，必殺破壞實際受傷的敵從者
                        # （障壁/免傷實傷 0 不破壞；己方從者
                        # 不因己方必殺來源被破壞）。
                        if dealt > 0 and _side == opp \
                                and self_follower is not None \
                                and getattr(self_follower,
                                            "bane", False) \
                                and not self._is_invincible(_side, f) \
                                and not getattr(
                                    f,
                                    "cannot_be_destroyed_by_effects",
                                    False):
                            f.hp = 0
                    self._flush_simultaneous_damage(_sim_owner)
                    if remaining > 0 and include_leader:
                        self._damage_leader(_leader_side, remaining)
                        _dist_dealt = True
                    if _dist_dealt and self_follower is not None:
                        self_follower.lose_ambush()
                        # 線A14：吸血分配傷害回復（量看攻擊力，
                        # 一次動作只回一次，同全體傷害）。
                        if getattr(self_follower, "drain", False):
                            self._heal_leader(
                                p, self_follower.atk)
                    self._cleanup_dead_both(p)
                elif atype == "swap_atk_hp":
                    if self_follower is not None:
                        self_follower.atk, self_follower.hp = (
                            self_follower.hp, self_follower.atk)
                        self_follower.max_hp = max(
                            self_follower.max_hp, self_follower.hp)
                        # Step199：互換後 hp<=0（0 攻）立即破壞
                        self._cleanup_dead_both(p)
                    else:
                        card["atk"], card["hp"] = (
                            int(card.get("hp", 0) or 0),
                            int(card.get("atk", 0) or 0))
                elif atype == "add_to_deck":
                    # 線B11：value<=0 不生成、不洗牌
                    # 線JU255B：source=destroyed_highest_cost
                    # （10901310 輪迴轉衝）隨機將1張與「本次
                    # 對戰中自己已被破壞且原始消費最高的從者
                    # 卡」同名的卡片洗入牌堆：已破壞池從者中
                    # 取印刷費用最高者，同費隨機；複本為原卡
                    # 身分（重置費用/增益修正），不移除池中
                    # 真卡；無已破壞從者時不生成、不洗牌。
                    if act.get("source") == \
                            "destroyed_highest_cost":
                        self._ensure_state()
                        _pool = [
                            c for c in self.destroyed_cards[p]
                            if c.get("_entered_field")
                            and self._normalized_card_type(c)
                            == "follower"]
                        if _pool and val > 0:
                            _top = max(
                                _cost_int(c.get("cost", 0))
                                for c in _pool)
                            _cand = [
                                c for c in _pool
                                if _cost_int(c.get("cost", 0))
                                == _top]
                            for _ in range(val):
                                _pick = _cand[
                                    self.rng.randrange(
                                        len(_cand))]
                                gen = self._reset_cost_mods(
                                    dict(_pick))
                                gen.pop("_entered_field", None)
                                for _k in ("evolved",
                                           "super_evolved",
                                           "silenced"):
                                    gen.pop(_k, None)
                                self.decks[p].append(gen)
                            self.rng.shuffle(self.decks[p])
                    else:
                        for _ in range(max(0, val)):
                            gen = self._generated_card(act, card)
                            self.decks[p].append(gen)
                        if val > 0:
                            self.rng.shuffle(self.decks[p])
                elif atype == "buff_hand_follower":
                    # Step150：target_count>0 為指定 N 張（運載翼龍
                    # 進化時指定手牌 1 張 +2/+2），此前忽略上限
                    # 全手牌從者一併增益。手牌指定無動作槽位，
                    # 以攻血合計最高、次高印刷費用近似玩家選擇
                    # （同 buff_hand_follower_single）；無
                    # target_count 維持全體增益。
                    # 線A26：side=opp 作用於敵方手牌（原誤加自己）
                    _hside = opp if act.get("side") == "opp" else p
                    _pool = [c for c in self.hands[_hside]
                             if self._normalized_card_type(c) == "follower"
                             and self._card_filter_ok(act, c)]
                    _tc = int(act.get("target_count", 0) or 0)
                    if 0 < _tc < len(_pool):
                        _pool = sorted(
                            _pool,
                            key=lambda c: (
                                int(c.get("atk", 0) or 0)
                                + int(c.get("hp", 0) or 0),
                                int(c.get("cost", 0) or 0)),
                            reverse=True)[:_tc]
                    for c in _pool:
                        self._note_buff_base(c)
                        c["atk"] = max(0, int(
                            c.get("atk", 0) or 0) + val)
                        c["hp"] = max(1, int(
                            c.get("hp", 0) or 0) + sec)
                elif atype == "buff_hand_follower_single":
                    # Step103A2（10853110 誠實的詛咒師‧絲姞進化時）：
                    # 指定 1 張自己手牌中的從者卡 +value/+sec。
                    # 手牌指定無 ACTION_SIZE 槽位（t_idx 只編戰場
                    # 目標；transform_hand_card 同例），故以啟發式
                    # 近似玩家選擇：攻血合計最高者，次高印刷費用，
                    # 全同取手牌中最前者（與戰場 best() 同例，
                    # max atk+hp）。無符合手牌從者時不發動。
                    # filter（_card_filter_ok）照常過濾。
                    # 線C24：side=opp 作用於敵方手牌（原誤加自己）
                    _hside = opp if act.get("side") == "opp" else p
                    _pool = [c for c in self.hands[_hside]
                             if self._normalized_card_type(c) == "follower"
                             and self._card_filter_ok(act, c)]
                    if _pool:
                        _best = max(
                            _pool,
                            key=lambda c: (
                                int(c.get("atk", 0) or 0)
                                + int(c.get("hp", 0) or 0),
                                int(c.get("cost", 0) or 0)))
                        self._note_buff_base(_best)
                        _best["atk"] = max(0, int(
                            _best.get("atk", 0) or 0) + val)
                        _best["hp"] = max(1, int(
                            _best.get("hp", 0) or 0) + sec)
                elif atype == "gain_keyword_hand":
                    # just_added_hand 目標優先
                    pool = (list(getattr(self, "_last_added_hand", []))
                            if target == "just_added_hand"
                            else [c for c in self.hands[p]
                                  if self._card_filter_ok(act, c)])
                    for c in pool:
                        # 線C9：身分比對（dict 相等會誤傷
                        # 同內容既有卡/漏改真正手牌實例）
                        # 線C11：只授予手牌從者（原法術亦
                        # 被塞 storm 等關鍵字）；暫時授予
                        # 登記到期（原 duration 被忽略變永久）
                        if any(c is _h for _h in self.hands[p]) \
                                and kw and \
                                self._normalized_card_type(c) \
                                == "follower":
                            _dur = act.get("duration", "")
                            _had = kw in (c.get("keywords")
                                          or []) or kw in (
                                (c.get("effects_v2") or {})
                                .get("keywords") or [])
                            if not _had and _dur not in (
                                    "", "permanent", None):
                                _mode = (
                                    "next" if _dur
                                    == "until_next_turn_end"
                                    and p == self.active
                                    else "own" if _dur in (
                                        "until_opp_end_of_turn",
                                        "until_end_of_opponent_turn",
                                        "until_next_turn_end")
                                    else "any")
                                c["_hand_temp_keywords"] = list(
                                    c.get("_hand_temp_keywords")
                                    or []) + [(kw, _mode)]
                            self._note_buff_base(c)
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
                    pool = list(self.decks[opp]) if val > 0 else []
                    self.rng.shuffle(pool)
                    seen, copied = set(), []
                    # 線D13：value<=0 不複製（原先 append
                    # 後才判 len>=val，0/負值仍複製1張）
                    for c in pool if val > 0 else []:
                        if c.get("name") in seen:
                            continue
                        seen.add(c.get("name"))
                        copied.append(c)
                        if len(copied) >= val:
                            break
                    self._last_added_hand = []
                    for c in copied:
                        if len(self.hands[p]) < MAX_HAND:
                            nc = self._fresh_hand_copy(c, p)
                            self.hands[p].append(nc)
                            self._last_added_hand.append(nc)
                elif atype == "copy_opp_hand_to_hand":
                    # Step99E（10912120 溫泉度假村的獼猴）：隨機複製
                    # 敵方手牌 value 張不同名卡加入自己手牌（不移除
                    # 敵方手牌真卡；複製體費用/效果以原卡為準；
                    # 登記 _last_added_hand）。與 copy_opp_deck_to_hand
                    # 對稱，來源是敵方手牌——source 欄位不另立值：
                    # source 語意皆以執行方為準（summon_from_deck
                    # 的 "hand" 指自己手牌），無「敵方手牌」值，
                    # 故另立 action。敵方手牌為空或手牌滿時不發動、
                    # 不報錯；value 張不同名（與牌堆版同例）。
                    pool = list(self.hands[opp]) if val > 0 else []
                    self.rng.shuffle(pool)
                    seen, copied = set(), []
                    for c in pool if val > 0 else []:  # 線D13
                        if c.get("name") in seen:
                            continue
                        seen.add(c.get("name"))
                        copied.append(c)
                        if len(copied) >= val:
                            break
                    self._last_added_hand = []
                    for c in copied:
                        if len(self.hands[p]) < MAX_HAND:
                            nc = self._fresh_hand_copy(c, p)
                            self.hands[p].append(nc)
                            self._last_added_hand.append(nc)
                elif atype == "gain_combo":
                    # 線A10：side=opp 作用於敵方連擊
                    _side = opp if act.get("side") == "opp" else p
                    self.combo_count[_side] = max(
                        0, self.combo_count[_side] + val)
                elif atype == "halve_opp_max_hp":
                    # 線CD255：WB 官方未查得奇數減半捨入原文，
                    # 維持既有 floor（15→7）不臆測；實體版
                    # Shadowverse EVOLVE 綜合規則 5.30.1 為
                    # 進位，屬不同遊戲，不可直接套用 WB。
                    # 待 Nai 實機/官方定版後再改。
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
                    # 線JQ255：filter_cost_in 費用集合（殘垣虐殺者
                    # 1/3/5/7/9）+ 實際消失數供分配傷害 X
                    _costs = act.get("filter_cost_in")
                    _before = len(self.decks[p])
                    if _costs:
                        _set = {int(v) for v in _costs
                                if isinstance(v, int)
                                and not isinstance(v, bool)}
                        self.decks[p] = [
                            c for c in self.decks[p]
                            if int(c.get("cost", 0) or 0) not in _set
                            or not self._card_filter_ok(act, c)]
                    else:
                        self.decks[p] = [
                            c for c in self.decks[p]
                            if not self._card_filter_ok(act, c)]
                    if not hasattr(self, "last_banished_deck_count"):
                        self.last_banished_deck_count = [0, 0]
                    self.last_banished_deck_count[p] = (
                        _before - len(self.decks[p]))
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
                        # Step99A：破壞的是從者，非自己護符卡。
                        self._last_target_is_my_amulet[p] = False
                elif atype == "buff_deck_followers":
                    # 線A26：side=opp 作用於敵方牌庫
                    _dside = opp if act.get("side") == "opp" else p
                    new_deck = []
                    for c in self.decks[_dside]:
                        if self._normalized_card_type(c) == "follower":
                            c = self._copy_card_dict(c)
                            self._note_buff_base(c, deck=True)
                            c["atk"] = max(0, int(
                                c.get("atk", 0) or 0) + val)
                            c["hp"] = max(1, int(
                                c.get("hp", 0) or 0) + sec)
                        new_deck.append(c)
                    self.decks[_dside] = new_deck
                elif atype == "gain_graveyard":
                    # 線E8：影子計數不為負（負值扣除夾 0，
                    # 同信仰夾限；原可扣成負數污染死靈術判定）
                    # 線D15：side=opp 作用於敵方墓地（同
                    # gain_combo/gain_faith）。
                    _gside = opp if act.get("side") == "opp" else p
                    self.graveyard[_gside] = max(
                        0, self.graveyard[_gside] + val)
                elif atype == "fuse":
                    # 線LN255 Nai 定版：效果融合同受「只能
                    # 自己回合＋一張卡一回合一次」限制；
                    # 非自己回合/已融過者不消耗素材直接跳過。
                    # 一次效果融多張素材屬同一次融合，照常。
                    if p != getattr(self, "active", None) \
                            or self._fused_this_turn(card):
                        continue
                    # 線C7：融合素材不得為執行中卡片自身
                    # （hand_fusion 內 fuse 原可把自己融掉）
                    _ft = act.get("filter_type") or "follower"
                    fodder = [i for i, c in enumerate(self.hands[p])
                              if c is not card
                              and (_ft == "card"
                                   or self._normalized_card_type(c)
                                   == _ft)]
                    fodder.sort(key=lambda i: self._effective_cost(self.hands[p][i]))
                    _fused = fodder[:val]
                    # Step91：融合消費合計（90072110 變身條件；
                    # 以素材印刷費用計，須在 pop 前計算）
                    _fused_cost = sum(
                        int(self.hands[p][i].get("cost", 0) or 0)
                        for i in _fused)
                    _fused_mats = [self.hands[p][i] for i in _fused]
                    for idx in sorted(_fused, reverse=True):
                        self.hands[p].pop(idx)
                    # Step99B：逐張素材處理——種類登記在執行中
                    # 卡片上（90073110 融合種類數），素材自身
                    # 的 hand_fused_as_material 變身則留手牌
                    # （90071210/20 核）；其餘素材照常送墓地。
                    # 融合計數照算實際消耗素材數（含變身留手者）。
                    for _mat in _fused_mats:
                        self._note_fused_kind(card, _mat)
                        _back = self._fuse_material_side_effect(
                            _mat, card, p)
                        if _back is not None:
                            self.hands[p].append(_back)
                        else:
                            # Step147：融合素材不成為影子
                            # （不計墓地數），身分保留供參照；
                            # 線Z254：標記未計數，回收不扣數
                            self.graveyard_cards[p].append(
                                {**_mat,
                                 "_graveyard_uncounted": True})
                    # Step74：只計實際消耗素材
                    self.fusion_count[p] += len(_fused)
                    self.fusion_cost_sum[p] += _fused_cost
                    # 線C7：此卡融合記錄與 _do_fusion 一致
                    # （fused_count 條件如痴迷的才女超進化）
                    card["fused_count"] = int(
                        card.get("fused_count", 0)) + len(_fused)
                    card["fused_cost_sum"] = int(
                        card.get("fused_cost_sum", 0)) + _fused_cost
                    if _fused:
                        self._mark_fused_this_turn(card)
                        self._fire_board_triggers(
                            p, "fusion_performed", context_card=card)
                elif atype == "trigger_fanfare":
                    # Step99C：再次發動入場曲（10604110 分支(4)
                    # 「使這張卡片的【入場曲】發動」）。嵌套呼叫
                    # 重新執行全部 fanfare 分支，含 random_group
                    # 重新隨機挑選；若 (4) 再次被抽中則再遞迴，
                    # 以 _trigger_depth<8 為上限防無限遞迴（外層
                    # 入場曲執行時深度已 >=1，故至多再巢狀觸發
                    # 約 7 層；達上限時此 action 無效果）。
                    # 注意：此 action 不推進 _trigger_depth 以外
                    # 的狀態；被沉默的從者由巢狀呼叫入口擋下。
                    if self._trigger_depth < 8:
                        self._trigger_depth += 1
                        try:
                            self.execute_compiled_branches(
                                card, trigger="fanfare", t_idx=t_idx,
                                owner=p, self_follower=self_follower,
                                chosen_opp=chosen_opp,
                                chosen_my=chosen_my,
                                context_follower=context_follower,
                                _fanfare_refire=True)
                        finally:
                            self._trigger_depth -= 1
        # 線LA255：爆能費已於出牌預覽總付（_play_cost_preview
        # 取最高可付段），但 enhance_played 原只在爆能分支
        # 實際執行時分派；分支因融合素材不足/evolved_only/
        # sequence 未輪到等被跳過時，信仰（天劍）與爆能監視
        # 紋章漏觸發。分支未分派者於結算末補分派一次（補扣
        # 差額同分支路徑；出牌路徑差額為 0）。重發入場曲
        # （_fanfare_refire，_enhance_paid=True）不重複分派。
        if trigger == "fanfare" and not _fanfare_refire \
                and _chosen_enhance is not None \
                and not _enhance_paid:
            _diff = _chosen_enhance - (
                _enhance_base_cost
                if _enhance_base_cost is not None
                else self._effective_cost(card))
            if _diff > 0:
                self.cur_pp[p] -= _diff
            _enhance_paid = True
            self._dispatch_enhance_played(p, card)
        self._last_target_is_my_amulet[p] = _saved_target_flag[p]
        self._summoned_this_resolution = _saved_resolution
        return executed_count

    def _execute_legacy_effects(self, card: dict, t_idx: int):
        p, opp = self.active, 1 - self.active
        eff = card.get("effects", {})
        self._draw_cards(p, int(eff.get("draw", 0)))
        self._damage_leader(opp, int(eff.get("dmg_face", 0)))
        self._ensure_state()
        self._heal_leader(p, int(eff.get("heal", 0) or 0))
        if eff.get("ramp", 0):
            # 線B6：legacy ramp 依 value 增加（原只 +1），
            # 上限 10 與 compiled ramp 一致；只加上限不加現值。
            self.max_pp[p] = min(
                10, self.max_pp[p] + int(eff.get("ramp", 0)))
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
        self._first_lethal = None  # Step111E：每步重計首次致死
        self._deck_out = None
        p, opp = self.active, 1 - self.active

        if action < 117:
            c_idx, t_idx = action // 13, action % 13
            # Step99B：無法使用的卡（90071210/20 核）出牌前守衛：
            # validate_action 已由 legal mask 擋下，此處防
            # skip_validation 直呼 step 的旁路。
            _peek = self.hands[p][c_idx] \
                if c_idx < len(self.hands[p]) else None
            if _peek is not None and (_peek.get("unusable") or (
                    _peek.get("effects_v2") or {}).get("unusable")):
                self.last_illegal_action = (action, "無法使用的卡片")
                self.illegal_count = getattr(
                    self, "illegal_count", 0) + 1
                return False
            _play_snap = self._hand_snapshot_keys(p)
            # 線BG255：敵方監視快照（結算中新進場/入手者不接收
            # 本次使用觸發，同 Step115C 自己側語意）
            _play_snap_opp = self._hand_snapshot_keys(1 - p)
            _play_board_opp = list(self.boards[1 - p])
            _play_amulets_opp = list(self.amulet_entities[1 - p])
            _play_emblems_opp = list(self.emblems[1 - p])
            card = self.hands[p].pop(c_idx)
            # 線JW255：替代形態打出（結晶護符/激奏法術）——
            # 換形態 dict 走既有護符/法術路徑，保留原 card_id
            # 與印刷費用（墓地/回收身分、Kandima 原費用判定）。
            _alt = self._alt_form(card, p)
            if _alt is not None:
                _alt_cost, _alt_kind, _alt_cd, _alt_br = _alt
                card = dict(card)
                card["original_cost"] = card.get("cost")
                # 線LK255B：暫存原卡身分供離場還原
                # （_restore_alt_form），替代形態不洩漏
                # 至手牌/已破壞池/墓地身分。
                card["_alt_orig_type"] = card.get("type")
                card["_alt_orig_cost"] = card.get("cost")
                card["_alt_orig_atk"] = card.get("atk")
                card["_alt_orig_hp"] = card.get("hp")
                card["_alt_orig_effects_v2"] = \
                    card.get("effects_v2")
                card["cost"] = _alt_cost
                card["type"] = ("amulet"
                                if _alt_kind == "crystallize"
                                else "spell")
                card["atk"] = 0
                card["hp"] = 0
                if _alt_cd is not None:
                    card["countdown"] = _alt_cd
                card["alt_form"] = _alt_kind
                card["effects_v2"] = {
                    "target_mode": "none", "keywords": [],
                    "branches": copy.deepcopy(_alt_br)}
                if _alt_cd is not None:
                    card["effects_v2"]["countdown"] = _alt_cd
            # 線D8：奧義計數前提為手牌（Nai確認），打出
            # 離手即凍結，之後回合/進化不再累加（場上
            # 後續分支不續漲至解放）。
            card["_skybound_frozen"] = self._metric(
                "skybound_count", p, card)
            # Step115C：出牌觸發快照——card_played／spell_played
            # 只分派給出牌時已在場者；出牌結算（融合／入場曲）中
            # 新進場者不接收本次出牌的觸發（事件發生時其尚未在
            # 場；如法術召喚的戰慄的海賊旗不被召喚法術本身扣倒
            # 數，官方倒數 7）。分派時仍須在場（沿用既有 live
            # 行為：結算中離場者不觸發）。剛打出的從者本就不在
            # 快照內（尚未進場），沿用既有排除語意。
            _play_board = list(self.boards[p])
            _play_amulets = list(self.amulet_entities[p])
            _play_emblems = list(self.emblems[p])
            # 線BJ255+CF255：敵方使用監視（opp_card_played）
            # 同走上方線BG255 出牌時快照（_play_board_opp／
            # _play_amulets_opp／_play_emblems_opp／
            # _play_snap_opp）——結算中新進場/入手的敵方
            # 監視者不接收本次使用事件，離場者分派時 live
            # 檢查排除（同 Step115C）；不另建重複快照。
            # Step111D：變身預判費用（90073110 破滅α→Ω 計 10 費；
            # 見 _transformed_play_cost）。非變身者回傳 None，行為不變。
            _cost_preview = self._transformed_play_cost(card, p)
            _paid = self._play_cost_preview(card, p)
            card["_paid_play_cost"] = _paid
            self.cur_pp[p] -= _paid
            # Step99E：記錄本局已使用的卡片原始消費（10903210
            # 崩亂的監獄‧阿茲弗特條件用；印刷費用 cost，不含
            # 手牌減費/增幅修正；融合素材、召喚複本、策動皆
            # 不經此處，不計入「已使用」）。
            try:
                # Step111D：變身出牌者記變身後印刷費用（Ω 10 費；
                # 10903210 條件用）；非變身者照舊記原印刷費用。
                self.used_costs[p].add(
                    int(_cost_preview)
                    if _cost_preview is not None
                    else int(card.get("cost", 0) or 0))
            except (TypeError, ValueError):
                pass
            c_type = self._normalized_card_type(card)
            # 連擊含本卡：使用卡片當下即計數，須在護符進場
            # 合併消失/法術增幅等觸發之前，否則該些觸發讀到
            # 的連擊少算本卡（從者 self_entered 原已含本卡，
            # 護符/法術路徑不一致）。
            # 線G8：倒數實體化至 card["countdown"]
            _cd = self._card_countdown(card)
            if _cd is not None and card.get("countdown") is None:
                card["countdown"] = _cd
            self.combo_count[p] += 1
            # 融合為手牌自選動作（165-245），打出時不再
            # 自動融合；未融合直接打出即不融合（玩家選擇）。
            if c_type == "spell":
                # 線A7：紋章型法術打出亦是使用法術，照常增幅
                self._apply_spellboost_to_hand(p, 1)
                if self._is_emblem_card(card):
                    # Step74：紋章型法術登記常駐，不進墓地
                    self._add_emblem(p, card)
                else:
                    _cd = self._card_countdown(card)
                    if _cd is not None and \
                            card.get("countdown") is None:
                        card["countdown"] = _cd
                    # 線LK255B：激奏法術形態墓地身分還原
                    # 原從者卡（結算中的 card 本體不動）。
                    self.graveyard_cards[p].append(
                        self._restore_alt_form(dict(card)))
            _entered_amulet = None
            if c_type == "amulet":
                # Step72B：紋章不佔格/不計護符；土之印只計
                # earth_sigils（fanfare 執行時 +1），原版同時
                # amulet_count+1 使護符數重複計 2。
                # 一般/倒數護符登記實體供倒數/謝幕曲/回合觸發。
                _v2 = card.get("effects_v2") or {}
                if self._is_emblem_card(card):
                    self._add_emblem(p, card)
                else:
                    # Step136：證據護符打出進場合併消失舊
                    # 證據護符並合計證據數（_enter_amulet_
                    # entity）；滿場騰格情境 legal mask 已放行。
                    _entered_amulet = self._enter_amulet_entity(
                        p, card,
                        countdown=self._card_countdown(card))
            summoned_follower = None
            if c_type == "follower" and not self._board_full(p):
                summoned_follower = Follower(card, summon_sick=True)
                self.boards[p].append(summoned_follower)
                # Step71：先登記進場歷史並觸發 self_entered；
                # fanfare 入場曲隨後執行，ally entered 維持
                # fanfare 後觸發的既有順序。
                _entered_watchers = self._record_follower_entered(
                    p, summoned_follower, fire_ally=False)
            # 策動近似（Step25B）：護符/法術的 act 能力於下個自己
            # 回合開始自動觸發，扣 act_cost PP 且經價值閘門；
            # 未觸發/可重複者保留佇列。從者 act 在場每回合開始
            # 同樣經 _try_act 觸發。無主動策動動作編碼為近似。
            v2 = card.get("effects_v2") or {}
            if c_type != "follower" and any(
                    br.get("trigger") == "act"
                    for br in v2.get("branches", [])) and not (
                        # 線AM254：護符滿場未進場（mask 正常
                        # 擋下，skip_validation 旁路）不登記策動
                        c_type == "amulet"
                        and not self._is_emblem_card(card)
                        and _entered_amulet is None):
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
                self._fire_entered_triggers(
                    p, summoned_follower,
                    watchers=_entered_watchers)
            # Step70 使用法術/卡片觸發（場上既有從者）
            # Step115C：走出牌時快照（見上方），不含結算中新進場者。
            if self._trigger_depth < 8:
                self._trigger_depth += 1
                try:
                    for f in _play_board:
                        if f.hp <= 0 or not any(
                                f is _g for _g in self.boards[p]):
                            continue
                        if c_type == "spell":
                            self.execute_compiled_branches(
                                f.card_data, trigger="spell_played",
                                owner=p, self_follower=f,
                                context_card=card)
                        # 線BU255：場上從者使用從者監視（使其…)
                        # 須以剛使用從者為 entered_follower 目標，
                        # 原僅紋章分派帶 context_follower
                        self.execute_compiled_branches(
                            f.card_data, trigger="card_played",
                            owner=p, self_follower=f,
                            context_card=card,
                            context_follower=summoned_follower)
                    # Step74：護符/紋章同樣接收使用觸發
                    self._ensure_state()
                    for _trig in (("spell_played", "card_played")
                                  if c_type == "spell"
                                  else ("card_played",)):
                        for entity in _play_amulets:
                            if not any(entity is _e for _e in
                                       self.amulet_entities[p]):
                                continue
                            self.execute_compiled_branches(
                                entity["card"], trigger=_trig,
                                owner=p, context_card=card,
                                context_follower=summoned_follower)
                        for emblem in _play_emblems:
                            if not any(emblem is _e for _e in
                                       self.emblems[p]):
                                continue
                            # Step103D：紋章 card_played 分支須以剛使用
                            # 的從者為 entered_follower 目標（11004110；
                            # 法術/護符使用時 summoned_follower 為
                            # None，目標解析自然回空，不誤觸）。
                            self.execute_compiled_branches(
                                emblem, trigger=_trig, owner=p,
                                context_card=card,
                                context_follower=summoned_follower)
                    # 線BJ255+CF255：敵方使用護符/從者監視——
                    # 分派給對手出牌時已在場的從者/護符/紋章
                    # （BG255 快照），owner=監視者側，類型由
                    # 分支 event_filter_type 過濾（無 filter=
                    # 任意卡片，護符含倒數）。召喚/拉牌不經
                    # 出牌路徑，不算「使用」。context_follower
                    # =剛打出的從者（entered_follower 目標；
                    # 法術/護符時 None 自然回空）。順序在自己
                    # 使用監視之後；僅此一處分派，勿與 BG255
                    # opp_spell_played 重複觸發 opp_card_played。
                    for f in _play_board_opp:
                        if f.hp <= 0 or not any(
                                f is _g
                                for _g in self.boards[opp]):
                            continue
                        self.execute_compiled_branches(
                            f.card_data,
                            trigger="opp_card_played",
                            owner=opp, self_follower=f,
                            context_card=card,
                            context_follower=summoned_follower)
                    for entity in _play_amulets_opp:
                        if not any(entity is _e for _e in
                                   self.amulet_entities[opp]):
                            continue
                        self.execute_compiled_branches(
                            entity["card"],
                            trigger="opp_card_played",
                            owner=opp, context_card=card,
                            context_follower=summoned_follower)
                    for emblem in _play_emblems_opp:
                        if not any(emblem is _e for _e in
                                   self.emblems[opp]):
                            continue
                        self.execute_compiled_branches(
                            emblem, trigger="opp_card_played",
                            owner=opp, context_card=card,
                            context_follower=summoned_follower)
                finally:
                    self._trigger_depth -= 1
            # Step141：手牌中「自己使用卡片時」觸發
            # （剛使用的卡已離手，不會自我觸發）
            self._fire_hand_triggers(
                p, "hand_card_played", context_card=card,
                snapshot_keys=_play_snap)
            # 線AT254：手牌中「自己使用法術時」監視（原 compile
            # 抑制 unsupported）；僅法術觸發，同出牌快照，
            # 剛使用的法術已離手不自我觸發。
            if c_type == "spell":
                self._fire_hand_triggers(
                    p, "hand_spell_played", context_card=card,
                    snapshot_keys=_play_snap)
            # 線BG255+CF255：敵方使用監視——場上從者/護符/紋章與
            # 手牌中監視者（原 compile 抑制、sim 無分派漏發）。
            # 場上 opp_card_played 已由線BJ255 於上方分派
            # （含 event_filter_type/context_follower），此處
            # 只補 opp_spell_played，避免重複觸發。
            _o = 1 - p
            if c_type == "spell" and self._trigger_depth < 8:
                self._trigger_depth += 1
                try:
                    _otrigs = ("opp_spell_played",)
                    for f in _play_board_opp:
                        if f.hp <= 0 or not any(
                                f is _g for _g in self.boards[_o]):
                            continue
                        for _trig in _otrigs:
                            self.execute_compiled_branches(
                                f.card_data, trigger=_trig,
                                owner=_o, self_follower=f,
                                context_card=card)
                    for _trig in _otrigs:
                        for entity in _play_amulets_opp:
                            if any(entity is _e for _e in
                                   self.amulet_entities[_o]):
                                self.execute_compiled_branches(
                                    entity["card"], trigger=_trig,
                                    owner=_o, context_card=card)
                        for emblem in _play_emblems_opp:
                            if any(emblem is _e for _e in
                                   self.emblems[_o]):
                                self.execute_compiled_branches(
                                    emblem, trigger=_trig,
                                    owner=_o, context_card=card)
                finally:
                    self._trigger_depth -= 1
            if c_type == "spell":
                self._fire_hand_triggers(
                    _o, "hand_opp_spell_played", context_card=card,
                    snapshot_keys=_play_snap_opp)
            self._fire_hand_triggers(
                _o, "hand_opp_card_played", context_card=card,
                snapshot_keys=_play_snap_opp,
                context_follower=summoned_follower)

        elif 117 <= action <= 121:
            self.ep[p] -= 1
            self.evolved_this_turn[p] = True
            f = self.boards[p][action - 117]
            f.atk += 2
            f.hp += 2
            f.max_hp += 2
            if getattr(f, "attacks_used", 0) \
                    < getattr(f, "attack_count", 1):
                f.can_attack = True
            if getattr(f, "entered_this_turn", False):
                f.evo_attack_this_turn = True
            f.evolved = True
            self._apply_evo_form(f)
            self.evolve_count[p] += 1
            _evo_snap = self._hand_snapshot_keys(p)
            self.execute_compiled_branches(f.card_data, trigger="evolve", owner=p, self_follower=f)
            self._fire_evolved_watchers(p, f, snapshot_keys=_evo_snap)

        elif 122 <= action <= 126:
            self.sep[p] -= 1
            self.evolved_this_turn[p] = True
            self.has_super_evolved[p] = True
            f = self.boards[p][action - 122]
            f.atk += 3
            f.hp += 3
            f.max_hp += 3
            if getattr(f, "attacks_used", 0) \
                    < getattr(f, "attack_count", 1):
                f.can_attack = True
            if getattr(f, "entered_this_turn", False):
                f.evo_attack_this_turn = True
            f.immune_turn = True
            f.evolved = True
            f.super_evolved = True
            f.super_traits_active = True  # Step207
            self._apply_evo_form(f)
            self.evolve_count[p] += 1
            _sevo_snap = self._hand_snapshot_keys(p)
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
            # Step184：超進化屬進化，進化/超進化監視皆觸發
            # 線H25：比照耗點進化帶事件時手牌快照——原超進化
            # 分支抽到的牌會誤收 hand_ally_evolved 觸發
            self._fire_evolved_watchers(
                p, f, sup=True, snapshot_keys=_sevo_snap)

        elif 127 <= action <= 156:
            rel = action - 127
            atk_idx, tgt_idx = rel // 6, rel % 6
            attacker = self.boards[p][atk_idx]
            attacker.can_attack = False
            attacker.attacked_this_turn = True
            # Step72B：潛伏攻擊後失去（原版永久不可被攻擊）
            attacker.lose_ambush()

            defender = (self.boards[opp][tgt_idx - 1]
                        if tgt_idx > 0 else None)
            attacker.attacks_used = getattr(
                attacker, "attacks_used", 0) + 1
            if tgt_idx == 0:
                self.attacked_leader_this_turn[p] = True
            # Step103B：本次攻擊目標是否為從者（tgt_idx>0 為從者、
            # ==0 為主戰者），供 ally_attack 紋章分支的
            # event_target_is_follower 讀取（10864110 躍進的姊妹）。
            self._last_attack_vs_follower = tgt_idx > 0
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
                # Step111C：超進化追擊 1 傷——交戰/突襲/被攻擊
                # 效果已破壞防禦者時（destroy/dmg 動作內已清理
                # 離場），官方規則仍計 1 傷（原分支直接清理、
                # 漏發）。防禦者因回手/放逐/變身/奪取離場時
                # hp > 0，不誤發；此分支此前無發傷點，不重複計數。
                if defender is not None and defender.hp <= 0 \
                        and self._super_traits(attacker):
                    self._damage_leader(opp, 1)
                self._cleanup_dead_both(p)
            elif attacker.hp <= 0:
                # Step111C：同上——攻擊者於觸發階段死亡、
                # 防禦者亦被其效果擊殺時，追擊 1 傷仍應發。
                if defender is not None and defender.hp <= 0 \
                        and self._super_traits(attacker):
                    self._damage_leader(opp, 1)
                self._cleanup_dead_followers(p)
                if defender is not None and defender.hp <= 0:
                    self._cleanup_dead_followers(opp)
            elif tgt_idx == 0:
                _dealt = self._damage_leader(
                    opp, attacker.atk, combat=True)
                # 線AL254：吸血看實傷（屏障擋下不回復，比照
                # 交戰吸血打屏障）；回復量仍看攻擊力 Step212
                if attacker.drain and _dealt > 0:
                    self._heal_leader(p, attacker.atk)
            elif defender is None or defender.hp <= 0:
                # Step23: strike/attacked 已擊殺 defender，不幽靈反擊，
                # 補 strike_destroy；drain 依實際傷害（0）不回復。
                defender_died = defender is not None
                # Step75：超進化追擊1傷含攻擊時能力破壞，
                # 綁超進化身分（原只綁 immune_turn 戰鬥擊殺）
                if defender_died and self._super_traits(attacker):
                    self._damage_leader(opp, 1)
                self._cleanup_dead_both(p)
                if defender_died and attacker.hp > 0:
                    self.execute_compiled_branches(
                        attacker.card_data, trigger="strike_destroy",
                        owner=p, self_follower=attacker)
            else:
                # 線B2/Step205：戰鬥傷害同時交換——雙方攻擊力
                # 先快照，follower_damaged 延後至交換與死亡
                # 清理後分派（受傷 buff 不進反擊）。
                _atk_atk, _def_atk = attacker.atk, defender.atk
                _simul = self._begin_simultaneous_damage()
                dealt = self._damage_follower(
                    opp, defender, _atk_atk, combat=True)
                _def_dealt = 0
                if not self._is_invincible(p, attacker):
                    _def_dealt = self._damage_follower(
                        p, attacker, _def_atk, combat=True)
                    # Step111B：必殺不看實際傷害——0 傷（攻擊力 0
                    # 或障壁抵銷）仍在傷害交換後破壞對方從者
                    # （GameWith 必殺說明／SV Evolve 綜合規則
                    # 12.14.2.1）。吸血仍以 dealt 計，不動。
                    # Step203：必殺屬能力破壞，抗能力破壞者
                    # 不被必殺破壞（只吃戰鬥傷害）。
                    if defender.bane and not getattr(
                            attacker,
                            "cannot_be_destroyed_by_effects",
                            False):
                        attacker.hp = 0
                if attacker.bane \
                        and not self._is_invincible(opp, defender) \
                        and not getattr(
                            defender,
                            "cannot_be_destroyed_by_effects",
                            False):
                    defender.hp = 0
                defender_died = defender.hp <= 0
                if attacker.drain and dealt > 0:
                    # Step212（Nai）：吸血回復量看攻擊力。
                    # Step225：回復移至同時交換+bane 判定後、
                    # 清理（謝幕曲）前——原夾在反擊前，
                    # leader_healed 監視 buff 可救活本應同歸
                    # 於盡的攻擊者，破壞同時結算。
                    self._heal_leader(p, attacker.atk)
                # 線KZ255：吸血僅主動攻擊方觸發，防禦反擊
                # 傷害不回復（官方術語表 Drain doesn't take
                # effect when defending；Nai 2026-12-15 截圖
                # 腐臭殭屍攻表裡偵探，防禦方誤回復）。推翻
                # 線E20 防禦者吸血。能力傷害吸血 Step212 不動。
                if defender_died and self._super_traits(attacker):
                    self._damage_leader(opp, 1)
                self._cleanup_dead_both(p)
                self._flush_simultaneous_damage(_simul)
                if defender_died and attacker.hp > 0 \
                        and attacker in self.boards[p]:
                    self.execute_compiled_branches(
                        attacker.card_data, trigger="strike_destroy",
                        owner=p, self_follower=attacker)
            # Step87 多次攻擊（attack_count，含雙重/三重）
            # 線A9：結算中被奪取/離場者不恢復（原覆寫奪取
            # 的 can_attack=False，殘留攻擊權到新控制者場上）
            if (attacker.hp > 0
                    and attacker in self.boards[p]
                    and getattr(attacker, "attacks_used", 1)
                    < getattr(attacker, "attack_count", 1)):
                # 線E16：只剩最後 1 次才標記 extra 已用
                attacker.extra_attack_used = (
                    getattr(attacker, "attacks_used", 1)
                    >= getattr(attacker, "attack_count", 1) - 1)
                attacker.can_attack = True
                attacker.attacked_this_turn = False

        elif action >= FUSION_ACTION_BASE:
            _rel = action - FUSION_ACTION_BASE
            if not self._do_fusion(p, _rel // MAX_HAND,
                                   _rel % MAX_HAND):
                # 線LN255：skip_validation 旁路亦拒絕
                # 非自己回合/同卡同回合第二次融合。
                self.last_illegal_action = (
                    action, "融合不合法（非自己回合或同卡本回合已融合）")
                self.illegal_count = getattr(
                    self, "illegal_count", 0) + 1
                return False

        elif ENGAGE_ACTION_BASE <= action < FUSION_ACTION_BASE:
            _j = action - ENGAGE_ACTION_BASE
            _ents = self._board_entities(p)
            if _j < len(_ents):
                _kind, _obj = _ents[_j]
                _card = _obj.card_data \
                    if _kind == "follower" \
                    else _obj.get("card") or {}
                if self._try_act(
                        _card, owner=p, manual=True,
                        self_follower=_obj
                        if _kind == "follower" else None):
                    if _kind == "follower":
                        _obj.acted_this_turn = True
                    else:
                        _obj["acted_this_turn"] = True

        elif action == 157:
            self.cur_pp[p] += 1
            self.extra_pp_used[0 if self.turn <= 5 else 1] = True

        elif action == 158:
            # 線G11：回合結束同時誘發快照——結算中新召喚/
            # 新獲得的從者/護符/紋章/洗回牌堆者本階段不觸發
            # （原各清單逐段現取，中途獲得的紋章會同階段
            # 誤發，與回合開始 Step115C 快照語意不一致）。
            self._ensure_state()
            _end_boards = (list(self.boards[p]),
                           list(self.boards[opp]))
            _end_amulets = (list(self.amulet_entities[p]),
                            list(self.amulet_entities[opp]))
            _end_emblems = (list(self.emblems[p]),
                            list(self.emblems[opp]))
            _end_deck = list(self.decks[p])
            self._fire_hand_triggers(p, "hand_end_of_turn")
            # 線BG255：手牌中敵方回合結束監視（p 結束=opp 視角）
            self._fire_hand_triggers(opp, "hand_opp_end_of_turn")
            # Step209：同時誘發結算前離場/死亡者不幽靈觸發
            for f in _end_boards[0]:
                if f in self.boards[p] and f.hp > 0:
                    self.execute_compiled_branches(f.card_data, trigger="end_of_turn", owner=p, self_follower=f)
                # 線V254：結束階段仍屬 p 回合，超進化保護
                # 不在此提前清除；切換後由回合開始刷新雙方
            for f in _end_boards[1]:
                if f in self.boards[opp] and f.hp > 0:
                    self.execute_compiled_branches(f.card_data, trigger="opp_end_of_turn", owner=opp, self_follower=f)
            # Step72B：護符/紋章的回合結束觸發（原版只有從者）
            self._ensure_state()
            for entity in _end_amulets[0]:
                if any(e is entity
                       for e in self.amulet_entities[p]):
                    self.execute_compiled_branches(
                        entity["card"], trigger="end_of_turn",
                        owner=p)
            for emblem in _end_emblems[0]:
                if any(e is emblem for e in self.emblems[p]):
                    self.execute_compiled_branches(
                        emblem, trigger="end_of_turn", owner=p)
            for entity in _end_amulets[1]:
                if any(e is entity
                       for e in self.amulet_entities[opp]):
                    self.execute_compiled_branches(
                        entity["card"],
                        trigger="opp_end_of_turn", owner=opp)
            for emblem in _end_emblems[1]:
                if any(e is emblem for e in self.emblems[opp]):
                    self.execute_compiled_branches(
                        emblem, trigger="opp_end_of_turn",
                        owner=opp)
            # Step163 牌堆中回合結束觸發（10904110 瞬念召喚）：
            # 只掃結束回合者自己的牌堆（快照迭代，召喚移除
            # 真卡不影響迭代；結算中洗回牌堆者本回合不觸發，
            # 同回合開始快照語意）。條件（如 used_costs 含
            # 1～8）由分支 condition 判定。
            for _dc in _end_deck:
                # 線G11：結算中已離開牌堆者不幽靈觸發
                if any(c is _dc for c in self.decks[p]) and any(
                        br.get("trigger") == "deck_end_of_turn"
                       for br in (_dc.get("effects_v2") or {})
                       .get("branches", [])):
                    # 線BV255：clone 牌堆卡與本體共享，結算前
                    # copy-on-write 換入複本（summon_self 身分
                    # 比對以複本對複本，語意不變），分支對卡
                    # 本身的改寫（buff_self/減費/uid 烙印）不
                    # 污染本體牌堆。
                    _dc_copy = self._copy_card_dict(_dc)
                    for _di, _dx in enumerate(self.decks[p]):
                        if _dx is _dc:
                            self.decks[p][_di] = _dc_copy
                            break
                    _dc = _dc_copy
                    self.execute_compiled_branches(
                        _dc, trigger="deck_end_of_turn", owner=p)
            for side in (p, opp):
                for f in self.boards[side]:
                    # Step103 A1：own_turn_end 只在持有者回合結束
                    # 時為真——到敵方回合結束為止的授予（如夏莉）
                    # 在授予者回合結束不清，只在目標持有者回合
                    # 結束時到期；until_end_of_turn 授予不受影響。
                    f.remove_temp_effects(own_turn_end=(side == p))
                self._cleanup_dead_followers(side)
            # Step99 D1：10704110 標記消失——被標記者於其持有
            # 者回合結束時消失（放逐：不觸發謝幕曲、不進墓地，
            # 僅發 ally_card_vanished）。只清結束回合者（p）
            # 場上者：攻擊者回合結束時，對方被標記者須存活
            # 至其自己回合結束才消失；且 end_of_turn 觸發已
            # 在本步先執行，被標記者的回合結束效果先結算再
            # 消失（順序近似，見報告）。
            # 線AD254：暫時奪取到期歸還——仍在奪取方場上者
            # 同實例移回原控制者（受傷/增益/進化狀態保留，
            # 非新進場、不重觸發入場監視；歸還方場滿時官方
            # 處置未查證，保守保留標記下回合結束再試，不
            # 捏造破壞/消失）。已離場/被永久奪取者標記已清
            # 或不在場，自動跳過。
            for _sd in (p, opp):
                for f in list(self.boards[_sd]):
                    _back_to = getattr(
                        f, "temp_steal_return_to", None)
                    if _back_to is None or _back_to == _sd:
                        continue
                    if self._board_full(_back_to):
                        continue
                    self.boards[_sd].remove(f)
                    f.temp_steal_return_to = None
                    f.can_attack = False
                    f.can_face = False
                    self.boards[_back_to].append(f)
            for f in list(self.boards[p]):
                # 線B36：前一消失者的 banished/消失監視已使
                # 後一標記者離場（回手/放逐/奪取）者不幽靈
                # 消失——原走快照未重查，banished 與消失監視
                # 重複分派、消失快照被覆寫，被奪取者甚至留在
                # 敵場同時「消失」。守衛放迴圈而非
                # _vanish_follower 本體：滿手回手路徑先移除
                # 再呼叫該函式屬合法消失，不得擋。
                if getattr(f, "vanish_at_own_turn_end", False) \
                        and f in self.boards[p]:
                    self._vanish_follower(p, f)
            self._cleanup_dead_followers(p)
            # Step26B 本回合減費到期：任一玩家回合結束皆清
            # 雙方 temp。until_end_of_turn 在對手回合中觸發
            # （謝幕曲/敵方回合效果）者於對手回合結束到期，
            # 不再保留至持有者下回合整回合（Step25 近似修正）。
            # end_of_turn/opp_end_of_turn 觸發在本步先執行，
            # 其授予的本回合減費同回合結束即到期。
            self._expire_cost_temp(p)
            self._expire_cost_temp(opp)
            # Step99C：到敵方回合結束為止的費用修正只在持有者
            # 回合結束時到期——此處 p 為結束回合者，故只清 p
            # 手牌的 opp_temp；施放者回合結束時敵方手牌的
            # opp_temp 保留至敵方回合結束。
            self._expire_cost_opp_temp(p)
            self._expire_hand_temp_keywords(p)

            # Step183：「本回合」計數器於回合切換時雙方一併
            # 歸零（原只清結束回合者 p，敵方回合中發生的抽牌/
            # 連携/連擊/策動會外洩到自己下一回合，貪婪等條件
            # 誤判成立）。此處在回合結束觸發之後、下一回合
            # 抽牌之前，結束觸發仍讀到本回合數值，回合抽牌
            # 計入新回合。
            self.combo_count = [0, 0]
            self._ensure_state()
            self.rally_this_turn = [0, 0]
            self.drawn_this_turn = [0, 0]
            # Step87 上回合攻擊主戰者歷史 + 本回合事件重置
            self.prev_attacked_leader[p] = bool(
                self.attacked_leader_this_turn[p])
            self.attacked_leader_this_turn[p] = False
            self.amulet_acted_this_turn = [0, 0]
            self.evidence_acted_this_turn = [0, 0]
            self.active = opp
            if self.active == (getattr(self, "first_player", 0) or 0):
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
                f.evo_attack_this_turn = False
            # 線V254：immune_turn 與 _is_invincible 同步刷新
            # 雙方——以 _super_traits 判定（先沉默後超進化
            # 特性仍生效，原以 silenced 誤清旗標）；非行動方
            # 超進化者保護關閉、旗標熄滅。
            for _side in (0, 1):
                for f in self.boards[_side]:
                    f.immune_turn = bool(
                        _side == self.active
                        and self._super_traits(f))

            # Step211：每回合一次/式神累計重置與紋章護符快照
            # 移至回合抽牌之前——回合抽牌的 card_drawn 觸發屬
            # 新回合（舊標記不擋第一次抽牌）；抽牌觸發新獲得
            # 的紋章/護符本回合開始不觸發不遞減（同 Step111D）。
            _a0 = self.active
            self.once_per_turn_used = {
                k for k in self.once_per_turn_used if k[0] != _a0}
            for _f in self.boards[_a0]:
                _used = getattr(_f, "once_used_branches", None)
                if _used:
                    _used.clear()
            self.destroyed_shikigami_atk_sum_turn[_a0] = 0
            self.destroyed_shikigami_hp_sum_turn[_a0] = 0
            _turn_start_emblems = list(self.emblems[_a0])
            _turn_start_amulets = list(self.amulet_entities[_a0])
            _o0 = 1 - _a0
            _turn_start_emblems_opp = list(self.emblems[_o0])
            _turn_start_amulets_opp = list(
                self.amulet_entities[_o0])
            # 線G11：從者同快照——抽牌/結算中新進場者
            # 本回合開始不觸發（原現取清單會誤發）。
            _turn_start_boards = (list(self.boards[_a0]),
                                  list(self.boards[_o0]))
            # 線AT254：手牌回合開始監視快照（抽牌前；本回合
            # 抽到的牌不在快照內，不觸發 hand_start_of_turn）
            _turn_start_hand_keys = \
                self._hand_snapshot_keys(_a0)
            self._activate_next_cost(_a0)
            # Step111A：回合開始抽牌一律走 _draw_cards——牌庫空
            # 即判負、手牌滿即燒牌（見 _draw_cards；Step72B：
            # 回合抽牌同樣觸發 card_drawn）。
            self._draw_cards(self.active, 1)

            # 回合開始（近似順序：PP 回復+抽牌後）：下回合減費
            # 生效、策動待觸發、場上 start_of_turn/act、
            # 敵方 opp_start。
            # Step28A（Gemini #5）：抽乾牌庫判負（或回合結束效果
            # 已致死）後不再跑回合開始觸發，避免死者 start_of_turn
            # 直傷翻盤；終局 winner 由下方統一判定。
            a, o = self.active, 1 - self.active
            if self.hp[a] > 0 and self.hp[o] > 0:
                # Step211：重置/快照已移至抽牌前（見上方）。
                # Step136：證據不隨回合累積（場上護符攜帶數）。
                # 策動獨立補丁：移除回合開始自動策動近似，
                # 改由主動動作 160-164 觸發，避免雙重觸發。
                # pending_act 佇列保留登記相容，不再消費。
                for _e in self.amulet_entities[a]:
                    _e["acted_this_turn"] = False
                for _f in self.boards[a]:
                    _f.acted_this_turn = False
                for f in _turn_start_boards[0]:
                    if f.hp > 0 and f in self.boards[a]:
                        self.execute_compiled_branches(
                            f.card_data, trigger="start_of_turn",
                            owner=a, self_follower=f)
                # Step72B：護符/紋章回合開始觸發
                # Step115C：走回合開始快照（見上方）：結算中新獲得
                # 者本回合不觸發。
                for entity in _turn_start_amulets:
                    if any(e is entity
                           for e in self.amulet_entities[a]):
                        self.execute_compiled_branches(
                            entity["card"],
                            trigger="start_of_turn", owner=a)
                for emblem in _turn_start_emblems:
                    if any(e is emblem for e in self.emblems[a]):
                        self.execute_compiled_branches(
                            emblem, trigger="start_of_turn",
                            owner=a)
                # 線AT254：手牌中「自己回合開始時」監視（原
                # compile 抑制 unsupported）；場上開始觸發後、
                # 敵方 opp_start 前分派，官方同時誘發選序
                # 未查證（未知，固定順序近似）。
                self._fire_hand_triggers(
                    a, "hand_start_of_turn",
                    snapshot_keys=_turn_start_hand_keys)
                for f in _turn_start_boards[1]:
                    if f.hp > 0 and f in self.boards[o]:
                        self.execute_compiled_branches(
                            f.card_data, trigger="opp_start_of_turn",
                            owner=o, self_follower=f)
                for entity in _turn_start_amulets_opp:
                    if any(e is entity
                           for e in self.amulet_entities[o]):
                        self.execute_compiled_branches(
                            entity["card"],
                            trigger="opp_start_of_turn", owner=o)
                for emblem in _turn_start_emblems_opp:
                    if any(e is emblem for e in self.emblems[o]):
                        self.execute_compiled_branches(
                            emblem, trigger="opp_start_of_turn",
                            owner=o)
                # 線BG255：手牌中敵方回合開始監視（o 手牌監視
                # a 回合開始；原 compile 抑制漏發）
                self._fire_hand_triggers(o, "hand_opp_start_of_turn")
                # Step111D：紋章／倒數護符遞減移至全部回合開始觸發之後
                # （原在觸發前，使倒數 1 紋章的回合開始效果永不發動；
                # 官方：倒數減少與其他回合開始效果同時誘發、但最晚解決，
                # 其謝幕曲亦晚於其他效果。僅快照內者遞減，結算中新獲得／
                # 召喚者本回合不遞減；結算中已離場者跳過）。
                for emblem in _turn_start_emblems:
                    # 線JZ255：信仰非紋章、無倒數，整局常駐；
                    # 舊實體 countdown=-1 亦不得遞減 expire。
                    if emblem.get("is_faith") or \
                            emblem.get("countdown") is None or \
                            emblem.get("countdown", 0) < 0:
                        continue
                    if not any(e is emblem for e in self.emblems[a]):
                        continue
                    emblem["countdown"] -= 1
                    if emblem["countdown"] <= 0:
                        self._expire_emblem(a, emblem)
                # Step72B 倒數護符：持有者回合開始倒數-1，
                # 歸零破壞並觸發謝幕曲、進墓地、移除策動佇列。
                for entity in _turn_start_amulets:
                    if not any(e is entity
                               for e in self.amulet_entities[a]):
                        continue
                    if entity.get("countdown") is None:
                        continue
                    entity["countdown"] -= 1
                    if entity["countdown"] > 0:
                        continue
                    self.amulet_entities[a].remove(entity)
                    self.amulet_count[a] = max(
                        0, self.amulet_count[a] - 1)
                    self._note_destroyed_card(a, entity["card"])
                    if entity["card"] in self.pending_act[a]:
                        self.pending_act[a].remove(entity["card"])
                    if self._is_evidence_card(entity["card"]):
                        self._sync_evidence_count(a, force=True)
                    if self._is_earth_sigil_card(entity["card"]):
                        self._sync_earth_sigils(a, force=True)
                    self.execute_compiled_branches(
                        entity["card"], trigger="last_words",
                        owner=a)
                    self._fire_left_field(a, entity["card"])
                    # Step99 D2：倒數歸零破壞亦分派
                    # ally_amulet_destroyed（同上）
                    self._fire_board_triggers(
                        a, "ally_amulet_destroyed",
                        context_card=entity["card"])
                    self._fire_board_triggers(
                        1 - a, "opp_amulet_destroyed",
                        context_card=entity["card"])

        if (self.hp[0] <= 0 or self.hp[1] <= 0
                or getattr(self, "_first_lethal", None) is not None
                or self.turn > TURN_LIMIT):
            self.done = True
            # Step111E：首次致死方判負（對方勝）。此規則同時覆蓋：
            # (1) 依序傷害：先致死者先敗（蛇神的嗔怒／守衛犬右腕
            # Q&A，後續傷害與謝幕曲皆不翻盤）；(2) 同時傷害：
            # both_leaders 動作先傷行動方（p）再傷對方，故首次
            # 致死為行動方，行動方敗（阿拉加維／巴爾特紋章 Q&A）；
            # (3) 致死後回復：首次致死已記錄，回復不救回
            # （守衛犬左腕可可 Q&A）。無記錄而雙方皆 <=0 時
            # （僅手設狀態可達）以後備規則行動方敗北處理。
            if getattr(self, "_first_lethal", None) is not None:
                self.winner = 1 - self._first_lethal
            elif self.hp[0] <= 0 and self.hp[1] <= 0:
                self.winner = 1 - p
            elif self.hp[1] <= 0:
                self.winner = 0
            elif self.hp[0] <= 0:
                self.winner = 1
            else:  # Step132 超限依血量裁定（高者勝、同血和）
                self.winner = (0 if self.hp[0] > self.hp[1]
                               else 1 if self.hp[1] > self.hp[0]
                               else -1)
        return True

    def _class_identity_features(self, p, opp):
        """Step340 global 32-46：自己職業 7 維 one-hot＋
        對手職業 8 維（1-7＋unknown）。未啟用（A 臂）全零；
        啟用時對手未知/被 class dropout 遮蔽走 unknown 維，
        自己未知全零（不臆測）。遮蔽每局每視角決定一次
        （class_masked），搜尋 clone 沿用同局遮蔽。"""
        feats = [0.0] * 15
        if not class_identity_enabled():
            return feats
        classes = getattr(self, "player_class", (0, 0)) or (0, 0)
        try:
            my_c = int(classes[p] or 0)
        except (TypeError, ValueError, IndexError):
            my_c = 0
        try:
            opp_c = int(classes[opp] or 0)
        except (TypeError, ValueError, IndexError):
            opp_c = 0
        if 1 <= my_c <= 7:
            feats[my_c - 1] = 1.0
        masked = getattr(self, "class_masked", None)
        if masked is None:
            masked = self.class_masked = [None, None]
        if masked[p] is None:
            rate = class_dropout_rate()
            masked[p] = bool(rate > 0 and self.rng.random() < rate)
        if masked[p] or not (1 <= opp_c <= 7):
            feats[14] = 1.0  # unknown
        else:
            feats[7 + opp_c - 1] = 1.0
        return feats

    def encode_structured_state(self, db: CardDatabase) -> tuple:
        self._ensure_state()
        p, opp = self.active, 1 - self.active
        # Step 24: 單人模式血量 25 / 牌庫 45 超出訓練分布，
        # 比值夾在 [0,1] 避免 value 飽和至 -1（勝率顯示 0.0%）；
        # 一般對局數值不變，GLOBAL_DIM=18 契約不變。
        g_vec = np.array([
            _soft_tail(self.turn, 15.0),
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
            float(p == 1 - (getattr(self, "first_player", 0) or 0)),
            _soft_tail(self.combo_count[p], 10.0),
            _soft_tail(self.earth_sigils[p], 5.0),
            _soft_tail(self.graveyard[p], 30.0),
            _soft_tail(self.graveyard[opp], 30.0),
            float(self.has_super_evolved[p]),
            float(self.has_super_evolved[opp]),
            min(1.0, self.evidence_count[p] / 10.0),
            min(1.0, self.evidence_count[opp] / 10.0),
            min(1.0, self.faith_count[p] / 10.0),
            min(1.0, self.faith_count[opp] / 10.0),
            min(1.0, self.rally_count[p] / 20.0),
            min(1.0, self.rally_count[opp] / 20.0),
            min(1.0, self.fusion_count[p] / 10.0),
            min(1.0, self.fusion_count[opp] / 10.0),
            min(1.0, len(self.amulet_entities[p]) / 5.0),
            min(1.0, len(self.amulet_entities[opp]) / 5.0),
            min(1.0, len(self.emblems[p]) / 5.0),
            min(1.0, len(self.emblems[opp]) / 5.0),
            _soft_tail(self.earth_sigils[opp], 5.0),
            _soft_tail(self.combo_count[opp], 10.0),
        ] + self._class_identity_features(p, opp),
            dtype=np.float32)

        hand_mat = np.zeros((MAX_HAND, ITEM_DIM), dtype=np.float32)
        # 線C33：熱路徑局部化（bound method/快取 dict/奧義
        # 計數器先取）；數值與原版逐位相同，見各處註解。
        _cache = _HAND_FEATURE_CACHE
        _eff_cost = self._effective_cost
        _min = min
        _evo = int(getattr(self, "evolve_count", [0, 0])[p])
        _turn = int(self.turn)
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
            _get = c.get
            _v2 = _get("effects_v2") or {}
            _v2get = _v2.get
            fingerprint = (
                _get("atk", 0), _get("hp", 0),
                _get("type"), tuple(_get("keywords") or ()),
                # Step36：不 sorted——順序不同只會 cache miss
                # 重算，不會 stale；省每葉排序成本。
                tuple((_get("effects") or {}).items()),
                # Step331：類別特徵讀 branches/is_emblem/
                # fusion_target，指紋須涵蓋，防 stale 向量。
                branches_fingerprint(_v2get("branches")),
                bool(_v2get("is_emblem")),
                bool(_v2get("fusion_target")),
                tuple(_v2get("keywords") or ()),
                # 線C33：四旗標展開（原 genexpr 逐名查表，
                # 預設值求值順序與原版相同）。
                (bool(_v2get("untargetable",
                             _get("untargetable", False))),
                 bool(_v2get("immune_damage",
                             _get("immune_damage", False))),
                 bool(_v2get("cannot_attack",
                             _get("cannot_attack", False))),
                 bool(_v2get("double_attack",
                             _get("double_attack", False)))))
            cache_key = (id(db), id(c))
            hit = _cache.get(cache_key)
            if hit is not None and hit[0] is db and hit[1] is c \
                    and hit[2] == fingerprint:
                hand_mat[i] = hit[3]
            else:
                vec = db.card_to_feature_vector(c)
                if len(_cache) >= 16384:
                    _cache.clear()
                _cache[cache_key] = (db, c, fingerprint, vec.copy())
                hand_mat[i] = vec
            hand_mat[i, 0] = _eff_cost(c) / 10.0
            # 線C33：奧義計數內聯 _metric("skybound_count")
            # 公式（encode 開頭已 _ensure_state；evolve_count/
            # turn 於迴圈前取，迴圈內無狀態變更路徑）。
            _frozen = _get("_skybound_frozen")
            if _frozen is not None:
                _sky = int(_frozen)
            else:
                _base = _get("_skybound_base")
                _sky = (_turn + max(0, _evo - int(_base))
                        if _base is not None else _turn + _evo)
            # 線C33：fusion/enhance/act 三旗標單次掃描
            # （原三次 any 全掃；三者齊備即早停，
            # 結果與原版相同）。
            # Step331：爆能是 condition_type=enhance 而非
            # trigger（compile 產出、覆寫集 trigger=enhance
            # 為 0 張，舊旗標恆零）；融合含素材 payoff
            # 觸發與 fusion_target，不只 trigger=fusion。
            _has_fusion = has_fusion(c)
            _has_enhance = has_enhance(c)
            _has_act = any(
                _b.get("trigger") in ("act", "amulet_act")
                for _b in (_v2get("branches") or [])
                if isinstance(_b, dict))
            try:
                _sb = max(0, int(_get("spellboost_count", 0) or 0))
            except (TypeError, ValueError):
                _sb = 0
            # 線H15：倒數特徵以實際倒數欄位判定，不只看
            # type=3（生成/覆寫護符 type="amulet" 帶
            # countdown 原編碼為非倒數）。
            # 線C33：常見 type 值快路徑，判定與
            # _normalized_card_type 相同（int 2/3、字串
            # amulet/countdown_amulet/護符/倒數護符 為護符），
            # 其餘型別走原函式。
            _raw_type = _get("type")
            if str(_raw_type) in ("3", "countdown_amulet",
                                  "倒數護符"):
                _is_countdown = True
            elif type(_raw_type) is int:
                _is_countdown = (_raw_type in (2, 3)
                                 and self._card_countdown(c)
                                 is not None)
            elif _raw_type in ("amulet", "護符"):
                _is_countdown = (self._card_countdown(c)
                                 is not None)
            elif _raw_type in ("follower", "spell", "從者", "法術"):
                _is_countdown = False
            else:
                _is_countdown = (
                    self._normalized_card_type(c) == "amulet"
                    and self._card_countdown(c) is not None)
            # 線C33：16-23 通道一次 slice 賦值（原 8 次
            # numpy 純量賦值；計算順序不變）。
            hand_mat[i, 16:24] = (
                _min(1.0, _sky / 15.0),
                _min(1.0, int(_get("fused_count", 0) or 0) / 5.0),
                float(_has_fusion),
                float(_has_enhance),
                _min(1.0, _sb / 20.0),  # 線LJ255：/20 區分恩愛10/20門檻（原/10於10飽和）
                float(_has_act),
                float(_is_countdown),
                float(int(_get("class_id", -1) or -1) == 0),
            )

        def _fill_board(side, mat):
            row = 0
            for f in self.boards[side]:
                if row >= MAX_BOARD:
                    break
                f.write_feature_vector(mat[row]); row += 1
            _follower_rows = row
            for e in self.amulet_entities[side]:
                if row >= MAX_BOARD:
                    break
                card = e.get("card") or {}
                _acost = int(card.get("cost", 0) or 0)
                mat[row, 0] = (0 if _acost < 0
                               else 10 if _acost > 10
                               else _acost) / 10.0
                mat[row, 3] = 0.5
                cd = e.get("countdown")
                # 線C33：16-20 通道一次 slice 賦值。
                mat[row, 16:21] = (
                    1.0,
                    ((int(cd) + 1) / 11.0
                     if cd is not None else 0.0),
                    _min(1.0, int(e.get("evidence", 0) or 0) / 10.0),
                    _min(1.0, int(
                        e.get("earth_sigils", 0) or 0) / 15.0),
                    float(e.get("acted_this_turn", False)),
                )
                # 線KW255 護符身分編碼（不擴維度）：board 護符列
                # 21-23 原閒置（從者列為光紋/沉默/進場，手牌列
                # 為策動/倒數/中立，皆以列型態區分）。
                # 21 身分雜湊、22 謝幕預覽類別、23 策動可用度。
                mat[row, 21:24] = _amulet_identity_features(card)
                row += 1
            return _follower_rows

        my_b_mat = np.zeros((MAX_BOARD, ITEM_DIM), dtype=np.float32)
        _my_rows = _fill_board(p, my_b_mat)
        opp_b_mat = np.zeros((MAX_BOARD, ITEM_DIM), dtype=np.float32)
        _opp_rows = _fill_board(opp, opp_b_mat)

        # 線LE255 斬殺距離編碼（不擴契約）：board 從者列
        # 16-19 原閒置（護符列 16 為護符旗標、17 倒數，
        # 以 dim3 列型態 1/0.5 區分）。16=該方斬殺比
        # min(1, 本回合可打臉上限/敵血)，17=斬殺距離
        # clamp((上限-敵血)/20,-1,1)（>=0 即估計可斬）。
        # 我方以當下手牌/PP 估計；敵方以 assume_turn 場攻
        # 威脅估計（敵手牌未知不臆測）。空場無從者列可
        # 承載時特徵缺席（已知限制，推演搜尋仍把關）。
        # 舊 buffer 此二維為 0，模型可續訓漸進適應。
        if _my_rows or _opp_rows:
            try:
                from lethal import lethal_estimate
                if _my_rows:
                    _est = lethal_estimate(self, side=p,
                                           fast=True)
                    my_b_mat[:_my_rows, 16] = _est["ratio"]
                    my_b_mat[:_my_rows, 17] = max(
                        -1.0, min(1.0, -_est["gap"] / 20.0))
                if _opp_rows:
                    _est = lethal_estimate(
                        self, side=opp, fast=True,
                        assume_turn=True)
                    opp_b_mat[:_opp_rows, 16] = _est["ratio"]
                    opp_b_mat[:_opp_rows, 17] = max(
                        -1.0, min(1.0, -_est["gap"] / 20.0))
            except Exception:
                pass  # 編碼不因估計失敗崩潰（特徵留 0）

        # Step357 card_id ID19：hand9+my_board5+opp_board5
        # 平行整數張量（契約 246/47/24+ID19）。空格 pad=0、
        # 認不出/低信心 unknown=1；進化形態共用本體 ID
        # （card_vocab.card_index）。對手手牌不可見不進；
        # 搜尋決定化抽到的對手手牌同理不進（只公開區）。
        # encode 永遠寫真值，A 臂遮蔽在模型輸入做。
        card_ids = np.zeros(19, dtype=np.int16)
        for i, c in enumerate(self.hands[p][:MAX_HAND]):
            card_ids[i] = _card_vocab_index(c)
        def _board_ids(side, offset):
            row = 0
            for f in self.boards[side]:
                if row >= MAX_BOARD:
                    break
                card_ids[offset + row] = _card_vocab_index(
                    getattr(f, "card_data", None) or {})
                row += 1
            for e in self.amulet_entities[side]:
                if row >= MAX_BOARD:
                    break
                card_ids[offset + row] = _card_vocab_index(
                    e.get("card") or {})
                row += 1
        _board_ids(p, MAX_HAND)
        _board_ids(opp, MAX_HAND + MAX_BOARD)
        return g_vec, hand_mat, my_b_mat, opp_b_mat, card_ids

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

        if action >= FUSION_ACTION_BASE:
            rel = action - FUSION_ACTION_BASE
            i, j = rel // MAX_HAND, rel % MAX_HAND
            name = self.hands[p][i].get("name", "") \
                if i < len(self.hands[p]) else ""
            mat = self.hands[p][j].get("name", "") \
                if j < len(self.hands[p]) else ""
            return {"type": "fusion",
                    "label": f"融合：{name} ← {mat}",
                    "box": hand_boxes[i]
                    if i < len(hand_boxes)
                    else ROI_MAP["my_hand_slots"][min(i, 8)],
                    "target_box": hand_boxes[j]
                    if j < len(hand_boxes)
                    else ROI_MAP["my_hand_slots"][min(j, 8)],
                    "hand_index": i, "material_index": j,
                    "color": "#26a69a"}

        if ENGAGE_ACTION_BASE <= action < FUSION_ACTION_BASE:
            idx = action - ENGAGE_ACTION_BASE
            ents = self._board_entities(p)
            name = ""
            if idx < len(ents):
                kind, obj = ents[idx]
                card = obj.card_data if kind == "follower" \
                    else obj.get("card") or {}
                name = card.get("name", "")
            return {"type": "engage",
                    "label": f"策動：{name}" if name
                    else f"策動第 {idx+1} 格",
                    "box": self._board_box(
                        my_side, idx, dynamic_board_boxes),
                    "color": "#ab47bc"}

        if action == 157:
            return {"type": "extra_pp", "label": "啟動額外 PP (+1)", "box": ROI_MAP["extra_pp_btn"], "color": "#ff9100"}

        return {"type": "end_turn", "label": "結束回合", "box": ROI_MAP["end_turn_btn"], "color": "#38bdf8"}
