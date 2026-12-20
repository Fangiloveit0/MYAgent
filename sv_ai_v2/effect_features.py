"""效果類別語意特徵（Step331 候選，不動 246/32/24 契約）。

背景（2026-12-17 輸入別名量測）：hand 通道 9-15 的 legacy
摘要只計無條件入場曲與超進化打臉，474 張覆寫卡中 76%
有 branches 但摘要全零，增幅/融合 payoff 對模型不可見。

本模組由 effects_v2 branches 衍生：
1. 七個類別量級（對應 hand 通道 9-15）：跨分支取 max
   （分支是條件/模式的替代關係，sum 會把互斥模式疊加
   高估），分支內 sum。無條件入場曲的舊 legacy 量級
   是其子集，量級只增不減（通道 15 語意由 sevo_face
   改為召喚/鋪場量級，超進化打臉併入通道 10）。
2. 十四個語意位（EFFECT_BITS）：條件式效果、增幅、
   融合、爆能、謝幕、進化、交戰、回合觸發、召喚、
   紋章、費用變更、資源、手牌引擎、場上監視。
   hand 以每通道 2 位、步距 1/32 的偏移打包進通道
   9-15（偏移 < 各量級最小刻度，仍可解碼）；board
   從者列閒置通道 18/19 各放 7 位二進位小數。

純函式、零參數、權重形狀不變；輸入語意改變，啟用時
須隔離舊 buffer。未知/缺 branches 的卡回全零，不崩潰。
"""

EFFECT_BITS = (
    "conditional",      # 0 任一分支帶條件（門檻/爆能/增幅…）
    "spellboost",       # 1 增幅條件/手牌增幅觸發/增幅手牌
    "fusion",           # 2 融合素材/payoff/融合觸發
    "enhance",          # 3 爆能（condition 或 trigger）
    "last_words",       # 4 謝幕曲
    "evolve_effect",    # 5 進化/超進化時效果
    "strike",           # 6 攻擊/交戰觸發
    "turn_trigger",     # 7 回合開始/結束觸發
    "summon",           # 8 召喚/復活/複製/變身
    "emblem",           # 9 紋章獲得/移除/本體
    "cost_change",      # 10 費用增減/設定
    "resource",         # 11 PP/EP/SEP/土印/證據/信仰/連擊
    "hand_engine",      # 12 棄牌/洗回/消失手牌/手牌觸發
    "watch",            # 13 監視型觸發（進場/破壞/出牌…）
)

_FUSION_TRIGGERS = frozenset({
    "fusion", "hand_fusion", "amulet_fusion",
    "fusion_performed", "hand_fused_as_material"})
_TURN_TRIGGERS = frozenset({
    "end_of_turn", "start_of_turn", "opp_end_of_turn",
    "hand_end_of_turn", "deck_end_of_turn"})
_WATCH_TRIGGERS = frozenset({
    "ally_follower_entered", "opp_follower_entered",
    "ally_follower_destroyed", "opp_follower_destroyed",
    "ally_amulet_destroyed", "ally_card_vanished",
    "opp_card_vanished", "ally_evolved", "ally_super_evolved",
    "spell_played", "card_played", "leader_healed",
    "self_entered", "self_buffed", "banished"})
_HAND_TRIGGERS = frozenset({
    "hand_ally_entered", "hand_ally_super_evolved",
    "hand_ally_evolved", "hand_earth_rite", "hand_drawn",
    "hand_card_played", "hand_amulet_act", "discarded",
    "card_drawn"})
_SUMMON_ACTIONS = frozenset({
    "summon_follower", "summon_from_deck", "summon_from_destroyed",
    "summon_self_from_deck", "summon_last_vanished", "reanimate",
    "copy_follower", "copy_from_destroyed", "transform_follower",
    "draw_then_summon_drawn"})
_RESOURCE_ACTIONS = frozenset({
    "ramp", "restore_pp", "gain_ep", "gain_sep", "add_earth_sigil",
    "gain_evidence", "gain_faith", "gain_combo", "gain_graveyard"})
_COST_ACTIONS = frozenset({
    "cost_reduce_self", "cost_reduce_hand", "set_cost_self",
    "cost_increase_hand", "transform_self_in_hand",
    "transform_hand_card"})
_HAND_ENGINE_ACTIONS = frozenset({
    "discard_hand", "shuffle_hand_to_deck", "banish_hand",
    "banish_deck_cards"})


def _num(v, cap=99.0):
    try:
        x = float(v or 0)
    except (TypeError, ValueError):
        return 0.0
    if x != x:  # NaN
        return 0.0
    return max(-cap, min(cap, x))


# 速度批次（base 22ccc00 本地候選）：encode 手牌指紋
# hash(repr(branches)) 每卡每決策重算（真實 branches repr
# 中位 362 字元、9 張手牌約 63us，2026-12-19 本地量測），
# 是 encode 熱路徑可觀佔比。branches 在 sim 期視為靜態
# 定義（clone 共享、整表替換產生新 list；既有
# _SPELLBOOST/_COST_STATIC/_ENHANCE_TIERS 快取同此不變量），
# 故以 id(branches) 快取並保存參照防 id 重用、驗長度
# 擋 append/extend/pop。回傳值與 hash(repr(branches))
# 逐值相同（同程序內），訓練語意零變更；branch dict
# 原地改值不在既有不變量內（同上述既有快取）。
_BRANCHES_FP_CACHE: dict = {}


def branches_fingerprint(branches):
    """hash(repr(branches)) 的快取版（見上方不變量說明）。"""
    if type(branches) is not list:
        return hash(repr(branches))
    key = id(branches)
    hit = _BRANCHES_FP_CACHE.get(key)
    if hit is not None and hit[0] is branches \
            and hit[1] == len(branches):
        return hit[2]
    fp = hash(repr(branches))
    if len(_BRANCHES_FP_CACHE) >= 8192:
        _BRANCHES_FP_CACHE.clear()
    _BRANCHES_FP_CACHE[key] = (branches, len(branches), fp)
    return fp


def _branches(card):
    if not isinstance(card, dict):
        return []
    v2 = card.get("effects_v2") or {}
    if not isinstance(v2, dict):
        return []
    return [b for b in (v2.get("branches") or [])
            if isinstance(b, dict)]


def effect_category(card):
    """回 (bits:int, mags:tuple7)。

    mags 對應 hand 通道 9-15 的量級（未含位偏移）：
    9 牌差（抽/加手/檢索）、10 打臉傷害、11 解場
    （從者傷害+破壞/消失等價）、12 回復、13 資源旗標
    （0/1，通道公式由呼叫端組）、14 增益、15 召喚量級。
    """
    branches = _branches(card)
    v2 = (card.get("effects_v2") or {}) if isinstance(card, dict) else {}
    bits = 0
    # 通道量級跨分支取 max
    best = [0.0] * 7
    if isinstance(v2, dict) and (v2.get("is_emblem")
                                  or v2.get("fusion_target")):
        if v2.get("is_emblem"):
            bits |= 1 << 9
        if v2.get("fusion_target"):
            bits |= 1 << 2
    for br in branches:
        trig = br.get("trigger")
        cond = br.get("condition_type")
        if cond not in (None, "none"):
            bits |= 1 << 0
        if cond == "spellboost" or trig == "hand_spellboost":
            bits |= 1 << 1
        if trig in _FUSION_TRIGGERS:
            bits |= 1 << 2
        if cond in ("enhance", "enhance_below") or trig == "enhance":
            bits |= 1 << 3
        if trig == "last_words":
            bits |= 1 << 4
        if trig in ("evolve", "super_evolve"):
            bits |= 1 << 5
        if trig in ("strike", "clash"):
            bits |= 1 << 6
        if trig in _TURN_TRIGGERS:
            bits |= 1 << 7
        if trig in _WATCH_TRIGGERS:
            bits |= 1 << 13
        if trig in _HAND_TRIGGERS or trig == "hand_evidence_act":
            bits |= 1 << 12
        mag = [0.0] * 7
        for act in br.get("actions") or []:
            if not isinstance(act, dict):
                continue
            at = act.get("action_type")
            val = _num(act.get("value"))
            target = act.get("target")
            if at == "draw":
                if target not in ("both_players", "opp_leader"):
                    mag[0] += min(val, 5.0)
            elif at in ("add_to_hand", "tutor", "copy_to_hand",
                        "copy_opp_hand_to_hand",
                        "copy_opp_deck_to_hand", "add_to_deck"):
                mag[0] += min(max(val, 1.0), 3.0)
            elif at == "dmg_face":
                if target not in ("my_leader", "both_leaders"):
                    mag[1] += val
            elif at == "halve_opp_max_hp":
                mag[1] += 10.0
            elif at in ("dmg_follower", "dmg_all_opp",
                        "distribute_damage"):
                mag[2] += val
            elif at in ("destroy_follower", "destroy_opp_follower",
                        "banish_follower", "destroy_amulet",
                        "banish_amulet"):
                mag[2] += 4.0 * max(1.0, min(val, 3.0)) \
                    if val > 0 else 4.0
            elif at == "silence":
                mag[2] += 2.0
            elif at == "heal":
                if target not in ("opp_leader",):
                    mag[3] += val
            elif at in _RESOURCE_ACTIONS:
                bits |= 1 << 11
                mag[4] = 1.0
            elif at in ("buff_ally", "buff_self", "buff_all_ally",
                        "buff_hand_follower",
                        "buff_hand_follower_single"):
                mag[5] += val + _num(act.get("secondary_value"))
            elif at == "gain_keyword" or at == "gain_random_keywords":
                mag[5] += 2.0
            elif at == "evolve_follower":
                mag[5] += 2.0
            elif at == "super_evolve_follower":
                mag[5] += 3.0
            elif at in _SUMMON_ACTIONS:
                bits |= 1 << 8
                # value 多為召喚體攻擊力；量級=隻數基底+身材
                mag[6] += 1.0 + min(max(val, 0.0), 8.0) / 4.0
            elif at in ("gain_emblem", "remove_emblems"):
                bits |= 1 << 9
            elif at in _COST_ACTIONS:
                bits |= 1 << 10
            elif at in _HAND_ENGINE_ACTIONS:
                bits |= 1 << 12
            elif at in ("spellboost_hand", "spellboost_hand_single"):
                bits |= 1 << 1
            elif at == "set_leader_max_hp":
                bits |= 1 << 11
                mag[3] += 4.0
            elif at == "grant_last_words":
                bits |= 1 << 4
            elif at == "trigger_fanfare":
                bits |= 1 << 13
        for i in range(7):
            if mag[i] > best[i]:
                best[i] = mag[i]
    return bits, tuple(best)


def hand_category_channels(card, legacy, ambush, intimidate,
                           flag_code):
    """組 hand 通道 9-15（量級+每通道 2 位偏移）。

    legacy 為舊 effects 摘要 dict；無 branches 的卡
    （種子/合成卡）量級退回 legacy，行為與舊版一致
    （通道 15 除外：無 branches 時保留 sevo_face/5）。
    """
    bits, mag = effect_category(card)
    if not _branches(card):
        vals = [
            (legacy.get("draw", 0) or 0) / 3.0,
            (legacy.get("dmg_face", 0) or 0) / 8.0,
            (legacy.get("dmg_follower", 0) or 0) / 8.0,
            (legacy.get("heal", 0) or 0) / 8.0,
            (4 * bool(legacy.get("ramp", 0))
             + 2 * bool(ambush) + bool(intimidate)) / 7.0,
            ((legacy.get("buff_atk", 0) or 0)
             + (legacy.get("buff_hp", 0) or 0)) / 8.0
            + flag_code / 128.0,
            (legacy.get("sevo_face", 0) or 0) / 5.0,
        ]
        return vals
    vals = [
        min(mag[0], 6.0) / 3.0,
        min(mag[1], 16.0) / 8.0,
        min(mag[2], 16.0) / 8.0,
        min(mag[3], 16.0) / 8.0,
        (4 * bool(mag[4]) + 2 * bool(ambush)
         + bool(intimidate)) / 7.0,
        min(mag[5], 16.0) / 8.0 + flag_code / 128.0,
        min(mag[6], 10.0) / 5.0,
    ]
    for i in range(7):
        vals[i] += ((bits >> (2 * i)) & 3) / 32.0
    return vals


def board_category_channels(card):
    """board 從者列通道 18/19：14 位各半二進位小數。"""
    bits, _ = effect_category(card)
    lo = sum(((bits >> i) & 1) / (2 ** (i + 1)) for i in range(7))
    hi = sum(((bits >> (7 + i)) & 1) / (2 ** (i + 1))
             for i in range(7))
    return lo, hi


def has_enhance(card):
    """爆能判定：compile 產 condition_type=enhance，
    trigger=enhance 在覆寫集為 0 張（舊旗標恆零）。"""
    for br in _branches(card):
        if br.get("condition_type") in ("enhance", "enhance_below") \
                or br.get("trigger") == "enhance":
            return True
    return False


def has_fusion(card):
    v2 = (card.get("effects_v2") or {}) if isinstance(card, dict) else {}
    if isinstance(v2, dict) and v2.get("fusion_target"):
        return True
    return any(br.get("trigger") in _FUSION_TRIGGERS
               for br in _branches(card))
