# -*- coding: utf-8 -*-
"""線LF255：長線規劃／對手建模獎勵（Nai 2026-12-16 明示）。

根據所有「公開」資訊防範對手牌、預測並做讓對手不舒服的
動作：以對手牌型先驗（整副構築組成）推估關鍵卡（清場/
解牌/回復/直傷斬殺）在手且下回合付得起的機率，評估目前
局面對 player 的戰略勢能 Φ∈[-1,1]；訓練樣本獎勵取動作前
後 Φ 差分（potential-based shaping，同回合逐動作望遠鏡
相加），夾 ±OPP_MODEL_BONUS_CAP，不壓過勝負 ±1（勝局最差
1-0.25shaping-0.08本獎勵-0.10效率=0.57 > 敗局最好 -0.57）。

資訊邊界（防作弊，明示）：
- 只用公開資訊：雙方場面/血量/PP/EP/SEP、手牌「張數」、
  牌庫「張數」、墓地身分、已進場卡名計數、自己手牌內容。
- 對手手牌/牌庫的身分永不讀取（只取 len）；關鍵卡機率由
  牌型先驗張數扣已公開見過張數，以超幾何分布推估在手
  機率。先驗未知（None/空）時機率項歸零，只剩場面項，
  不捏造威脅。
- 沙盒全知僅供評估標籤（threat_assessment 回傳分解供
  log/測試判讀），不進獎勵計算路徑以外的決策。

Φ 分量（正=對 player 有利）：
- 清場風險：對手下回合可負擔清場機率 × 我方場面將被清
  比例（分散站場/大屁股/留後手降低此項）。
- 解牌風險與逼解：我方最大威脅被單解機率扣分；但場面
  壓血逼對手必須交解牌/進化點、且對手費用曲線付不起
  答案時加分（讓對手不舒服）。
- 斬殺窗口：對手下回合預估打臉（場攻+疾馳/直傷機率期望
  +進化增傷）逼近我方血量時扣分，我方守護/手牌回復
  緩解（預留守護/回復防斬）。
- 保留解牌：對手場面威脅或先驗大威脅將至（費用曲線
  到點）時，手牌留有解牌/清場加分、無答案扣分。
- 回復防範：我方壓血時對手回復機率期望折損壓制價值。
"""
import math
from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=8192)
def _comb(n, k):
    """math.comb 快取（線MA255）：超幾何枚舉/DP 反覆算
    同一 (pool,hand) 組合，整數結果逐值相同。"""
    return math.comb(n, k)
from numbers import Integral, Real

OPP_MODEL_BONUS_CAP = 0.08

# Φ 分量權重（合計夾 [-1, 1]）
_W_AOE_RISK = 0.30
_W_REMOVAL_RISK = 0.15
_W_PRESSURE = 0.25
_W_LETHAL_RISK = 0.45
_W_ANSWER = 0.20
_W_HEAL_DISCOUNT = 0.10


def _is_second(env, p) -> bool:
    """後攻判定依 first_player，不寫死座位 1（訓練
    first_player=0 時等同 p==1；live 我方後攻座位 0、
    first_player=1，寫死會把對手 +PP/進化時機判反）。"""
    return p != (getattr(env, "first_player", 0) or 0)


def _num(value, default=0.0):
    if isinstance(value, bool) or not isinstance(value, Real):
        return default
    try:
        v = float(value)
    except (OverflowError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, _num(v)))


def _valid_side(v):
    return isinstance(v, Integral) and not isinstance(v, bool) \
        and v in (0, 1)


def _seq(container, side):
    try:
        entries = container[side]
    except Exception:
        return []
    if not isinstance(entries, (list, tuple)):
        return []
    try:
        return list(entries)
    except Exception:
        return []


def _count(container, side):
    """公開張數：只取 len，永不讀身分（對手手牌/牌庫用）。"""
    try:
        entries = container[side]
    except Exception:
        return 0
    if not isinstance(entries, (list, tuple)):
        return 0
    try:
        return len(entries)
    except Exception:
        return 0


def _scalar(container, side, default=0.0):
    try:
        return _num(container[side], default)
    except Exception:
        return default


def _card_actions(card):
    """卡 dict 的全部效果動作（effects_v2 branches 遞迴攤平）。"""
    if not isinstance(card, dict):
        return []
    out = []

    def walk(obj, depth=0):
        if depth > 6:
            return
        if isinstance(obj, dict):
            if "action_type" in obj:
                out.append(obj)
            for v in obj.values():
                walk(v, depth + 1)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, depth + 1)

    walk(card.get("effects_v2") or {})
    return out


def _card_keywords(card):
    kw = set()
    if isinstance(card, dict):
        for src in (card.get("keywords"),
                    (card.get("effects_v2") or {}).get("keywords")
                    if isinstance(card.get("effects_v2"), dict)
                    else None):
            if isinstance(src, (list, tuple)):
                kw.update(str(k) for k in src)
    return kw


# 線MA255：classify_card 快取。_hand_answers 每 threat
# 對自己手牌逐張分類（同卡跨決策重複），_card_actions
# 遞迴攤平 effects 每呼叫重跑。鍵含 atk/keywords 內容
# 與 effects 物件 id（增益/授予關鍵字/換效果即 miss），
# 值存卡參照防 id 重用，容量封頂；回傳 copy 防呼叫端
# 改寫污染快取。
_CLASSIFY_CACHE = {}


def classify_card(card) -> dict:
    if isinstance(card, dict):
        _v2 = card.get("effects_v2")
        _key = (id(card), _num(card.get("atk")),
                tuple(card.get("keywords") or ()),
                tuple((_v2 or {}).get("keywords") or ())
                if isinstance(_v2, dict) else (),
                id(_v2))
        _hit = _CLASSIFY_CACHE.get(_key)
        if _hit is not None and _hit[0] is card:
            return dict(_hit[1])
        result = _classify_card_uncached(card)
        if len(_CLASSIFY_CACHE) >= 4096:
            _CLASSIFY_CACHE.clear()
        _CLASSIFY_CACHE[_key] = (card, result)
        return dict(result)
    return _classify_card_uncached(card)


def _classify_card_uncached(card) -> dict:
    """單卡威脅/答案分類（純函式）：aoe 傷害、單解、回復、
    直傷、疾馳打臉、守護。value 為量級（傷害/回復點數）。"""
    result = {"aoe": 0.0, "removal": 0.0, "heal": 0.0,
              "face": 0.0, "ward": 0.0}
    if not isinstance(card, dict):
        return result
    kw = _card_keywords(card)
    if "ward" in kw:
        result["ward"] = 1.0
    if "storm" in kw:
        result["face"] = max(result["face"],
                             _num(card.get("atk")))
    for act in _card_actions(card):
        atype = str(act.get("action_type") or "")
        target = str(act.get("target") or "")
        value = abs(_num(act.get("value")))
        if atype == "dmg_all_opp" or (
                atype in ("dmg_follower", "destroy_follower",
                          "banish_follower")
                and target in ("all_opp_followers",
                               "all_followers",
                               "all_opp_followers_and_leader")):
            # 全場破壞以 99 計（清場不看血量）
            result["aoe"] = max(result["aoe"],
                                value if atype.startswith("dmg")
                                else 99.0)
        elif atype in ("destroy_follower", "banish_follower",
                       "transform_follower", "destroy_opp_follower"):
            result["removal"] = max(result["removal"], 99.0)
        elif atype == "dmg_follower" and "opp_follower" in target:
            result["removal"] = max(result["removal"], value)
        elif atype == "distribute_damage":
            result["aoe"] = max(result["aoe"], value / 2.0)
            result["removal"] = max(result["removal"], value)
        elif atype == "heal" and target in ("my_leader", "self", ""):
            result["heal"] = max(result["heal"], value)
        elif atype == "dmg_face" or (
                atype == "dmg_follower"
                and target in ("opp_leader",)):
            result["face"] = max(result["face"], value)
    return result


def threat_profile(deck_cards) -> dict:
    """牌型先驗：整副構築 -> 各威脅類別 [(費用, 量級, 張數)]。

    同名同費用合併張數；壞條目跳過。先驗只含組成，不含
    順序/手牌資訊。
    """
    profile = {k: [] for k in ("aoe", "removal", "heal", "face")}
    if not isinstance(deck_cards, (list, tuple)):
        return profile
    # 先驗分類快取：Φ 每決策算兩次，整副分類不可重跑
    # （沙盒每秒上千決策）。鍵為組成簽名（名/費/id），
    # 同組成同分類；上限 64 副防無界成長。
    # 線MA255：快取鍵改卡物件 id 序列（先驗構築靜態、
    # 同物件同分類；原 name/cost/id 字串簽名每呼叫建40元
    # tuple，threat 每決策多次重建）。卡內容原地改寫效果
    # 時舊簽名同樣漏檢（name/cost/id 不變），不劣化。
    try:
        _sig = tuple(id(c) for c in deck_cards)
    except Exception:
        _sig = None
    if _sig is not None and _sig in _PROFILE_CACHE:
        return _PROFILE_CACHE[_sig]
    grouped = {}
    for card in deck_cards:
        if not isinstance(card, dict):
            continue
        name = str(card.get("name") or card.get("id") or "?")
        cost = max(0.0, _num(card.get("cost")))
        cls = classify_card(card)
        entry = grouped.setdefault(
            (name, cost), {"copies": 0, **{k: 0.0 for k in profile}})
        entry["copies"] += 1
        for k in profile:
            entry[k] = max(entry[k], cls[k])
    for (name, cost), entry in grouped.items():
        for k in profile:
            # 線LF255：單解量級<3（小ping）不計入先驗，
            # 否則各套 removal 機率恆近 1 無鑑別力
            if entry[k] > 0 and not (k == "removal"
                                     and entry[k] < 3):
                profile[k].append({
                    "name": name, "cost": cost,
                    "value": entry[k], "copies": entry["copies"]})
    if _sig is not None:
        if len(_PROFILE_CACHE) >= 64:
            _PROFILE_CACHE.clear()
        _PROFILE_CACHE[_sig] = profile
    return profile


_PROFILE_CACHE = {}


def _seen_counts(env, side) -> Counter:
    """公開見過張數：已進場卡名計數與墓地身分取大者
    （避免同一張進場後入墓重複扣）。"""
    seen = Counter()
    try:
        entered = env.entered_name_counts[side]
    except Exception:
        entered = None
    if isinstance(entered, dict):
        for name, cnt in entered.items():
            seen[str(name)] = max(seen[str(name)],
                                  int(_num(cnt)))
    gy = Counter()
    for entry in _seq(getattr(env, "graveyard_cards", None), side):
        if isinstance(entry, dict) and entry.get("name"):
            gy[str(entry["name"])] += 1
    for name, cnt in gy.items():
        seen[name] = max(seen[name], cnt)
    # 場上/護符身分亦為公開已見
    for f in _seq(getattr(env, "boards", None), side):
        name = getattr(f, "name", None)
        if name:
            seen[str(name)] = max(seen[str(name)], 1)
    return seen


def _prob_in_hand(copies_left, unseen, hand_size) -> float:
    """超幾何：未見池 unseen 張含 copies_left 張目標，
    手牌 hand_size 張至少一張的機率。"""
    k = int(max(0, copies_left))
    n = int(max(0, unseen))
    h = int(max(0, hand_size))
    if k <= 0 or n <= 0 or h <= 0:
        return 0.0
    if h >= n:
        return 1.0
    k = min(k, n)
    # 1 - C(n-k, h)/C(n, h)，連乘避免大數
    miss = 1.0
    for i in range(h):
        miss *= (n - k - i) / (n - i)
        if miss <= 0:
            return 1.0
    return _clamp(1.0 - miss, 0.0, 1.0)


def _category_threat(entries, seen, unseen, hand_size, pp_cap):
    """某威脅類別：下回合付得起的機率與期望量級。

    回傳 (prob_any_affordable, expected_value, best_value)；
    expected 以各卡在手機率加權量級（近似獨立，上限取最大
    量級），best 為付得起的最大量級（清場判定用：有卡時
    傷害是全額而非期望值）。
    """
    prob_miss = 1.0
    expected = 0.0
    best = 0.0
    for e in entries or []:
        if e["cost"] > pp_cap:
            continue
        left = e["copies"] - seen.get(e["name"], 0)
        p = _prob_in_hand(left, unseen, hand_size)
        if p <= 0:
            continue
        prob_miss *= (1.0 - p)
        expected += p * e["value"]
        best = max(best, e["value"])
    return (_clamp(1.0 - prob_miss, 0.0, 1.0),
            min(expected, best), best)


def _board_stats(env, side):
    atk = hp_sum = value = biggest = 0.0
    count = 0
    wards = 0
    for f in _seq(getattr(env, "boards", None), side):
        f_hp = _num(getattr(f, "hp", 0))
        if f_hp <= 0:
            continue
        f_atk = max(0.0, _num(getattr(f, "atk", 0)))
        atk += f_atk
        hp_sum += f_hp
        value += f_atk + f_hp
        biggest = max(biggest, f_atk + f_hp)
        count += 1
        if getattr(f, "ward", False):
            wards += 1
    return {"atk": atk, "hp": hp_sum, "value": value,
            "biggest": biggest, "count": count, "wards": wards,
            "followers": [(max(0.0, _num(getattr(f, "atk", 0))),
                           _num(getattr(f, "hp", 0)))
                          for f in _seq(getattr(env, "boards", None),
                                        side)
                          if _num(getattr(f, "hp", 0)) > 0]}


def _hand_answers(env, player):
    """自己手牌答案（自己手牌內容合法已知）：解牌/清場/
    回復/守護張數與最大量級。"""
    ans = {"removal": 0.0, "aoe": 0.0, "heal": 0.0, "ward": 0.0,
           "count": 0}
    for card in _seq(getattr(env, "hands", None), player):
        cls = classify_card(card)
        hit = False
        for k in ("removal", "aoe", "heal", "ward"):
            if cls[k] > 0:
                ans[k] = max(ans[k], cls[k])
                hit = True
        ans["count"] += 1 if hit else 0
    return ans



# --- 線LM255：被斬殺機率（Nai 2026-12-16 明示） ---
# 對手下回合（或已輪到對手時本回合）斬殺我方的機率：
# 公開場攻/策動/進化點為確定傷害；手牌直傷/疾馳/突進
# 解守護/入場曲/進化分支以牌型先驗扣已公開見過張數，
# 對未見池（手牌張數+牌庫張數，僅張數）做多元超幾何
# 分布，逐手牌組成在 PP/場上格數/守護約束下求最大
# 打臉傷害。永不讀對手手牌/牌庫身分。手牌回復未打出
# 前不算防禦（對手先攻，回復來不及），守護以場上實體
# 吸收計；打出回復/守護後血量/場面改變，機率自然下降。

def _branches(card):
    if not isinstance(card, dict):
        return []
    v2 = card.get("effects_v2")
    if not isinstance(v2, dict):
        return []
    return [b for b in (v2.get("branches") or [])
            if isinstance(b, dict)]


# 線MA255：_branch_direct_buff 快取。_public_lethal_state
# 逐 horizon 對同一場上/紋章/護符卡重掃 branches，
# threat 每決策至6 horizon 重複；結果只依卡 effects
# 與 triggers/enhance，鍵含 effects_v2 物件 id（換效果
# 即 miss），值存卡參照防 id 重用誤命中，容量封頂。
_BRANCH_BUFF_CACHE = {}


def _branch_direct_buff(card, triggers, enhance=False):
    if isinstance(card, dict):
        _key = (id(card), id(card.get("effects_v2")),
                triggers, bool(enhance))
        _hit = _BRANCH_BUFF_CACHE.get(_key)
        if _hit is not None and _hit[0] is card:
            return _hit[1]
        result = _branch_direct_buff_uncached(
            card, triggers, enhance=enhance)
        if len(_BRANCH_BUFF_CACHE) >= 4096:
            _BRANCH_BUFF_CACHE.clear()
        _BRANCH_BUFF_CACHE[_key] = (card, result)
        return result
    return _branch_direct_buff_uncached(
        card, triggers, enhance=enhance)


def _branch_direct_buff_uncached(card, triggers, enhance=False):
    """分支直傷/增益合計；choose 群組取最大，條件分支
    （非 none/enhance）不臆測成立，動態 value 不計。"""
    direct_groups, buff_groups = {}, {}
    direct = buff = 0
    for br in _branches(card):
        if br.get("trigger") not in triggers:
            continue
        cond = str(br.get("condition_type") or "none")
        if cond == "enhance":
            if not enhance:
                continue
        elif cond != "none":
            continue
        d = b = 0
        for a in br.get("actions") or []:
            if not isinstance(a, dict) or a.get("value_source"):
                continue
            atype = str(a.get("action_type") or "")
            tgt = str(a.get("target") or "")
            value = max(0, int(_num(a.get("value"))))
            if atype == "dmg_face" and tgt in (
                    "opp_leader", "both_leaders",
                    "lowest_hp_leaders", "enemy_leader", ""):
                d += value
            elif atype in ("buff_ally", "buff_all_ally",
                           "buff_self", "buff"):
                b += value
        g = int(_num(br.get("choose_group")))
        if g > 0:
            direct_groups[g] = max(direct_groups.get(g, 0), d)
            buff_groups[g] = max(buff_groups.get(g, 0), b)
        else:
            direct += d
            buff += b
    return (direct + sum(direct_groups.values()),
            buff + sum(buff_groups.values()))


def _card_damage_options(card):
    """單卡下回合打臉選項（爆能變體/策動合併/進化分支）。"""
    if not isinstance(card, dict) or card.get("unusable"):
        return []
    kw = _card_keywords(card)
    ctype = str(card.get("type", ""))
    is_follower = ctype in ("1", "follower", "從者")
    is_amulet = ctype in ("2", "3", "amulet", "護符")
    base_cost = max(0, int(_num(card.get("cost")))
                    - int(_num(card.get("cost_reduction"))))
    tiers = [base_cost]
    for br in _branches(card):
        if br.get("trigger") == "fanfare" and \
                str(br.get("condition_type") or "") == "enhance":
            tier = int(_num(br.get("condition_threshold")))
            if tier > base_cost and tier not in tiers:
                tiers.append(tier)
    evo_d, evo_b = _branch_direct_buff(card, ("evolve",))
    sevo_d, sevo_b = _branch_direct_buff(
        card, ("super_evolve",))
    # 超進化同時觸發進化分支（Step75 官方規則）
    sevo_d += evo_d
    sevo_b += evo_b
    act_d, act_b = _branch_direct_buff(card, ("act",))
    # 線LO255 牌型節奏：增幅減費/門檻、融合門檻與融合
    # 召喚、護符倒數謝幕——多回合曲線依到點回合計入，
    # 不再只看下回合付不付得起。
    sb_reduction = 0
    sb_thresholds, fusion_thresholds = [], []
    fusion_summon_atk = fusion_pay = 0
    for br in _branches(card):
        trig = str(br.get("trigger") or "")
        cond = str(br.get("condition_type") or "none")
        if trig == "hand_spellboost":
            for a in br.get("actions") or []:
                if isinstance(a, dict) and a.get(
                        "action_type") == "cost_reduce_self":
                    sb_reduction += max(
                        0, int(_num(a.get("value"))))
        if trig == "fanfare" and cond in (
                "spellboost", "fusion", "fused_count"):
            d = b = 0
            for a in br.get("actions") or []:
                if not isinstance(a, dict) or a.get("value_source"):
                    continue
                if a.get("action_type") == "dmg_face":
                    d += max(0, int(_num(a.get("value"))))
                elif str(a.get("action_type") or "").startswith(
                        "buff"):
                    b += max(0, int(_num(a.get("value"))))
            if d or b:
                entry = (int(_num(br.get(
                    "condition_threshold"))), d, b)
                (sb_thresholds if cond == "spellboost"
                 else fusion_thresholds).append(entry)
        if trig == "hand_fusion":
            for a in br.get("actions") or []:
                if not isinstance(a, dict):
                    continue
                if a.get("action_type") == "summon_follower":
                    fusion_summon_atk = max(
                        fusion_summon_atk,
                        int(_num(a.get("value"))))
                elif a.get("action_type") == "restore_pp":
                    fusion_pay = max(
                        fusion_pay, -int(_num(a.get("value"))))
    countdown = card.get("countdown")
    if countdown is None and isinstance(
            card.get("effects_v2"), dict):
        countdown = card["effects_v2"].get("countdown")
    countdown = int(_num(countdown, -1))
    lw_direct, _lw_b = _branch_direct_buff(
        card, ("last_words",)) if is_amulet else (0, 0)
    act_cost = 0
    if act_d or act_b:
        act_cost = max(
            [int(_num(br.get("act_cost")))
             for br in _branches(card)
             if br.get("trigger") == "act"] or [0])
    options = []
    for cost in tiers:
        enhance = cost > base_cost
        direct, buff = _branch_direct_buff(
            card, ("fanfare",), enhance=enhance)
        if not _branches(card):
            eff = card.get("effects") or {}
            direct += max(0, int(_num(eff.get("dmg_face"))))
            buff += max(0, int(_num(eff.get("buff_atk"))))
        attack = None
        if is_follower and ("storm" in kw or "rush" in kw):
            attack = (max(0, int(_num(card.get("atk")))),
                      "ignore_ward" in kw, "storm" in kw,
                      "bane" in kw)
        variants = [(cost, direct, buff)]
        if (act_d or act_b) and (is_follower or is_amulet):
            variants.append((cost + act_cost,
                             direct + act_d, buff + act_b))
        for vcost, vdirect, vbuff in variants:
            if not (vdirect or vbuff or attack or evo_d
                    or sevo_d or fusion_summon_atk
                    or sb_thresholds or fusion_thresholds
                    or (is_amulet and lw_direct)
                    or (is_follower
                                  and _num(card.get("atk")) > 0)):
                continue
            options.append({
                "cost": vcost, "direct": vdirect,
                "buff": vbuff, "attack": attack,
                "space": 1 if (is_follower or is_amulet) else 0,
                "evo_direct": evo_d, "evo_buff": evo_b,
                "sevo_direct": sevo_d, "sevo_buff": sevo_b,
                "sevo_face": max(0, int(_num(
                    (card.get("effects") or {}).get(
                        "sevo_face")))),
                "setup_atk": max(
                    max(0, int(_num(card.get("atk"))))
                    if is_follower else 0, fusion_summon_atk),
                "sb_reduction": sb_reduction,
                "sb_thresholds": tuple(sb_thresholds),
                "fusion_thresholds": tuple(fusion_thresholds),
                "fusion_pay": fusion_pay,
                "countdown": countdown if countdown >= 0 else None,
                "countdown_direct": lw_direct,
                "ignore_ward": "ignore_ward" in kw,
                "bane": "bane" in kw,
                "name": str(card.get("name") or "?")})
    # 去重（同費用同效果變體）
    seen, out = set(), []
    for o in options:
        sig = (o["cost"], o["direct"], o["buff"], o["attack"],
               o["space"], o["evo_direct"], o["sevo_direct"])
        if sig not in seen:
            seen.add(sig)
            out.append(o)
    return out


_DAMAGE_PROFILE_CACHE = {}


def _damage_profile(deck_cards):
    """先驗 -> [(name, copies, options)]，只留有打臉選項者。"""
    if not isinstance(deck_cards, (list, tuple)):
        return []
    try:
        sig = tuple(id(c) for c in deck_cards)
    except Exception:
        sig = None
    if sig is not None and sig in _DAMAGE_PROFILE_CACHE:
        return _DAMAGE_PROFILE_CACHE[sig]
    grouped = {}
    for card in deck_cards:
        if not isinstance(card, dict):
            continue
        name = str(card.get("name") or card.get("id") or "?")
        entry = grouped.setdefault(
            name, {"copies": 0, "options": None, "card": card})
        entry["copies"] += 1
    profile = []
    for name, entry in grouped.items():
        options = _card_damage_options(entry["card"])
        if options:
            profile.append({"name": name,
                            "copies": entry["copies"],
                            "options": options})
    if sig is not None:
        if len(_DAMAGE_PROFILE_CACHE) >= 64:
            _DAMAGE_PROFILE_CACHE.clear()
        _DAMAGE_PROFILE_CACHE[sig] = profile
    return profile


def _normalize_prior_mixture(opp_prior_cards):
    """先驗正規化：單副 list[dict] 或 [(list[dict], 權重)]。"""
    if not opp_prior_cards:
        return []
    if isinstance(opp_prior_cards, (list, tuple)) and \
            opp_prior_cards and isinstance(
                opp_prior_cards[0], (list, tuple)) and \
            len(opp_prior_cards[0]) == 2 and isinstance(
                opp_prior_cards[0][0], (list, tuple)):
        out = []
        for cards, weight in opp_prior_cards:
            w = _num(weight)
            if cards and w > 0:
                # 線MA255：不複製先驗 list（呼叫端唯讀），
                # 保 id 穩定供 context/profile 快取共用
                out.append((cards, w))
        total = sum(w for _c, w in out)
        if total > 0:
            return [(c, w / total) for c, w in out]
        return []
    if isinstance(opp_prior_cards, (list, tuple)):
        return [(opp_prior_cards, 1.0)]
    return []


def _ward_hp_list(env, player):
    out = []
    for f in _seq(getattr(env, "boards", None), player)[:5]:
        if getattr(f, "ward", False) \
                and _num(getattr(f, "hp", 0)) > 0 and not (
                    getattr(f, "cannot_be_attacked", False)
                    or getattr(f, "intimidate", False)
                    or getattr(f, "ambush", False)):
            out.append(max(1, int(_num(getattr(f, "hp"), 1))))
    return out


# 線LS255：_face_after_wards 跨呼叫快取。同一 threat 評估
# 內子集/進化指派大量重複同一 (attacks,direct,wards)；
# 結果為純函式，鍵正規化排序後逐值相同。容量封頂防長跑
# 無限成長（滿則清空，同 _DAMAGE_PROFILE_CACHE 慣例）。
_FACE_AFTER_WARDS_CACHE = {}


def _face_after_wards(attacks, direct, wards):
    """attacks=[(atk,ignore,can_face,bane)]；守護全解才計
    非無視打臉，直傷可分配解守護。DP 精確（規模小）。"""
    direct = int(direct)
    # 線MA255：鍵不排序（呼叫端順序確定，排序每呼叫
    # 兩次 sorted 佔熱路徑；同序重複仍命中、異序只 miss
    # 不誤命中，結果逐值相同）
    _key = (tuple(attacks), direct, tuple(wards))
    hit = _FACE_AFTER_WARDS_CACHE.get(_key)
    if hit is not None:
        return hit
    ignore_face = sum(a for a, ig, cf, _b in attacks
                      if ig and cf)
    if not wards:
        result = ignore_face + sum(
            a for a, ig, cf, _b in attacks if not ig and cf) \
            + direct
        if len(_FACE_AFTER_WARDS_CACHE) >= 8192:
            _FACE_AFTER_WARDS_CACHE.clear()
        _FACE_AFTER_WARDS_CACHE[_key] = result
        return result
    usable = tuple(sorted(
        ((a, cf, b) for a, ig, cf, b in attacks if not ig),
        reverse=True))
    ward0 = tuple(sorted(wards, reverse=True))
    # 線LS255：後綴可打臉攻和預算，葉節點免逐次 sum 切片
    _suffix_face = [0] * (len(usable) + 1)
    for _i in range(len(usable) - 1, -1, -1):
        _a, _cf, _b = usable[_i]
        _suffix_face[_i] = _suffix_face[_i + 1] + \
            (_a if _cf else 0)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def solve(i, ward_state, direct_left):
        # ward_state 恆降序（ward0 與 new_state 皆 sorted
        # reverse），首元<=0 即全解
        if not ward_state or ward_state[0] <= 0:
            return _suffix_face[i] + direct_left
        if i >= len(usable):
            need = sum(h for h in ward_state if h > 0)
            return direct_left - need \
                if direct_left >= need else -10 ** 9
        a, cf, bane = usable[i]
        best = -10 ** 9
        sub = solve(i + 1, ward_state, direct_left)
        if sub > -10 ** 8:
            best = max(best, (a if cf else 0) + sub)
        seen_h = set()
        for j, h in enumerate(ward_state):
            if h <= 0 or h in seen_h:
                continue
            seen_h.add(h)
            nh = 0 if bane else h - a
            new_state = tuple(sorted(
                ward_state[:j] + (nh,) + ward_state[j + 1:],
                reverse=True))
            best = max(best, solve(i + 1, new_state,
                                   direct_left))
        for j, h in enumerate(ward_state):
            if h > 0 and direct_left > 0:
                spend = min(h, direct_left)
                new_state = tuple(sorted(
                    ward_state[:j] + (h - spend,)
                    + ward_state[j + 1:], reverse=True))
                best = max(best, solve(
                    i, new_state, direct_left - spend))
                break
        return best

    result = solve(0, ward0, direct)
    if result <= -10 ** 8:
        result = ignore_face + direct
    else:
        result = ignore_face + result
    if len(_FACE_AFTER_WARDS_CACHE) >= 8192:
        _FACE_AFTER_WARDS_CACHE.clear()
    _FACE_AFTER_WARDS_CACHE[_key] = result
    return result


# 線MA255：_max_face_damage 跨呼叫快取。profile 實測
# synthetic 32局批次：119735 次呼叫中約74% 為完全相同
# 輸入（同一 threat 曲線逐 horizon 枚舉 count 向量、
# guaranteed/max/枚舉子集大量重疊），每次重跑
# branch-and-bound。函式為純函式（只讀 public 的
# attacks/engage_options/evo_candidates 與 chosen 選項
# 欄位），鍵涵蓋全部被讀欄位逐值等價；容量封頂滿則
# 清空（同 _FACE_AFTER_WARDS_CACHE 慣例，長跑不無界）。
_MAX_FACE_CACHE = {}
_MAX_FACE_CACHE_MAX = 32768


def _option_sig(o):
    try:
        return (o["cost"], o["space"], o["direct"], o["buff"],
                o["attack"], o["group"], o["evo_key"],
                o["evo_direct"], o["sevo_direct"], o["evo_buff"],
                o["sevo_buff"], o["sevo_face"])
    except (KeyError, TypeError):
        return (o.get("cost"), o.get("space", 0),
                o.get("direct"), o.get("buff"),
                o.get("attack"), o.get("group"),
                o.get("evo_key"), o.get("evo_direct", 0),
                o.get("sevo_direct", 0), o.get("evo_buff", 0),
                o.get("sevo_buff", 0), o.get("sevo_face", 0))


def _max_face_damage(public, chosen_options, pp, free_slots,
                     wards, can_evo, can_sevo):
    try:
        _key = (
            tuple(public["attacks"]),
            tuple(_option_sig(o)
                  for o in public["engage_options"]),
            tuple(
                (k, v.get("evo_direct", 0),
                 v.get("sevo_direct", 0), v.get("evo_buff", 0),
                 v.get("sevo_buff", 0), v.get("sevo_face", 0))
                if isinstance(v, dict) else (k, 0, 0, 0, 0, 0)
                for k, v in public["evo_candidates"].items()),
            tuple(_option_sig(o) for o in chosen_options),
            pp, free_slots, tuple(wards),
            bool(can_evo), bool(can_sevo))
        hash(_key)
    except Exception:
        return _max_face_damage_uncached(
            public, chosen_options, pp, free_slots, wards,
            can_evo, can_sevo)
    hit = _MAX_FACE_CACHE.get(_key)
    if hit is not None:
        return hit
    result = _max_face_damage_uncached(
        public, chosen_options, pp, free_slots, wards,
        can_evo, can_sevo)
    if len(_MAX_FACE_CACHE) >= _MAX_FACE_CACHE_MAX:
        _MAX_FACE_CACHE.clear()
    _MAX_FACE_CACHE[_key] = result
    return result


def _max_face_damage_uncached(public, chosen_options, pp,
                              free_slots, wards, can_evo,
                              can_sevo):
    """公開攻擊/策動 + 選定手牌選項，PP/格數/進化一次
    約束下最大打臉。chosen_options 每項含 group（同卡
    變體互斥）與 evo_key。

    線LS255 效能：原 <=12 選項全子集枚舉（4096 子集 ×
    進化指派 × _face_after_wards）使單次 threat_assessment
    實測 5.5s（沙盒每決策算兩次 Φ，不可接受）。改同組
    互斥遞迴 + 上界剪枝（branch-and-bound）：上界 =
    公開可打臉攻 + 已選/剩餘每組最大潛在（direct+buff+
    可打臉攻）+ 進化增益上界，恆 >= 實際打臉（守護只會
    折減、進化增攻至多 evo_atk+直傷/增益），剪枝不改
    最大值，結果與全子集枚舉逐值相同（測試以舊實作
    對照隨機案例鎖定）。選項預轉 tuple、遞迴增量維護
    direct/buff、無守護時葉評估走公式免逐指派重建。
    >12 選項維持原貪婪子集近似不變。
    """
    engage = public["engage_options"]
    all_opts = list(engage) + list(chosen_options)
    _greedy_mode = len(all_opts) > 12
    if _greedy_mode:
        # 貪婪選子集（PP/格數/同卡變體互斥），防子集枚舉
        # 爆炸拖垮沙盒每決策 Φ 計算
        def _eff(o):
            dmg = o["direct"] + o["buff"] + (
                o["attack"][0]
                if o.get("attack") and o["attack"][2] else 0)
            return dmg / (1.0 + o["cost"])
        _chosen, _pp, _slots, _groups = [], pp, free_slots, set()
        for o in sorted(all_opts, key=_eff, reverse=True):
            if o["cost"] <= _pp and o.get("space", 0) <= _slots \
                    and o.get("group") not in _groups:
                _chosen.append(o)
                _pp -= o["cost"]
                _slots -= o.get("space", 0)
                if o.get("group") is not None:
                    _groups.add(o.get("group"))
        all_opts = _chosen

    # 選項預轉 tuple：(cost,space,direct,buff,attack,group,
    # evo_key,evo_direct,sevo_direct,evo_buff,sevo_buff,
    # sevo_face,potential)；葉評估免逐次 dict.get。
    def _to_tuple(o):
        atk = o.get("attack")
        potential = max(0, o["direct"]) + max(0, o["buff"]) + (
            max(0, atk[0]) if atk and atk[2] else 0)
        return (o["cost"], o.get("space", 0), o["direct"],
                o["buff"], atk, o.get("group"),
                o.get("evo_key"), o.get("evo_direct", 0),
                o.get("sevo_direct", 0), o.get("evo_buff", 0),
                o.get("sevo_buff", 0), o.get("sevo_face", 0),
                potential)
    _opts = [_to_tuple(o) for o in all_opts]
    _pub_atk = list(public["attacks"])  # (atk,ig,cf,bane,key)
    _pub_evo = {}
    for _k, _c in public["evo_candidates"].items():
        _c = _c if isinstance(_c, dict) else {}
        _pub_evo[_k] = (_c.get("evo_direct", 0),
                        _c.get("sevo_direct", 0),
                        _c.get("evo_buff", 0),
                        _c.get("sevo_buff", 0),
                        _c.get("sevo_face", 0))

    def _eval_subset(chosen, direct, buff):
        """單一子集最佳進化指派打臉（原枚舉內層逐字語意）。"""
        attacks = list(_pub_atk)
        evo_cands = dict(_pub_evo)
        for idx, o in enumerate(chosen):
            if o[4]:
                key = o[6] if o[6] is not None else f"hand{idx}"
                attacks.append(o[4] + (key,))
                evo_cands[key] = o[7:12]
            elif o[7] or o[8]:
                key = o[6] if o[6] is not None else f"hand{idx}"
                evo_cands[key] = o[7:12]
        if not wards:
            # 公式：ignore+cf 攻和+direct，buff 套最大 cf
            # 攻擊者（無 cf 則浪費，含無攻擊時）；進化增益
            # = 直傷 + cf 攻擊增攻 + 增益 buff（有 cf 才計）。
            _ignore = _cf_sum = 0
            _has_cf = False
            _cf_atk_by_key = {}
            for a, ig, cf, _b, key in attacks:
                if cf:
                    _has_cf = True
                    _cf_sum += a
                    _cf_atk_by_key[key] = \
                        _cf_atk_by_key.get(key, 0) + 1
            best = _cf_sum + direct + (buff if _has_cf else 0)
            for evo_atk, _allowed, _di, _bi in (
                    (2, can_evo, 0, 2), (3, can_sevo, 1, 3)):
                if not _allowed:
                    continue
                for k, cand in evo_cands.items():
                    _extra_d = cand[_di] + (
                        cand[4] if evo_atk == 3 else 0)
                    val = _cf_sum + direct + _extra_d \
                        + evo_atk * _cf_atk_by_key.get(k, 0) \
                        + (buff + cand[_bi] if _has_cf else 0)
                    if val > best:
                        best = val
            return best if best > 0 else 0
        assignments = [(None, 0)]
        _seen_assign = set()
        _atk_by_key = {}
        for a, ig, cf, b, key in attacks:
            _atk_by_key.setdefault(key, []).append((a, ig, cf, b))
        for evo_atk, _allowed in ((2, can_evo), (3, can_sevo)):
            if not _allowed:
                continue
            for k, cand in evo_cands.items():
                if evo_atk == 3:
                    _extra = (cand[1] + cand[4], cand[3])
                else:
                    _extra = (cand[0], cand[2])
                _sig = (evo_atk, _extra,
                        tuple(_atk_by_key.get(k, ())))
                if _sig in _seen_assign:
                    continue
                _seen_assign.add(_sig)
                assignments.append((k, evo_atk))
        best = 0
        for evo_key, evo_atk in assignments:
            atk_list = []
            extra_direct = 0
            extra_buff = buff
            for a, ig, cf, bane, key in attacks:
                add = evo_atk if key == evo_key else 0
                atk_list.append((a + add, ig, cf, bane))
            if evo_key is not None:
                cand = evo_cands.get(evo_key)
                if cand is not None:
                    if evo_atk == 3:
                        extra_direct += cand[1] + cand[4]
                        extra_buff += cand[3]
                    else:
                        extra_direct += cand[0]
                        extra_buff += cand[2]
            if extra_buff and atk_list:
                idx = max(range(len(atk_list)),
                          key=lambda i: atk_list[i][0]
                          if atk_list[i][2] else -1)
                a, ig, cf, bane = atk_list[idx]
                atk_list[idx] = (a + extra_buff, ig, cf, bane)
                extra_buff = 0
            dmg = _face_after_wards(
                atk_list, direct + extra_direct
                + (extra_buff if atk_list else 0), wards)
            if dmg > best:
                best = dmg
        return best

    if _greedy_mode:
        n = len(_opts)
        subsets = [list(_opts), []] + [
            [o for j, o in enumerate(_opts) if j != i]
            for i in range(n)]
        return max((_eval_subset(
            c, sum(o[2] for o in c), sum(o[3] for o in c))
            for c in subsets), default=0)

    # 同組互斥分組（group=None 各自獨立組）
    _groups_map = {}
    _group_order = []
    for _i, o in enumerate(_opts):
        _key = ("g", o[5]) if o[5] is not None else ("i", _i)
        if _key not in _groups_map:
            _groups_map[_key] = []
            _group_order.append(_key)
        _groups_map[_key].append(o)
    _groups = []
    for _key in _group_order:
        opts = sorted(_groups_map[_key],
                      key=lambda o: o[12], reverse=True)
        _groups.append((max(0, opts[0][12]), opts))
    _groups.sort(key=lambda t: -t[0])
    _suffix = [0] * (len(_groups) + 1)
    for _i in range(len(_groups) - 1, -1, -1):
        _suffix[_i] = _suffix[_i + 1] + _groups[_i][0]
    _public_cf = sum(max(0, a) for a, _ig, cf, _b, _k
                     in _pub_atk if cf)
    _evo_bound = 0
    _all_cands = list(_pub_evo.values()) + [o[7:12]
                                            for o in _opts]
    if can_evo:
        _evo_bound = max(_evo_bound, max(
            (2 + max(0, c[0]) + max(0, c[2])
             for c in _all_cands), default=0))
    if can_sevo:
        _evo_bound = max(_evo_bound, max(
            (3 + max(0, c[1] + c[4]) + max(0, c[3])
             for c in _all_cands), default=0))
    _evo_bound = max(0, _evo_bound)
    best = _eval_subset([], 0, 0)
    # 線MA255：greedy 可行子集先給高下界供剪枝（原只以
    # 空子集起步，bound 弱時幾乎全枚舉）。greedy 子集
    # 本身是合法葉，best 取 max 不改最大值逐值等價。
    _g_chosen, _g_cost, _g_space, _g_direct, _g_buff = \
        [], 0, 0, 0, 0
    for _gmax, _gopts in _groups:
        for o in _gopts:
            if o[12] > 0 and _g_cost + o[0] <= pp \
                    and _g_space + o[1] <= free_slots:
                _g_chosen.append(o)
                _g_cost += o[0]; _g_space += o[1]
                _g_direct += o[2]; _g_buff += o[3]
                break
    if _g_chosen:
        best = max(best, _eval_subset(
            _g_chosen, _g_direct, _g_buff))
    chosen = []

    def _recurse(gi, cost, space, potential, direct, buff):
        nonlocal best
        # 上界剪枝：實際打臉恆 <= 此上界
        if _public_cf + potential + _suffix[gi] \
                + _evo_bound <= best:
            return
        if gi >= len(_groups):
            val = _eval_subset(chosen, direct, buff)
            if val > best:
                best = val
            return
        # 線MA255：原 _visited 以 (gi,cost,space,chosen ids)
        # 去重，但每組決策路徑唯一、同 chosen 不可能由
        # 不同路徑到達，visited 永不命中只付 sorted+tuple
        # 建構成本，移除逐值等價。
        _gmax, opts = _groups[gi]
        # 潛在非正組先試不選（較快取得高 best 供剪枝）
        _order = opts + [None] if _gmax > 0 else [None] + opts
        for o in _order:
            if o is None:
                _recurse(gi + 1, cost, space, potential,
                         direct, buff)
                continue
            _c = cost + o[0]
            _sp = space + o[1]
            if _c > pp or _sp > free_slots:
                continue
            chosen.append(o)
            _recurse(gi + 1, _c, _sp, potential + o[12],
                     direct + o[2], buff + o[3])
            chosen.pop()

    _recurse(0, 0, 0, 0, 0, 0)
    return best


def _public_lethal_state(env, player, horizon=1):
    """公開確定部分（線LO255 多回合）：逐對手回合 PP 成長
    （含後攻額外 PP 兩段各一次、pp_lock 只扣首個未來回合）、
    抽牌手牌張數、場攻/策動/紋章/倒數逐回合重複、進化
    超進化到點回合。horizon=累計對手回合數。"""
    horizon = max(1, int(_num(horizon, 1)))
    opp = 1 - player
    active = getattr(env, "active", player)
    opp_turn_now = (active == opp)
    turn = int(_num(getattr(env, "turn", 1), 1))
    turn_next = turn if opp_turn_now else (
        turn + 1 if not _is_second(env, opp) else turn)
    max_pp_now = int(_scalar(getattr(env, "max_pp", None), opp))
    extra = getattr(env, "extra_pp_used", [False, False])
    _extra_used = [bool(extra[0]), bool(extra[1])] \
        if isinstance(extra, (list, tuple)) and len(extra) >= 2 \
        else [True, True]
    pp_by_turn, turn_by_turn = [], []
    for i in range(horizon):
        t = turn_next + i
        turn_by_turn.append(t)
        if i == 0 and opp_turn_now:
            pp_i = int(_scalar(getattr(env, "cur_pp", None), opp))
        else:
            # 未來回合 max_pp 逐回合+1（上限10）；已輪到
            # 對手時本回合 max 即現值，之後才成長
            growth = i if opp_turn_now else i + 1
            pp_i = min(10, max_pp_now + growth)
            if i == 0:
                pp_i -= int(_scalar(
                    getattr(env, "pp_lock_next", None), opp))
            pp_i = max(0, pp_i)
        if _is_second(env, opp):
            seg = 0 if t <= 5 else 1
            if not _extra_used[seg]:
                pp_i += 1
                _extra_used[seg] = True  # 每段只用一次
        pp_by_turn.append(pp_i)
    pp = pp_by_turn[0]
    pp_total = sum(pp_by_turn)
    pp_max_single = max(pp_by_turn)
    hand_count = _count(getattr(env, "hands", None), opp)
    deck_count = _count(getattr(env, "decks", None), opp)
    hand_by_turn = []
    for i in range(horizon):
        draws = i if opp_turn_now else i + 1
        hand_by_turn.append(min(
            9, hand_count + min(draws, deck_count)))
    hand_next = hand_by_turn[-1]
    attacks = []
    evo_candidates = {}
    board_atk = 0
    for fi, f in enumerate(
            _seq(getattr(env, "boards", None), opp)[:5]):
        if _num(getattr(f, "hp", 0)) <= 0 or getattr(
                f, "cannot_attack", False):
            continue
        atk = max(0, int(_num(getattr(f, "atk"))))
        board_atk += atk
        if opp_turn_now:
            if not getattr(f, "can_attack", False):
                continue
            remaining = max(0, int(_num(
                getattr(f, "attack_count", 1), 1))
                - int(_num(getattr(f, "attacks_used", 0))))
            can_face = bool(getattr(f, "can_face", False))
        else:
            remaining = max(1, int(_num(
                getattr(f, "attack_count", 1), 1)))
            can_face = True
        key = f"board{fi}"
        _per_turn = max(1, int(_num(
            getattr(f, "attack_count", 1), 1)))
        for _t in range(horizon):
            _rem = remaining if _t == 0 else _per_turn
            _cf = can_face if _t == 0 else True
            for _ in range(_rem):
                attacks.append((atk, bool(getattr(
                    f, "ignore_ward", False)), _cf,
                    bool(getattr(f, "bane", False)), key))
        if (remaining > 0 or horizon >= 2) \
                and not getattr(f, "evolved", False) \
                and not getattr(f, "cannot_evolve", False):
            card = getattr(f, "card_data", None) or {}
            evo_d, evo_b = _branch_direct_buff(card, ("evolve",))
            sevo_d, sevo_b = _branch_direct_buff(
                card, ("super_evolve",))
            evo_candidates[key] = {
                "evo_direct": evo_d, "evo_buff": evo_b,
                "sevo_direct": sevo_d + evo_d,
                "sevo_buff": sevo_b + evo_b,
                "sevo_face": max(0, int(_num(
                    getattr(f, "sevo_face", 0))))}
    # 場上存活者逐回合再攻（守護吸收在 solver 只扣一次；
    # 換怪死亡者以謝幕期望另計）——上方已逐回合展開
    # 策動：場上從者/護符 act 直傷（公開實體）
    engage_options = []
    entities = []
    for f in _seq(getattr(env, "boards", None), opp)[:5]:
        if _num(getattr(f, "hp", 0)) > 0 and not getattr(
                f, "silenced", False):
            entities.append((getattr(f, "card_data", None) or {},
                             bool(getattr(
                                 f, "acted_this_turn", False))))
    for e in _seq(getattr(env, "amulet_entities", None),
                  opp)[:5]:
        if isinstance(e, dict):
            entities.append((e.get("card") or {},
                             bool(e.get("acted_this_turn"))))
    evidence = int(_scalar(
        getattr(env, "evidence_count", None), opp))
    for card, acted in entities:
        direct, buff = _branch_direct_buff(card, ("act",))
        if not direct and not buff:
            continue
        act_branches = [b for b in _branches(card)
                        if b.get("trigger") == "act"]
        cost = max([int(_num(b.get("act_cost")))
                    for b in act_branches] or [0])
        ev_cost = 0
        for b in act_branches:
            for a in b.get("actions") or []:
                if isinstance(a, dict) and a.get(
                        "action_type") == "gain_evidence":
                    ev_cost += max(0, -int(_num(
                        a.get("value"))))
        if ev_cost > evidence:
            continue
        repeatable = any(b.get("act_repeatable")
                         for b in act_branches)
        # 本回合已策動者首回合不可用，之後逐回合可用
        uses = horizon - 1 if (opp_turn_now and acted) else horizon
        if uses <= 0:
            continue
        if repeatable and cost > 0:
            uses = max(1, min(5 * horizon, pp_total // cost))
        elif repeatable and cost == 0 and ev_cost == 0:
            uses = 3 * horizon  # 0費可重複封頂防無界高估
        for u in range(uses):
            engage_options.append({
                "cost": cost, "direct": direct, "buff": buff,
                "attack": None, "space": 0,
                "group": f"engage{id(card)}-{u}",
                "name": str(card.get("name") or "策動")})
    # 紋章/回合起訖/謝幕確定與期望傷害（線LM255 補充）
    deterministic_direct = 0
    expected_extra = 0.0
    emblem_damage = 0
    for emb in _seq(getattr(env, "emblems", None), opp)[:5]:
        if not isinstance(emb, dict):
            continue
        d, _b = _branch_direct_buff(
            emb, ("start_of_turn", "end_of_turn",
                  "opp_end_of_turn"))
        emblem_damage += d * horizon
    deterministic_direct += emblem_damage
    _ward_atk = max([int(_num(getattr(f, "atk", 0)))
                     for f in _seq(
                         getattr(env, "boards", None), player)
                     if getattr(f, "ward", False)
                     and _num(getattr(f, "hp", 0)) > 0]
                    or [0])
    lastwords_expected = 0.0
    for f in _seq(getattr(env, "boards", None), opp)[:5]:
        if _num(getattr(f, "hp", 0)) <= 0 or getattr(
                f, "silenced", False):
            continue
        card = getattr(f, "card_data", None) or {}
        d, _b = _branch_direct_buff(card, ("last_words",))
        if d:
            # 必須撞守護且會死：確定；否則期望0.3（被解/
            # 換怪機率近似，明示非精確）
            if _ward_atk >= _num(getattr(f, "hp", 0)) > 0 \
                    and not getattr(f, "ignore_ward", False):
                deterministic_direct += d
            else:
                lastwords_expected += 0.3 * d
        for trig in ("start_of_turn", "end_of_turn"):
            d2, _b2 = _branch_direct_buff(card, (trig,))
            deterministic_direct += d2 * horizon
    for e in _seq(getattr(env, "amulet_entities", None),
                  opp)[:5]:
        if not isinstance(e, dict):
            continue
        card = e.get("card") or {}
        cd = e.get("countdown")
        turns_alive = horizon if cd is None else max(
            0, min(horizon, int(_num(cd, horizon))))
        for trig in ("start_of_turn", "end_of_turn"):
            d2, _b2 = _branch_direct_buff(card, (trig,))
            deterministic_direct += d2 * turns_alive
        if cd is not None and int(_num(cd)) <= horizon:
            d3, _b3 = _branch_direct_buff(
                card, ("last_words",))
            deterministic_direct += d3
    # 我方守護/從者謝幕回復：守護被打死時觸發，期望折減
    heal_expected = 0.0
    for f in _seq(getattr(env, "boards", None), player)[:5]:
        if _num(getattr(f, "hp", 0)) <= 0:
            continue
        card = getattr(f, "card_data", None) or {}
        heal = 0
        for br in _branches(card):
            if br.get("trigger") != "last_words":
                continue
            for a in br.get("actions") or []:
                if isinstance(a, dict) and a.get(
                        "action_type") == "heal":
                    heal += max(0, int(_num(a.get("value"))))
        if heal and getattr(f, "ward", False):
            heal_expected += heal if board_atk >= _num(
                getattr(f, "hp", 0)) else 0.3 * heal
    expected_extra = lastwords_expected - heal_expected
    occupied = len(_seq(getattr(env, "boards", None), opp)[:5]) \
        + len(_seq(getattr(env, "amulet_entities", None),
                   opp)[:5])
    _evo_turn = turn_next + horizon - 1
    _opp_second = _is_second(env, opp)
    can_evo = _evo_turn >= (4 if _opp_second else 5) \
        and _scalar(getattr(env, "ep", None), opp) > 0
    can_sevo = _evo_turn >= (6 if _opp_second else 7) \
        and _scalar(getattr(env, "sep", None), opp) > 0
    if opp_turn_now and getattr(
            env, "evolved_this_turn", [False, False])[opp]:
        can_evo = can_sevo = False
    return {"attacks": attacks, "board_atk": board_atk,
            "engage_options": engage_options,
            "evo_candidates": evo_candidates,
            "pp_next": pp, "pp_total": pp_total,
            "pp_by_turn": pp_by_turn,
            "turn_by_turn": turn_by_turn,
            "hand_by_turn": hand_by_turn,
            "horizon": horizon,
            "fusion_count": int(_scalar(
                getattr(env, "fusion_count", None), opp)),
            "rally_count": int(_scalar(
                getattr(env, "rally_count", None), opp)),
            "evidence_count": evidence,
            "hand_next": hand_next,
            "hand_count": hand_count, "deck_count": deck_count,
            "turn_next": turn_next, "opp_turn_now": opp_turn_now,
            "free_slots": max(0, 5 - occupied),
            "pp_max_single": pp_max_single,
            "deterministic_direct": deterministic_direct,
            "expected_extra": expected_extra,
            "emblem_damage": emblem_damage,
            "lastwords_expected": lastwords_expected,
            "can_evo": bool(can_evo), "can_sevo": bool(can_sevo)}



def _lethal_prob_dp_approx(relevant, public, guaranteed, my_hp,
                           pool, filler, hand_next, base):
    """相關牌型過多時的 DP 近似：標量狀態（已抽/額外傷害
    封頂）序貫超幾何，PP/格數以總傷害上限封頂近似。
    守護吸收已含在 guaranteed，手牌貢獻為上限近似。"""
    comb = _comb
    needed = max(0, int(my_hp) - guaranteed)
    cap = needed + 10
    profiles = []
    for e in relevant[:10]:
        best = None
        for o in e["options"]:
            dmg = o["direct"] + o["buff"] + (
                o["attack"][0] if o["attack"]
                and o["attack"][2] else 0) + max(
                    o["evo_direct"], o["sevo_direct"])
            if best is None or dmg > best[0]:
                best = (dmg, o["cost"], o["space"])
        if best and best[0] > 0:
            profiles.append((e["left"], best[0], best[1],
                             best[2]))
    # PP/格數總上限：貪婪 knap 最大額外傷害
    _items = []
    for left, dmg, cost, space in profiles:
        _items.extend([(dmg, cost, space)] * min(left, hand_next))
    _items.sort(key=lambda x: -(x[0] / (1.0 + x[1])))
    _pp, _slots, _max_add = public.get("pp_total", public["pp_next"]), \
        public["free_slots"], 0
    for dmg, cost, space in _items:
        if cost <= _pp and space <= _slots:
            _pp -= cost; _slots -= space; _max_add += dmg
    cap = min(cap, _max_add)
    states = {(0, 0): 1.0}
    remaining_pool = pool
    for left, dmg, cost, space in profiles:
        new_states = {}
        for (used, add), prob in states.items():
            slots = hand_next - used
            if slots < 0 or remaining_pool < slots:
                continue
            denom = comb(remaining_pool, slots)
            for cnt in range(min(left, slots) + 1):
                rest = slots - cnt
                if rest > remaining_pool - left:
                    continue
                p_cnt = comb(left, cnt) * comb(
                    remaining_pool - left, rest) / denom
                if p_cnt <= 0:
                    continue
                key = (used + cnt,
                       min(cap, add + cnt * dmg))
                new_states[key] = new_states.get(key, 0.0) \
                    + prob * p_cnt
        states = new_states
        remaining_pool -= left
        if not states:
            break
    prob_lethal = expected_add = 0.0
    for (_u, add), prob in states.items():
        expected_add += prob * add
        if add >= needed:
            prob_lethal += prob
    base.update(probability=_clamp(prob_lethal, 0.0, 1.0),
                expected_damage=float(guaranteed + expected_add),
                truncated=True)
    return base



def _prior_context(env, opp, prior_cards):
    """線MA255：單一先驗的 horizon 無關部分只算一次。

    profile/seen/增幅融合節奏率原在每 horizon（至6）與
    threat_assessment 各重算一遍（seen 掃墓地/場上、
    share 分組整副40張）；context 在一次
    opponent_lethal_probability 曲線內共用，逐值相同。
    """
    profile = _damage_profile(prior_cards)
    seen = _seen_counts(env, opp)
    _rem_total = _rem_spell = _rem_fusion = 0
    if isinstance(prior_cards, (list, tuple)):
        _by_name = {}
        for c in prior_cards:
            if isinstance(c, dict):
                _by_name.setdefault(
                    str(c.get("name") or "?"), []).append(c)
        for _name, _cards in _by_name.items():
            _left = max(0, len(_cards) - seen.get(_name, 0))
            if not _left:
                continue
            _rem_total += _left
            _c0 = _cards[0]
            if str(_c0.get("type", "")) in ("4", "spell", "法術"):
                _rem_spell += _left
            if _c0.get("fusion_target") or any(
                    b.get("trigger") == "hand_fusion"
                    for b in _branches(_c0)):
                _rem_fusion += _left
    _spell_share = (_rem_spell / _rem_total) if _rem_total else 0.0
    _fusion_share = (_rem_fusion / _rem_total) \
        if _rem_total else 0.0
    return {"profile": profile, "seen": seen,
            "sb_per_turn": min(1.5, 2.0 * _spell_share),
            "fusion_per_turn": min(1.0, 4.0 * _fusion_share)}


def _lethal_prob_single_prior(env, player, prior_cards, public,
                              wards, my_hp, horizon=1,
                              _ctx=None):
    """單一先驗構築的被斬機率（多元超幾何枚舉）。"""
    opp = 1 - player
    guaranteed = _max_face_damage(
        public, [], public.get("pp_total", public["pp_next"]), public["free_slots"],
        wards, public["can_evo"], public["can_sevo"]) \
        + public.get("deterministic_direct", 0)
    base = {"probability": 1.0 if guaranteed >= my_hp > 0
            else 0.0,
            "expected_damage": float(
                guaranteed + public.get("expected_extra", 0.0)),
            "guaranteed_damage": int(guaranteed),
            "max_damage": int(guaranteed),
            "prior_known": False, "sources": [],
            "truncated": False}
    # 線LO255 牌型節奏率見 _prior_context（線MA255 共用）
    if _ctx is None:
        _ctx = _prior_context(env, opp, prior_cards)
    profile = _ctx["profile"]
    if not profile:
        return base
    seen = _ctx["seen"]
    sb_per_turn = _ctx["sb_per_turn"]
    fusion_per_turn = _ctx["fusion_per_turn"]
    est_sb = sb_per_turn * max(0, horizon - 1)
    est_fusion = public.get("fusion_count", 0) \
        + fusion_per_turn * horizon
    pp_by_turn = public.get("pp_by_turn") or [public["pp_next"]]
    relevant = []
    for entry in profile:
        left = entry["copies"] - seen.get(entry["name"], 0)
        if left <= 0:
            continue
        affordable = []
        for o in entry["options"]:
            o = dict(o)
            # 增幅減費：持有越久費用越低（估計增幅次數）
            if o.get("sb_reduction"):
                o["cost"] = max(0, o["cost"] - int(
                    o["sb_reduction"] * est_sb))
            # 融合召喚付費（hand_fusion restore_pp 負值）
            if o.get("fusion_pay") and o.get("setup_atk"):
                o["cost"] = o["cost"] + o["fusion_pay"] \
                    if o["direct"] or o["attack"] else o["fusion_pay"]
            if o["cost"] > public.get(
                    "pp_max_single", public["pp_next"]):
                continue
            # 最早可打回合（費用曲線到點）
            earliest = next(
                (i + 1 for i, pp_i in enumerate(pp_by_turn)
                 if pp_i >= o["cost"]), None)
            if earliest is None:
                continue
            o["earliest_offset"] = earliest
            # 門檻直傷：增幅/融合累計到點才計
            for thr, d, b in o.get("sb_thresholds") or ():
                if est_sb + sb_per_turn >= thr:
                    o["direct"] += d; o["buff"] += b
            for thr, d, b in o.get("fusion_thresholds") or ():
                if est_fusion >= thr:
                    o["direct"] += d; o["buff"] += b
            # 護符倒數到期謝幕：打出後倒數<剩餘回合才到期
            if o.get("countdown") is not None \
                    and o.get("countdown_direct") \
                    and o["countdown"] < horizon - earliest + 1:
                o["direct"] += o["countdown_direct"]
            # 攻擊次數：疾馳打出當回合起逐回合攻；突進/
            # 鋪場/融合召喚次回合起攻（守護吸收只扣一次，
            # 以總攻近似，明示上限估計）
            if o.get("attack"):
                atk, ig, cf, bane = o["attack"]
                mult = (horizon - earliest + 1) if cf \
                    else max(0, horizon - earliest)
                o["attack"] = (atk * mult, ig, mult > 0, bane) \
                    if mult > 0 else None
            elif o.get("setup_atk"):
                mult = max(0, horizon - earliest)
                if mult > 0:
                    o["attack"] = (
                        o["setup_atk"] * mult,
                        o.get("ignore_ward", False), True,
                        o.get("bane", False))
            if not (o["direct"] or o["buff"] or o.get("attack")
                    or o.get("evo_direct")
                    or o.get("sevo_direct")):
                continue
            affordable.append(o)
        if not affordable:
            continue
        potential = max(
            o["direct"] + o["buff"] + (
                o["attack"][0] if o["attack"]
                and o["attack"][2] else 0)
            + max(o["evo_direct"], o["sevo_direct"])
            for o in affordable)
        relevant.append({"name": entry["name"], "left": left,
                         "options": affordable,
                         "potential": potential})
    if not relevant:
        base["prior_known"] = True
        return base
    # 同效果 profile 合併張數，減少枚舉維度
    _merged = {}
    for e in relevant:
        _sig = tuple(sorted(
            (o["cost"], o["direct"], o["buff"], o["attack"],
             o["space"], o["evo_direct"], o["sevo_direct"])
            for o in e["options"]))
        if _sig in _merged:
            _merged[_sig]["left"] += e["left"]
        else:
            _merged[_sig] = dict(e)
    relevant = list(_merged.values())
    relevant.sort(key=lambda e: -e["potential"])
    truncated = len(relevant) > 12
    relevant = relevant[:12]
    hand_next = public["hand_next"]
    unseen = public["hand_count"] + public["deck_count"]
    rel_total = sum(e["left"] for e in relevant)
    pool = max(unseen, rel_total, hand_next)
    filler = max(0, pool - rel_total)
    # 最大傷害：相關牌全上手（至手牌上限）子集求解
    expanded = []
    for ei, e in enumerate(relevant):
        for copy_i in range(min(e["left"], hand_next)):
            for o in e["options"]:
                expanded.append(dict(
                    o, group=f"r{ei}c{copy_i}",
                    evo_key=f"r{ei}c{copy_i}"))
    max_damage = _max_face_damage(
        public, expanded, public.get("pp_total", public["pp_next"]),
        public["free_slots"], wards,
        public["can_evo"], public["can_sevo"]) \
        + public.get("deterministic_direct", 0)
    base.update(prior_known=True, max_damage=int(max_damage),
                truncated=truncated)
    if guaranteed >= my_hp > 0:
        # 確定斬殺：機率1，期望以手牌潛在傷害機率加權
        # 近似（不枚舉，防沙盒吞吐；梯度方向正確）
        _pool = max(public["hand_count"]
                    + public["deck_count"], hand_next)
        _extra = sum(
            e["potential"] * _prob_in_hand(
                e["left"], _pool, hand_next)
            for e in relevant)
        base.update(
            probability=1.0,
            expected_damage=float(
                guaranteed + min(_extra, 20.0)
                + public.get("expected_extra", 0.0)))
        return base
    if max_damage < my_hp and hand_next <= 0:
        return base
    # 枚舉規模閘門：相關牌型多/手牌大時改 DP 近似，
    # 防沙盒每決策兩次 Φ 計算被枚舉拖垮。線LZ255：
    # 原閘門 4000 向量×曲線6回合×每決策2次，synthetic
    # 實測 threat 平均48ms、佔批次97%、約3.5秒/局，
    # 420局/輪首批256局十餘分鐘無進度（Nai截圖0局）。
    # 閘門降至128向量（小規模仍精確枚舉，大規模走既有
    # DP標量近似，truncated明示），吞吐優先。
    # 線MA255 再降至32向量（明示近似擴大）：synthetic
    # 32局批次實測再快約20%，同種子1635樣本 target
    # 與128閘門對照僅2筆差異、最大0.00034、動作全同；
    # DP近似機率/期望方向不變，truncated 旗標照常。
    _vectors = 1
    for e in relevant:
        _vectors *= min(e["left"], hand_next) + 1
        if _vectors > 32:
            break
    if _vectors > 32:
        return _lethal_prob_dp_approx(
            relevant, public, guaranteed, my_hp, pool, filler,
            hand_next, base)
    # 多元超幾何枚舉相關牌張數向量
    comb = _comb
    denom = comb(pool, hand_next) if pool >= hand_next else 1
    prob = expected = 0.0
    counts = [0] * len(relevant)

    def _recurse(idx, used, weight_num):
        nonlocal prob, expected
        if idx == len(relevant):
            filler_drawn = hand_next - used
            if filler_drawn < 0 or filler_drawn > filler:
                return
            p = weight_num * comb(filler, filler_drawn) / denom
            if p <= 0:
                return
            chosen = []
            for ei, cnt in enumerate(counts):
                for copy_i in range(cnt):
                    for o in relevant[ei]["options"]:
                        chosen.append(dict(
                            o, group=f"r{ei}c{copy_i}",
                            evo_key=f"r{ei}c{copy_i}"))
            dmg = _max_face_damage(
                public, chosen, public.get("pp_total", public["pp_next"]),
                public["free_slots"], wards,
                public["can_evo"], public["can_sevo"]) \
                + public.get("deterministic_direct", 0)
            expected += p * dmg
            if dmg >= my_hp:
                prob += p
            return
        e = relevant[idx]
        for cnt in range(min(e["left"],
                             hand_next - used) + 1):
            counts[idx] = cnt
            _recurse(idx + 1, used + cnt,
                     weight_num * comb(e["left"], cnt))
        counts[idx] = 0

    if hand_next > 0:
        _recurse(0, 0, 1)
    else:
        expected = float(guaranteed)
    sources = []
    for e in relevant:
        p_any = _prob_in_hand(e["left"], pool, hand_next)
        if p_any > 0:
            sources.append({"name": e["name"],
                            "prob_in_hand": round(p_any, 4),
                            "potential": e["potential"]})
    base.update(probability=_clamp(prob, 0.0, 1.0),
                expected_damage=float(
                    expected + public.get("expected_extra", 0.0)),
                sources=sources[:5])
    return base


def _adaptive_horizon(env, player, mixture):
    """曲線長度：至少4個對手回合，延伸至超進化到點、
    關鍵卡費用曲線到點、護符倒數到期、增幅/融合門檻
    估計到點，封頂6（效能與資訊衰減）。"""
    opp = 1 - player
    turn = int(_num(getattr(env, "turn", 1), 1))
    opp_turn_now = getattr(env, "active", player) == opp
    turn_next = turn if opp_turn_now else (
        turn + 1 if not _is_second(env, opp) else turn)
    horizon = 4
    sevo_turn = 6 if _is_second(env, opp) else 7
    if turn_next < sevo_turn:
        horizon = max(horizon, sevo_turn - turn_next + 1)
    for e in _seq(getattr(env, "amulet_entities", None), opp):
        if isinstance(e, dict) and e.get("countdown") is not None:
            horizon = max(horizon,
                          int(_num(e.get("countdown"))) + 1)
    for cards, _w in mixture:
        for entry in _damage_profile(cards):
            for o in entry["options"]:
                potential = o["direct"] + (
                    o["attack"][0] if o.get("attack") else 0) \
                    + o.get("setup_atk", 0)
                if potential >= 4 and o["cost"] > turn_next:
                    # 費用曲線到點回合（PP約=回合數封頂10）
                    horizon = max(
                        horizon,
                        min(o["cost"], 10) - turn_next + 1)
                for thr, _d, _b in o.get("sb_thresholds") or ():
                    horizon = max(horizon, min(6, thr // 2 + 1))
                for thr, _d, _b in o.get(
                        "fusion_thresholds") or ():
                    horizon = max(horizon, thr + 1)
    return max(3, min(6, horizon))


def opponent_lethal_probability(env, player,
                                opp_prior_cards=None,
                                horizon=None,
                                _ctx_by_id=None) -> dict:
    """自己被對手斬殺的機率與多回合傷害曲線（公開+先驗）。

    線LO255（Nai 明示不只要兩回合、要根據對手的牌算）：
    curve 逐對手回合（offset 1..horizon）給該回合 PP/
    手牌張數、累計斬殺機率、累計期望傷害、該回合期望
    增量、確定/最大累計傷害。horizon 預設依牌型節奏
    自適應（至少4、至超進化/關鍵卡費用/倒數/增幅融合
    門檻到點、封頂6）。每回合含 PP 成長與後攻額外 PP、
    抽牌、場攻/策動/紋章/回合起訖重複、鋪場與疾馳逐
    回合攻擊、進化超進化到點、增幅減費與門檻、融合
    累計門檻與融合召喚、護符倒數到期謝幕；手牌組成以
    牌型先驗扣已見張數多元超幾何。probability 為下
    回合、probability_two_turns 為累計2回合（相容舊欄
    位）、probability_horizon 為曲線末端。
    opp_prior_cards：單副構築或 belief 後驗混合
    [(構築, 權重)]。先驗未知只計公開確定傷害（下界）。
    永不讀對手手牌/牌庫身分，僅張數。
    """
    empty = {"probability": 0.0, "expected_damage": 0.0,
             "guaranteed_damage": 0, "max_damage": 0,
             "probability_two_turns": 0.0,
             "expected_damage_two_turns": 0.0,
             "guaranteed_damage_two_turns": 0,
             "max_damage_two_turns": 0,
             "probability_horizon": 0.0,
             "expected_damage_horizon": 0.0,
             "horizon": 0, "curve": [],
             "lethal_window_offset": None,
             "prior_known": False, "pp_next": 0,
             "hand_next": 0, "board_atk": 0, "ward_hp": [],
             "sources": [], "truncated": False,
             "opp_turn_now": False, "emblem_damage": 0,
             "lastwords_expected": 0.0}
    if env is None or not _valid_side(player):
        return empty
    my_hp = _scalar(getattr(env, "hp", None), player, 20.0)
    if getattr(env, "done", False) or my_hp <= 0:
        winner = getattr(env, "winner", None)
        prob = 1.0 if (my_hp <= 0
                       or winner == 1 - player) else 0.0
        empty.update(probability=prob,
                     probability_two_turns=prob,
                     probability_horizon=prob)
        return empty
    wards = _ward_hp_list(env, player)
    mixture = _normalize_prior_mixture(opp_prior_cards)
    # 線MA255：每先驗 context 曲線全 horizon 共用一次
    _ctxs = dict(_ctx_by_id or {})
    for _cards, _w in mixture:
        if id(_cards) not in _ctxs:
            _ctxs[id(_cards)] = _prior_context(
                env, 1 - player, _cards)
    if horizon is None:
        horizon = _adaptive_horizon(env, player, mixture)
    horizon = max(1, min(8, int(_num(horizon, 4))))

    def _for_horizon(h):
        public = _public_lethal_state(env, player, horizon=h)
        if not mixture:
            result = _lethal_prob_single_prior(
                env, player, None, public, wards, my_hp,
                horizon=h)
        else:
            prob = expected = 0.0
            guaranteed = max_damage = 0
            prior_known = truncated = False
            sources = []
            for cards, weight in mixture:
                r = _lethal_prob_single_prior(
                    env, player, cards, public, wards, my_hp,
                    horizon=h, _ctx=_ctxs.get(id(cards)))
                prob += weight * r["probability"]
                expected += weight * r["expected_damage"]
                guaranteed = max(guaranteed,
                                 r["guaranteed_damage"])
                max_damage = max(max_damage, r["max_damage"])
                prior_known = prior_known or r["prior_known"]
                truncated = truncated or r["truncated"]
                sources.extend(r["sources"])
            result = {"probability": _clamp(prob, 0.0, 1.0),
                      "expected_damage": float(expected),
                      "guaranteed_damage": int(guaranteed),
                      "max_damage": int(max_damage),
                      "prior_known": prior_known,
                      "sources": sources[:5],
                      "truncated": truncated}
        return result, public

    curve = []
    results, publics = [], []
    prev_prob = prev_expected = 0.0
    prev_guaranteed = prev_max = 0
    for h in range(1, horizon + 1):
        r, public = _for_horizon(h)
        # 累計量單調不減（近似誤差不使曲線倒退）
        prob = max(prev_prob, r["probability"])
        expected = max(prev_expected, r["expected_damage"])
        guaranteed = max(prev_guaranteed,
                         r["guaranteed_damage"])
        max_damage = max(prev_max, r["max_damage"])
        curve.append({
            "offset": h,
            "opp_turn": public["turn_by_turn"][-1],
            "pp": public["pp_by_turn"][-1],
            "pp_total": public["pp_total"],
            "hand_size": public["hand_by_turn"][-1],
            "probability": round(prob, 4),
            "expected_damage": round(expected, 3),
            "expected_this_turn": round(
                expected - prev_expected, 3),
            "guaranteed_damage": int(guaranteed),
            "max_damage": int(max_damage)})
        results.append(r)
        publics.append(public)
        prev_prob, prev_expected = prob, expected
        prev_guaranteed, prev_max = guaranteed, max_damage
    result, public = results[0], publics[0]
    idx2 = min(1, horizon - 1)
    result2, public2 = results[idx2], publics[idx2]
    window = next((c["offset"] for c in curve
                   if c["probability"] >= 0.5), None)
    result.update(
        probability_two_turns=curve[idx2]["probability"],
        expected_damage_two_turns=
            curve[idx2]["expected_damage"],
        guaranteed_damage_two_turns=
            curve[idx2]["guaranteed_damage"],
        max_damage_two_turns=curve[idx2]["max_damage"],
        probability_horizon=curve[-1]["probability"],
        expected_damage_horizon=curve[-1]["expected_damage"],
        horizon=horizon, curve=curve,
        lethal_window_offset=window,
        pp_next=public["pp_next"],
        pp_by_turn=publics[-1]["pp_by_turn"],
        pp_two_turns=public2["pp_total"],
        hand_next=public["hand_next"],
        hand_two_turns=public2["hand_next"],
        board_atk=public["board_atk"],
        ward_hp=wards,
        opp_turn_now=public["opp_turn_now"],
        emblem_damage=public.get("emblem_damage", 0),
        lastwords_expected=round(
            public.get("lastwords_expected", 0.0), 3),
        my_hp=my_hp)
    return result

def defense_bonus(prob_before, prob_after,
                  cap=OPP_MODEL_BONUS_CAP) -> float:
    """防守獎勵：降低被斬機率得正、送斬窗口得負（夾 cap）。"""
    if isinstance(prob_before, bool) \
            or isinstance(prob_after, bool):
        return 0.0
    before = _num(prob_before, None) if isinstance(
        prob_before, Real) else None
    after = _num(prob_after, None) if isinstance(
        prob_after, Real) else None
    if before is None or after is None:
        return 0.0
    return cap * _clamp(before - after, -1.0, 1.0)


def opp_lethal_label(result) -> str:
    """Alt+S/推演標示：被斬機率與依據（先驗未知明示下界）。"""
    if not isinstance(result, dict):
        return "被斬機率未知"
    prob = _clamp(_num(result.get("probability")), 0.0, 1.0)
    label = (f"被斬機率{prob:.0%}（公開場攻"
             f"{int(_num(result.get('board_atk')))}"
             f"+手牌期望{float(_num(result.get('expected_damage'))):.1f}傷"
             f"，對手PP{int(_num(result.get('pp_next')))}")
    if result.get("ward_hp"):
        label += f"，守護{result['ward_hp']}"
    if result.get("probability_two_turns") is not None:
        label += (f"，兩回合累計"
                  f"{float(_num(result.get('probability_two_turns'))):.0%}"
                  f"/期望{float(_num(result.get('expected_damage_two_turns'))):.1f}傷")
    curve = result.get("curve") or []
    if len(curve) >= 3:
        label += "，多回合曲線" + "/".join(
            f"T+{c.get('offset')}:{float(_num(c.get('probability'))):.0%}"
            f"({float(_num(c.get('expected_this_turn'))):.0f}傷)"
            for c in curve)
    label += "）" if result.get("prior_known") \
        else "，牌型先驗未知僅公開下界）"
    return label


def threat_assessment(env, player, opp_prior_cards=None) -> dict:
    """對手威脅評估分解（公開資訊+牌型先驗，見模組 docstring）。

    回傳各分量與 phi（戰略勢能 [-1,1]）。先驗缺失時機率
    項為 0 明示（prior_known=False），不捏造。
    """
    empty = {"phi": 0.0, "prior_known": False, "aoe_prob": 0.0,
             "removal_prob": 0.0, "heal_expected": 0.0,
             "face_expected": 0.0, "lethal_risk": 0.0,
             "pressure": 0.0, "answer_score": 0.0,
             "aoe_risk": 0.0, "removal_risk": 0.0,
             "opp_lethal_probability": 0.0,
             "expected_opp_damage": 0.0,
             "guaranteed_opp_damage": 0,
             "max_opp_damage": 0,
             "missed_defense_risk": 0.0, "opp_next_pp": 0,
             "opp_lethal_probability_two_turns": 0.0,
             "expected_opp_damage_two_turns": 0.0,
             "opp_lethal_probability_horizon": 0.0,
             "expected_opp_damage_horizon": 0.0,
             "opp_lethal_curve": [],
             "opp_lethal_window_offset": None}
    if env is None or not _valid_side(player):
        return empty
    opp = 1 - player
    my = _board_stats(env, player)
    op = _board_stats(env, opp)
    my_hp = max(0.0, _scalar(getattr(env, "hp", None), player, 20.0))
    opp_hp = max(1.0, _scalar(getattr(env, "hp", None), opp, 20.0))
    # 線LM255：被斬機率（公開場攻/策動/進化+先驗手牌
    # 超幾何）；opp_next_pp 以其時序計算為準（已輪到對手
    # 時為 cur_pp+額外PP，未輪到為 max+1+額外PP）。
    _mixture_pre = _normalize_prior_mixture(opp_prior_cards)
    _top_pre = max(_mixture_pre, key=lambda x: x[1])[0] \
        if _mixture_pre else None
    _ctx_pre = (_prior_context(env, opp, _top_pre)
                if _top_pre is not None else None)
    lethal = opponent_lethal_probability(
        env, player, opp_prior_cards,
        _ctx_by_id=({id(_top_pre): _ctx_pre}
                    if _ctx_pre is not None else None))
    opp_next_pp = float(lethal["pp_next"])
    opp_ep = _scalar(getattr(env, "ep", None), opp) \
        + _scalar(getattr(env, "sep", None), opp)
    answers = _hand_answers(env, player)

    _mixture = _normalize_prior_mixture(opp_prior_cards)
    _top_prior = max(_mixture, key=lambda x: x[1])[0] \
        if _mixture else None
    profile = threat_profile(_top_prior)
    prior_known = any(profile[k] for k in profile) \
        or lethal["prior_known"]
    seen = (_ctx_pre["seen"]
            if prior_known and _ctx_pre is not None
            else _seen_counts(env, opp) if prior_known
            else Counter())
    opp_hand_n = _count(getattr(env, "hands", None), opp)
    unseen = opp_hand_n + _count(getattr(env, "decks", None), opp)
    aoe_prob, _, aoe_dmg = _category_threat(
        profile["aoe"], seen, unseen, opp_hand_n, opp_next_pp)
    removal_prob, _, _ = _category_threat(
        profile["removal"], seen, unseen, opp_hand_n, opp_next_pp)
    _, heal_expected, _ = _category_threat(
        profile["heal"], seen, unseen, opp_hand_n, opp_next_pp)
    _, face_expected, _ = _category_threat(
        profile["face"], seen, unseen, opp_hand_n, opp_next_pp)

    # 清場風險：機率 × 我方場面被清比例（全壓小怪最痛，
    # 分散/大屁股/留後手自然降低）
    if my["value"] > 0 and aoe_prob > 0:
        killed = sum(a + h for a, h in my["followers"]
                     if h <= aoe_dmg)
        aoe_risk = aoe_prob * (killed / my["value"])
    else:
        aoe_risk = 0.0
    # 解牌風險：最大威脅佔場面比例 × 被單解機率
    removal_risk = (removal_prob * my["biggest"] / my["value"]
                    if my["value"] > 0 else 0.0)

    # 壓制/逼解：場攻逼近對手血量且對手答案付不起/機率低
    # 時最不舒服；對手有 EP 可進化解場亦是被逼交資源。
    pressure_raw = _clamp(my["atk"] / opp_hp, 0.0, 1.0)
    answer_prob = max(aoe_prob, removal_prob)
    pressure = pressure_raw * (1.0 - 0.6 * answer_prob)
    if pressure_raw >= 0.4 and opp_ep > 0 and answer_prob < 0.5:
        pressure += 0.15 * pressure_raw  # 逼交進化點
    pressure = _clamp(pressure, 0.0, 1.0)

    # 斬殺窗口（線LM255）：真機率為主、期望傷害邊際為輔
    # ——場攻16>=血10機率飽和1時，解一隻/鋪守護/回復使
    # 期望傷害下降仍得獎勵，不因飽和無梯度。守護吸收已
    # 計入機率；手牌回復未打出不算防禦（對手先攻）。
    lethal_prob = lethal["probability"]
    # 線LO255：多回合折扣風險——不只下回合，依對手牌
    # 曲線逐回合折扣（越遠越不確定），提前解場/回復/
    # 守護降低整條曲線皆得獎勵；下回合權重最高。
    _discounts = (1.0, 0.78, 0.60, 0.46, 0.36, 0.28, 0.22, 0.18)
    lethal_risk = 0.0
    for _i, _c in enumerate(lethal.get("curve") or []):
        _r = 0.5 * _num(_c.get("probability")) + 0.5 * _clamp(
            _num(_c.get("expected_damage"))
            / max(1.0, my_hp), 0.0, 2.0) / 2.0
        lethal_risk = max(
            lethal_risk,
            _discounts[min(_i, len(_discounts) - 1)] * _r)
    if not lethal.get("curve"):
        lethal_risk = _clamp(
            0.5 * lethal_prob + 0.5 * _clamp(
                lethal["expected_damage"] / max(1.0, my_hp),
                0.0, 2.0) / 2.0, 0.0, 1.0)
    lethal_risk = _clamp(lethal_risk, 0.0, 1.0) \
        if my_hp > 0 else 1.0
    horizon_prob = _num(lethal.get("probability_horizon"))
    # 送斬窗口懲罰：已輪到對手、我方尚有剩餘PP且手牌有
    # 可打防守牌（解場/清場/回復/守護）或場上有未用攻擊
    # 者可換怪，卻結束回合留場攻>=血量/高被斬機率。
    missed_defense = 0.0
    if getattr(env, "active", player) == opp \
            and not getattr(env, "done", False) \
            and (lethal_prob >= 0.5
                 or horizon_prob >= 0.85
                 or lethal["board_atk"] >= my_hp > 0):
        leftover_pp = _scalar(
            getattr(env, "cur_pp", None), player)
        if leftover_pp > 0:
            defense_available = False
            for card in _seq(getattr(env, "hands", None),
                             player):
                if not isinstance(card, dict):
                    continue
                cost = max(0.0, _num(card.get("cost"))
                           - _num(card.get("cost_reduction")))
                if cost > leftover_pp:
                    continue
                cls = classify_card(card)
                if cls["removal"] > 0 or cls["aoe"] > 0 \
                        or cls["heal"] > 0 or cls["ward"] > 0:
                    defense_available = True
                    break
            if not defense_available and op["count"] > 0:
                defense_available = any(
                    getattr(f, "can_attack", False)
                    and _num(getattr(f, "atk", 0)) > 0
                    and _num(getattr(f, "hp", 0)) > 0
                    for f in _seq(
                        getattr(env, "boards", None), player))
            if defense_available:
                missed_defense = max(
                    lethal_prob, 0.7 * horizon_prob) * min(
                    1.0, leftover_pp / 2.0)

    # 保留解牌：對手場面威脅/先驗大威脅到點時有答案加分
    opp_threat = _clamp(op["atk"] / max(1.0, my_hp), 0.0, 1.0)
    imminent = 0.0
    if prior_known:
        # 下回合對手費用曲線到點的關鍵卡（清場/解牌）機率
        imminent = max(aoe_prob, removal_prob)
    need = max(opp_threat, 0.7 * imminent)
    have_answer = 1.0 if (answers["removal"] > 0
                          or answers["aoe"] > 0) else 0.0
    answer_score = need * (have_answer - 0.5) * 2.0  # 有+need/無-need
    # 線LM255：被斬機率高時答案必須現在用掉，保留加分
    # 依機率折減，否則解場後失去保留分反而被懲罰。
    answer_score *= (1.0 - max(lethal_prob, 0.5 * horizon_prob))

    heal_discount = _clamp(heal_expected / 10.0, 0.0, 1.0) \
        * pressure_raw

    phi = (_W_PRESSURE * pressure
           + _W_ANSWER * _clamp(answer_score)
           - _W_AOE_RISK * aoe_risk
           - _W_REMOVAL_RISK * removal_risk
           - _W_LETHAL_RISK * lethal_risk
           - 0.20 * missed_defense
           - _W_HEAL_DISCOUNT * heal_discount)
    return {"phi": _clamp(phi), "prior_known": prior_known,
            "aoe_prob": round(aoe_prob, 4),
            "removal_prob": round(removal_prob, 4),
            "heal_expected": round(heal_expected, 3),
            "face_expected": round(face_expected, 3),
            "lethal_risk": round(lethal_risk, 4),
            "pressure": round(pressure, 4),
            "answer_score": round(answer_score, 4),
            "aoe_risk": round(aoe_risk, 4),
            "removal_risk": round(removal_risk, 4),
            "opp_lethal_probability": round(lethal_prob, 4),
            "expected_opp_damage": round(
                lethal["expected_damage"], 3),
            "guaranteed_opp_damage":
                lethal["guaranteed_damage"],
            "max_opp_damage": lethal["max_damage"],
            "missed_defense_risk": round(missed_defense, 4),
            "opp_lethal_probability_two_turns": round(
                lethal.get("probability_two_turns", 0.0), 4),
            "expected_opp_damage_two_turns": round(
                lethal.get("expected_damage_two_turns", 0.0), 3),
            "opp_lethal_probability_horizon": round(
                horizon_prob, 4),
            "expected_opp_damage_horizon": round(
                lethal.get("expected_damage_horizon", 0.0), 3),
            "opp_lethal_curve": lethal.get("curve") or [],
            "opp_lethal_window_offset":
                lethal.get("lethal_window_offset"),
            "opp_lethal": lethal,
            "opp_next_pp": opp_next_pp}


def strategic_potential(env, player, opp_prior_cards=None) -> float:
    """戰略勢能 Φ∈[-1,1]（threat_assessment 的 phi）。"""
    return threat_assessment(env, player, opp_prior_cards)["phi"]


def strategic_bonus(phi_before, phi_after) -> float:
    """動作戰略獎勵 = cap × clamp(Φ後-Φ前)；壞值歸零不捏造。"""
    if isinstance(phi_before, bool) or isinstance(phi_after, bool):
        return 0.0
    before = _num(phi_before, None) if isinstance(
        phi_before, Real) else None
    after = _num(phi_after, None) if isinstance(
        phi_after, Real) else None
    if before is None or after is None:
        return 0.0
    return OPP_MODEL_BONUS_CAP * _clamp(after - before)
