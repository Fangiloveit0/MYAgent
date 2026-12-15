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
from numbers import Integral, Real

OPP_MODEL_BONUS_CAP = 0.08

# Φ 分量權重（合計夾 [-1, 1]）
_W_AOE_RISK = 0.30
_W_REMOVAL_RISK = 0.15
_W_PRESSURE = 0.25
_W_LETHAL_RISK = 0.45
_W_ANSWER = 0.20
_W_HEAL_DISCOUNT = 0.10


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


def classify_card(card) -> dict:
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
    try:
        _sig = tuple(
            (str(c.get("name") or c.get("id") or "?"),
             _num(c.get("cost")), str(c.get("id") or ""))
            if isinstance(c, dict) else ("?", 0.0, "")
            for c in deck_cards)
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


def threat_assessment(env, player, opp_prior_cards=None) -> dict:
    """對手威脅評估分解（公開資訊+牌型先驗，見模組 docstring）。

    回傳各分量與 phi（戰略勢能 [-1,1]）。先驗缺失時機率
    項為 0 明示（prior_known=False），不捏造。
    """
    empty = {"phi": 0.0, "prior_known": False, "aoe_prob": 0.0,
             "removal_prob": 0.0, "heal_expected": 0.0,
             "face_expected": 0.0, "lethal_risk": 0.0,
             "pressure": 0.0, "answer_score": 0.0,
             "aoe_risk": 0.0, "removal_risk": 0.0}
    if env is None or not _valid_side(player):
        return empty
    opp = 1 - player
    my = _board_stats(env, player)
    op = _board_stats(env, opp)
    my_hp = max(0.0, _scalar(getattr(env, "hp", None), player, 20.0))
    opp_hp = max(1.0, _scalar(getattr(env, "hp", None), opp, 20.0))
    opp_next_pp = min(10.0, _scalar(
        getattr(env, "max_pp", None), opp) + 1.0)
    opp_ep = _scalar(getattr(env, "ep", None), opp) \
        + _scalar(getattr(env, "sep", None), opp)
    answers = _hand_answers(env, player)

    profile = threat_profile(opp_prior_cards)
    prior_known = any(profile[k] for k in profile)
    seen = _seen_counts(env, opp) if prior_known else Counter()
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

    # 斬殺窗口：對手下回合預估打臉 vs 我方血量+守護+回復
    opp_face = op["atk"] + face_expected \
        + (2.0 if opp_ep > 0 and op["count"] > 0 else 0.0)
    mitigation = answers["heal"] + 3.0 * my["wards"]
    lethal_risk = _clamp(
        (opp_face - mitigation) / max(1.0, my_hp), 0.0, 1.0) \
        if my_hp > 0 else 1.0
    # 血量健康時斬殺風險非線性壓低（只在逼近斬殺線才痛）
    lethal_risk = lethal_risk ** 2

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

    heal_discount = _clamp(heal_expected / 10.0, 0.0, 1.0) \
        * pressure_raw

    phi = (_W_PRESSURE * pressure
           + _W_ANSWER * _clamp(answer_score)
           - _W_AOE_RISK * aoe_risk
           - _W_REMOVAL_RISK * removal_risk
           - _W_LETHAL_RISK * lethal_risk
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
