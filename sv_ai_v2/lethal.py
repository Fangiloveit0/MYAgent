# -*- coding: utf-8 -*-
"""線LE255 算斬殺（Nai 2026-12-15 明示模型要有算斬殺能力）。

兩層：
1. lethal_estimate：解析估計本回合可打出的主戰者傷害上限
   （場上可攻總傷×剩餘攻擊次數＋疾馳手牌＋直傷法術/入場曲
   ＋進化/超進化增傷＋策動直傷，PP 與場上格數約束，
   守護阻擋需先解、無視守護穿透）。屬上限估計：觸發連鎖、
   隨機、抽牌後新牌不計，故只作閘門與編碼特徵，不單獨
   宣稱斬殺成立。
2. find_lethal_line：在 clone 上以 sim 實際 step 做有界 DFS，
   找到一條本回合致死敵主戰者的合法動作序列才回傳；
   找不到回 None（預算內未證明，不宣稱不存在）。

推演/Alt+S 有斬殺線時優先選線首動作；訓練以 pi 一熱教
斬殺首招，實際把握/錯過另給獎勵調整（reward_system）。
契約 ACTION246/GLOBAL32/ITEM24 不擴：編碼用 board 從者列
閒置維 16/17（護符列 16 為護符旗標，以列型態 dim3 區分）。
"""
from functools import lru_cache

END_TURN_ACTION = 158
EXTRA_PP_ACTION = 157


def _is_second(env, p) -> bool:
    """後攻判定依 first_player，不寫死座位 1：訓練/bench
    first_player=0 時等同 p==1（逐字等價）；live 我方後攻
    first_player=1、我方座位 0，寫死 p==1 會把 +PP/進化
    時機全判反（sim mask 已依 first_player，估計層跟上）。"""
    return p != (getattr(env, "first_player", 0) or 0)


def _int(v, default=0):
    try:
        if isinstance(v, bool):
            return default
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return default


def _keywords(card):
    kw = list((card or {}).get("keywords") or [])
    for k in ((card or {}).get("effects_v2") or {}).get(
            "keywords") or []:
        if k not in kw:
            kw.append(k)
    return kw


# 線LS255：branch 直傷/增益掃描快取。branches 定義唯讀
# 共享（clone 不複製），結果只取決於 branches+triggers；
# encode 每決策 lethal_estimate 兩次逐手牌重掃。鍵保存
# branches 參照防 id 重用，容量封頂。
_BRANCH_SCAN_CACHE = {}


def _branch_scan(branches, triggers, kind):
    if not branches:
        return 0
    _key = (id(branches), tuple(sorted(triggers)), kind)
    _hit = _BRANCH_SCAN_CACHE.get(_key)
    if _hit is not None and _hit[0] is branches:
        return _hit[1]
    _fn = _branch_face_damage_raw if kind == "face" \
        else _branch_buff_atk_raw
    _val = _fn(branches, triggers)
    if len(_BRANCH_SCAN_CACHE) >= 8192:
        _BRANCH_SCAN_CACHE.clear()
    _BRANCH_SCAN_CACHE[_key] = (branches, _val)
    return _val


def _branch_face_damage(branches, triggers):
    return _branch_scan(branches, triggers, "face")


def _branch_face_damage_raw(branches, triggers):
    """分支直傷主戰者合計（dmg_face 敵/雙方/最低血；
    choose 群組只計最大選項，避免高估互斥選項）。"""
    total = 0
    groups = {}
    for br in branches or []:
        if br.get("trigger") not in triggers:
            continue
        dmg = 0
        for a in br.get("actions") or []:
            if a.get("action_type") != "dmg_face":
                continue
            tgt = a.get("target") or "opp_leader"
            if tgt in ("opp_leader", "both_leaders",
                       "lowest_hp_leaders", "enemy_leader"):
                # value_source 動態值不臆測，只計固定 value
                if not a.get("value_source"):
                    dmg += max(0, _int(a.get("value", 0)))
        g = _int(br.get("choose_group", 0))
        if g > 0:
            groups[g] = max(groups.get(g, 0), dmg)
        else:
            total += dmg
    return total + sum(groups.values())


def _branch_buff_atk(branches, triggers):
    return _branch_scan(branches, triggers, "buff")


def _branch_buff_atk_raw(branches, triggers):
    """增益我方從者攻擊合計（buff_ally/buff_all_ally/
    buff_self 的 value；choose 群組取最大）。"""
    total = 0
    groups = {}
    for br in branches or []:
        if br.get("trigger") not in triggers:
            continue
        buff = 0
        for a in br.get("actions") or []:
            if a.get("action_type") in (
                    "buff_ally", "buff_all_ally", "buff_self",
                    "buff"):
                if not a.get("value_source"):
                    buff += max(0, _int(a.get("value", 0)))
        g = _int(br.get("choose_group", 0))
        if g > 0:
            groups[g] = max(groups.get(g, 0), buff)
        else:
            total += buff
    return total + sum(groups.values())


def _ward_blockers(env, opp):
    """擋打臉的守護（與 legal mask 一致：不能被攻擊/威壓/
    潛伏的守護不擋）。回傳 hp 清單。"""
    out = []
    for f in env.boards[opp][:5]:
        if getattr(f, "ward", False) and f.hp > 0 and not (
                getattr(f, "cannot_be_attacked", False)
                or getattr(f, "intimidate", False)
                or getattr(f, "ambush", False)):
            out.append(max(1, _int(f.hp, 1)))
    return out


def _max_face_after_wards(attacks, direct, wards, fast=False):
    """attacks=[(atk, ignore_ward, can_face, bane)] 攻擊實例；
    direct=可自由分配的直傷池（打臉或解守護，上限估計）。
    回傳守護全解後可打臉總傷上限；守護解不掉時非無視
    攻擊全被擋，只剩無視守護＋直傷。"""
    ignore_face = sum(a for a, ig, cf, _b in attacks
                      if ig and cf)
    if not wards:
        return ignore_face + sum(
            a for a, ig, cf, _b in attacks if not ig and cf) \
            + direct
    # 可用來解守護的攻擊實例（含突進 can_face=False 者）
    usable = [(a, cf, b) for a, ig, cf, b in attacks if not ig]
    face_pool = sum(a for a, cf, _b in usable if cf)

    if fast:
        # 貪婪：守護逐隻以最小足夠攻擊解，餘額以直傷補；
        # 編碼熱路徑用，精確性由 find_lethal_line 把關。
        pool = sorted(usable, key=lambda x: (x[1], x[0]))
        # 先用不能打臉者（突進）解守護，不浪費打臉傷
        lost = 0
        direct_left = direct
        for hp in sorted(wards, reverse=True):
            need = hp
            while need > 0:
                cand = [x for x in pool
                        if x[2] or x[0] >= need]
                pick = (min(cand, key=lambda x: (x[1], x[0]))
                        if cand else
                        (max(pool, key=lambda x: x[0])
                         if pool else None))
                if pick is None:
                    if direct_left >= need:
                        direct_left -= need
                        need = 0
                        break
                    return ignore_face + direct
                pool.remove(pick)
                if pick[1]:
                    lost += pick[0]
                need = 0 if pick[2] else need - pick[0]
        return ignore_face + max(0, face_pool - lost) \
            + direct_left

    # 精確 DP（保留打臉傷以回傳值加總）
    atk_list = tuple(sorted(usable, reverse=True))
    ward0 = tuple(sorted(wards, reverse=True))

    @lru_cache(maxsize=None)
    def solve(i, ward_state, direct_left):
        """回傳自 i 起、守護狀態 ward_state、直傷剩
        direct_left 時，可取得的最大打臉傷（守護全解才
        計非無視攻擊；解不掉回 -inf 哨兵）。"""
        if all(h <= 0 for h in ward_state):
            return sum(a for a, cf, _b in atk_list[i:]
                       if cf) + direct_left
        if i >= len(atk_list):
            need = sum(h for h in ward_state if h > 0)
            return (direct_left - need
                    if direct_left >= need else -10 ** 9)
        a, cf, bane = atk_list[i]
        # 保留此攻擊打臉（守護由其他攻擊/直傷解）
        best = -10 ** 9
        sub = solve(i + 1, ward_state, direct_left)
        if sub > -10 ** 8:
            best = max(best, (a if cf else 0) + sub)
        # 以此攻擊打守護（逐隻，相同剩血去重）
        seen = set()
        for j, h in enumerate(ward_state):
            if h <= 0 or h in seen:
                continue
            seen.add(h)
            nh = 0 if bane else h - a
            new_state = tuple(sorted(
                (ward_state[:j] + (nh,) + ward_state[j + 1:]),
                reverse=True))
            sub = solve(i + 1, new_state, direct_left)
            best = max(best, sub)
        # 以直傷補守護（整池分配給單隻的各種額度）
        for j, h in enumerate(ward_state):
            if h <= 0 or direct_left <= 0:
                continue
            spend = min(h, direct_left)
            new_state = tuple(sorted(
                (ward_state[:j] + (h - spend,)
                 + ward_state[j + 1:]), reverse=True))
            sub = solve(i, new_state, direct_left - spend)
            best = max(best, sub)
            break
        return best

    result = solve(0, ward0, direct)
    if result <= -10 ** 8:
        return ignore_face + direct
    return ignore_face + result


def lethal_estimate(env, side=None, fast=False,
                    assume_turn=False):
    """本回合斬殺傷害上限估計。

    side 預設 env.active；assume_turn=True 時以「該方回合
    開始」估威脅（場上全可打臉、PP=max+1、手牌不計——
    敵手牌未知不臆測），供編碼敵方斬殺威脅特徵。
    回傳 dict：potential/opp_hp/gap/ratio/is_lethal(估計)/
    board_damage/hand_damage/evo_bonus/ward_hp/pp_budget。
    """
    p = env.active if side is None else side
    opp = 1 - p
    opp_hp = max(0, _int(env.hp[opp], 0))
    attacks = []       # (atk, ignore_ward, can_face, bane)
    board_damage = 0
    evo_candidates = []  # (remaining_attacks, sevo_face, evolved)
    for f in env.boards[p][:5]:
        if f.hp <= 0 or getattr(f, "cannot_attack", False):
            continue
        if assume_turn:
            remaining = max(1, _int(
                getattr(f, "attack_count", 1), 1))
            can_face = True
            can_attack = True
        else:
            remaining = max(0, _int(
                getattr(f, "attack_count", 1), 1)
                - _int(getattr(f, "attacks_used", 0)))
            can_face = bool(getattr(f, "can_face", False))
            can_attack = bool(getattr(f, "can_attack", False))
        if not can_attack or remaining <= 0:
            continue
        atk = max(0, _int(f.atk))
        ignore = bool(getattr(f, "ignore_ward", False))
        bane = bool(getattr(f, "bane", False))
        for _ in range(remaining):
            attacks.append((atk, ignore, can_face, bane))
        if can_face:
            board_damage += atk * remaining
        # 進化收益候選不限可打臉者：本回合進場者進化得
        # 突進解守護、進化時直傷/增益皆入斬殺估計；
        # 已攻擊完者 remaining=0，進化只剩效果直傷。
        if not getattr(f, "evolved", False) and not \
                getattr(f, "cannot_evolve", False):
            _br = (getattr(f, "card_data", {}) or {}).get(
                "effects_v2", {}).get("branches") or []
            _sevo_br = any(b.get("trigger") == "super_evolve"
                           for b in _br)
            evo_candidates.append((
                remaining if not getattr(
                    f, "cannot_attack", False) else 0,
                0 if _sevo_br else max(0, _int(
                    getattr(f, "sevo_face", 0))),
                bool(can_face),
                _branch_face_damage(_br, ("evolve",)),
                _branch_face_damage(_br, ("super_evolve",)),
                _branch_buff_atk(_br, ("evolve",)),
                _branch_buff_atk(_br, ("super_evolve",))))

    if assume_turn:
        pp_budget = min(10, _int(env.max_pp[p]) + 1)
        hand_items = []
    else:
        pp_budget = max(0, _int(env.cur_pp[p]))
        # 額外 PP（後攻）：mask 157 合法條件同 sim
        if _is_second(env, p) and ((env.turn <= 5
                        and not env.extra_pp_used[0])
                       or (env.turn >= 6
                           and not env.extra_pp_used[1])):
            pp_budget += 1
        hand_items = list(env.hands[p][:9])

    occupied = len(env.boards[p][:5]) + len(
        getattr(env, "amulet_entities", [[], []])[p])
    free_slots = max(0, 5 - occupied)

    # 手牌選項：(cost, direct, attack_instance或None, buff,
    #            space, evo_candidate或None, name)
    options = []
    for card in hand_items:
        if not isinstance(card, dict) or card.get("unusable"):
            continue
        branches = (card.get("effects_v2") or {}).get(
            "branches") or []
        kw = _keywords(card)
        ctype = str(card.get("type", ""))
        is_follower = ctype in ("1", "follower", "從者")
        try:
            cost = env._effective_cost(card) \
                if p == env.active else max(
                    0, _int(card.get("cost", 0))
                    - _int(card.get("cost_reduction", 0)))
        except Exception:
            cost = max(0, _int(card.get("cost", 0)))
        # 爆能段：總付取爆能值、直傷含爆能段（上限估計，
        # 以 PP 足付爆能段為前提的變體另列）
        variants = [(cost, ("fanfare",))]
        for br in branches:
            if br.get("trigger") == "fanfare" and \
                    br.get("condition_type") == "enhance":
                tier = _int(br.get("condition_threshold", 0))
                if tier > cost:
                    variants.append((tier, ("fanfare",)))
        for vcost, triggers in variants:
            direct = _branch_face_damage(branches, triggers)
            buff = _branch_buff_atk(branches, triggers)
            if not branches:
                eff = card.get("effects") or {}
                direct += max(0, _int(eff.get("dmg_face", 0)))
                buff += max(0, _int(eff.get("buff_atk", 0)))
            attack = None
            space = 0
            evo_cand = None
            if is_follower:
                space = 1
                atk = max(0, _int(card.get("atk", 0)))
                if "storm" in kw:
                    attack = (atk, "ignore_ward" in kw, True,
                              "bane" in kw)
                    _sevo_br = any(
                        b.get("trigger") == "super_evolve"
                        for b in branches)
                    evo_cand = (
                        1, 0 if _sevo_br else max(0, _int(
                            (card.get("effects") or {}).get(
                                "sevo_face", 0))), True,
                        _branch_face_damage(branches, ("evolve",)),
                        _branch_face_damage(
                            branches, ("super_evolve",)),
                        _branch_buff_atk(branches, ("evolve",)),
                        _branch_buff_atk(
                            branches, ("super_evolve",)))
                elif "rush" in kw:
                    # 突進進場不可打臉，但可解守護
                    attack = (atk, "ignore_ward" in kw, False,
                              "bane" in kw)
            if direct or buff or attack:
                options.append((vcost, direct, attack, buff,
                                space, evo_cand,
                                str(card.get("name", ""))))

    # 策動直傷（場上護符/從者 act 分支，費用計入 PP）
    engage_options = []
    if not assume_turn:
        try:
            ents = env._board_entities(p)
        except Exception:
            ents = []
        for kind, obj in ents[:5]:
            card = obj.card_data if kind == "follower" \
                else obj.get("card") or {}
            if kind == "follower" and (
                    obj.hp <= 0
                    or getattr(obj, "silenced", False)
                    or getattr(obj, "acted_this_turn", False)):
                continue
            if kind != "follower" and obj.get(
                    "acted_this_turn"):
                continue
            branches = (card.get("effects_v2") or {}).get(
                "branches") or []
            direct = _branch_face_damage(branches, ("act",))
            buff = _branch_buff_atk(branches, ("act",))
            if not direct and not buff:
                continue
            try:
                info = env._engage_info(card)
                acost = info[0] if info else 0
            except Exception:
                acost = 0
            engage_options.append(
                (acost, direct, None, buff, 0, None,
                 str(card.get("name", ""))))

    # 進化/超進化增傷（每回合合計 1 次；回合門檻同 mask）
    evo_bonus_base = 0
    _second = _is_second(env, p)
    can_evo = env.turn >= (4 if _second else 5)
    can_sevo = env.turn >= (6 if _second else 7)
    if assume_turn:
        # 下回合門檻以 turn+1 近似（威脅估計）
        can_evo = can_evo or env.turn >= 3
        can_sevo = can_sevo or env.turn >= 5
    evo_available = not getattr(
        env, "evolved_this_turn", [False, False])[p] and (
        (can_evo and _int(env.ep[p]) > 0)
        or (can_sevo and _int(env.sep[p]) > 0))

    def _evo_bonus(cands):
        if not evo_available or not cands:
            return 0
        best = 0
        for cand in cands:
            remaining, sevo_face = cand[0], cand[1]
            can_face = cand[2] if len(cand) > 2 else True
            evo_direct = cand[3] if len(cand) > 3 else 0
            sevo_direct = cand[4] if len(cand) > 4 else 0
            evo_buff = cand[5] if len(cand) > 5 else 0
            sevo_buff = cand[6] if len(cand) > 6 else 0
            face_rem = remaining if can_face else 0
            if can_evo and _int(env.ep[p]) > 0:
                best = max(best, evo_direct
                           + (2 + evo_buff) * face_rem
                           if face_rem else evo_direct)
            if can_sevo and _int(env.sep[p]) > 0:
                # 超進化同時觸發進化時，兩段直傷/增益疊加
                buff = evo_buff + sevo_buff
                best = max(
                    best, evo_direct + sevo_direct + sevo_face
                    + ((3 + buff) * face_rem if face_rem else 0))
        return best

    wards = _ward_blockers(env, opp)
    all_options = options + engage_options

    def _potential(chosen):
        atk_list = list(attacks)
        direct = 0
        buff = 0
        cands = list(evo_candidates)
        for _c, d, attack, b, _s, evo_cand, _n in chosen:
            direct += d
            buff += b
            if attack is not None:
                atk_list.append(attack)
            if evo_cand is not None:
                cands.append(evo_cand)
        # buff 需有可打臉攻擊者承載才計（上限：加到最大
        # 攻擊實例，守護未解時可能被擋，DP 以直傷近似
        # 會高估——改併入該攻擊實例 atk）
        if buff and atk_list:
            idx = max(range(len(atk_list)),
                      key=lambda i: atk_list[i][0]
                      if atk_list[i][2] else -1)
            if atk_list[idx][2]:
                a, ig, cf, bn = atk_list[idx]
                atk_list[idx] = (a + buff, ig, cf, bn)
                buff = 0
        direct += buff if atk_list else 0
        face = _max_face_after_wards(
            atk_list, direct, wards, fast=fast)
        return face + _evo_bonus(cands)

    if fast:
        # 貪婪依傷害/費用取捨（編碼熱路徑）
        def _score(o):
            dmg = o[1] + o[3] + (o[2][0] if o[2] and o[2][2]
                                  else 0)
            return dmg / (1.0 + o[0])
        chosen, pp_left, slots = [], pp_budget, free_slots
        seen_names = set()
        for o in sorted(all_options, key=_score, reverse=True):
            # 同卡爆能變體只取一（以名稱近似，同名多張
            # 在 fast 路徑可能少計，精確路徑逐張枚舉）
            if o[0] <= pp_left and o[4] <= slots:
                chosen.append(o)
                pp_left -= o[0]
                slots -= o[4]
        potential = _potential(chosen)
        hand_damage = max(0, potential - board_damage
                          - _evo_bonus(evo_candidates))
    else:
        # 子集枚舉（手牌<=9＋策動<=5，變體互斥以索引
        # 分組：同手牌位置變體只取一——options 未帶位置，
        # 以名稱+費用組近似不精確，改在建構時已逐卡變體
        # 相鄰，枚舉時以 chosen 名稱計數上限=手牌同名張數）
        from collections import Counter
        name_cap = Counter(str(c.get("name", ""))
                           for c in hand_items
                           if isinstance(c, dict))
        best = _potential([])
        best_chosen = []
        n = len(all_options)
        # 選項過多時（>16）退貪婪，防指數爆炸
        if n > 16:
            return lethal_estimate(env, side=p, fast=True,
                                   assume_turn=assume_turn)
        for mask_bits in range(1 << n):
            chosen = [all_options[i] for i in range(n)
                      if mask_bits >> i & 1]
            if sum(o[0] for o in chosen) > pp_budget:
                continue
            if sum(o[4] for o in chosen) > free_slots:
                continue
            counts = Counter(o[6] for o in chosen)
            if any(counts[name] > max(1, name_cap.get(name, 1))
                   for name in counts):
                continue
            pot = _potential(chosen)
            if pot > best:
                best, best_chosen = pot, chosen
        potential = best
        hand_damage = max(0, potential - board_damage
                          - _evo_bonus(evo_candidates))

    gap = opp_hp - potential
    return {
        "potential": int(potential),
        "opp_hp": int(opp_hp),
        "gap": int(gap),
        "ratio": (min(1.0, potential / opp_hp)
                  if opp_hp > 0 else 1.0),
        "is_lethal_estimate": bool(potential >= opp_hp > 0),
        "board_damage": int(board_damage),
        "hand_damage": int(hand_damage),
        "evo_bonus": int(_evo_bonus(evo_candidates)),
        "ward_hp": list(wards),
        "pp_budget": int(pp_budget),
    }


def _action_priority(env, action, side):
    """DFS 動作排序：打臉＞直傷/疾馳出牌＞進化超進化＞
    策動＞解守護＞其他出牌＞額外PP＞融合；結束回合排除。"""
    if 127 <= action <= 156:
        return 0 if (action - 127) % 6 == 0 else 5
    if action < 117:
        idx = action // 13
        hand = env.hands[side]
        if idx < len(hand):
            card = hand[idx]
            kw = _keywords(card)
            branches = (card.get("effects_v2") or {}).get(
                "branches") or []
            if "storm" in kw or _branch_face_damage(
                    branches, ("fanfare",)) > 0 or max(
                    0, _int((card.get("effects") or {}).get(
                        "dmg_face", 0))) > 0:
                return 1
            if "rush" in kw or _branch_buff_atk(
                    branches, ("fanfare",)) > 0:
                return 2
        return 6
    if 117 <= action <= 126:
        return 3
    if 160 <= action <= 164:
        return 4
    if action == EXTRA_PP_ACTION:
        return 7
    return 8  # 融合等


def _state_signature(env, side):
    def board_sig(s):
        return tuple(
            (f.name, f.atk, f.hp, bool(f.can_face),
             bool(f.can_attack),
             _int(getattr(f, "attacks_used", 0)),
             bool(getattr(f, "evolved", False)),
             bool(getattr(f, "ward", False)))
            for f in env.boards[s][:5])
    return (
        env.active, tuple(env.hp), tuple(env.cur_pp),
        tuple(env.ep), tuple(env.sep),
        board_sig(0), board_sig(1),
        tuple(str(c.get("name", "")) for c in env.hands[side]),
        len(getattr(env, "amulet_entities", [[], []])[side]),
        tuple(bool(e.get("acted_this_turn"))
              for e in getattr(
                  env, "amulet_entities", [[], []])[side]),
    )


def find_lethal_line(env, side=None, max_depth=14,
                     node_budget=150):
    """有界 DFS 找本回合斬殺線（clone 實際 step 驗證）。

    回傳動作 list（首招即應優先選的斬殺動作）或 None
    （預算/深度內未找到，不宣稱不存在）。只搜 side 回合
    內動作，結束回合不入線；隨機效果以 clone rng 的
    determinized 結果為準（與搜尋慣例一致）。
    """
    p = env.active if side is None else side
    if env.done or env.active != p or env.hp[1 - p] <= 0:
        return None
    budget = [max(1, _int(node_budget, 600))]
    visited = {}

    def dfs(state, depth_left):
        if state.done:
            return [] if state.winner == p else None
        if depth_left <= 0 or state.active != p:
            return None
        if budget[0] <= 0:
            return None
        sig = _state_signature(state, p)
        if visited.get(sig, -1) >= depth_left:
            return None
        visited[sig] = depth_left
        mask = state.get_legal_mask()
        # 剪枝（熱路徑）：只搜可能推進斬殺的動作——打臉/
        # 解守護/超進化追擊、疾馳突進直傷增益抽牌召喚
        # 出牌、可打臉者進化超進化、策動、額外PP；
        # 融合與無關出牌/貿易不入線（觸發型斬殺可能
        # 漏檢，屬預算取捨，估計閘門仍提示機會）。
        actions = []
        # 線MA255：只迭代合法動作（原逐格 range(246) +
        # numpy 純量索引，DFS 每節點付全表成本）；合法
        # 索引升序與原掃描同序，動作集合/排序逐值相同。
        try:
            _legal = [a for a, v in enumerate(mask.tolist())
                      if v > 0]
        except AttributeError:
            _legal = [a for a, v in enumerate(mask) if v > 0]
        for a in _legal:
            if a in (END_TURN_ACTION, 159):
                continue
            if a >= 165:
                continue
            if 127 <= a <= 156:
                rel = a - 127
                ai, ti = rel // 6, rel % 6
                if ti == 0:
                    actions.append(a)
                else:
                    board = state.boards[p]
                    opp_board = state.boards[1 - p]
                    if ai < len(board) and ti - 1 < len(opp_board) and (
                            getattr(opp_board[ti - 1], "ward",
                                    False)
                            or getattr(board[ai],
                                       "super_evolved", False)):
                        actions.append(a)
                continue
            if 117 <= a <= 126:
                idx = a - 117 if a <= 121 else a - 122
                board = state.boards[p]
                if idx < len(board) and (
                        getattr(board[idx], "can_face", False)
                        or getattr(board[idx], "can_attack",
                                   False)):
                    actions.append(a)
                continue
            if a < 117:
                idx = a // 13
                hand = state.hands[p]
                if idx >= len(hand):
                    continue
                card = hand[idx]
                kw = _keywords(card)
                branches = (card.get("effects_v2") or {}).get(
                    "branches") or []
                relevant = bool(
                    {"storm", "rush"} & set(kw)
                    or _branch_face_damage(
                        branches, ("fanfare",)) > 0
                    or _branch_buff_atk(
                        branches, ("fanfare",)) > 0
                    or max(0, _int((card.get("effects") or {})
                                   .get("dmg_face", 0))) > 0
                    or any(act.get("action_type") in (
                        "draw", "summon_follower",
                        "gain_keyword", "destroy_opp_follower",
                        "destroy_follower", "banish_follower")
                        for br in branches
                        if br.get("trigger") == "fanfare"
                        for act in br.get("actions") or []))
                if relevant:
                    actions.append(a)
                continue
            actions.append(a)  # 策動/額外PP
        actions.sort(key=lambda a: (
            _action_priority(state, a, p), a))
        for action in actions:
            if budget[0] <= 0:
                return None
            budget[0] -= 1
            child = state.clone()
            if not child.step(action):
                continue
            if child.done and child.winner == p:
                return [action]
            if child.done or child.active != p:
                continue
            # 剪枝：敵血未降且場攻潛力明顯不足時仍可能
            # 靠抽牌/觸發，僅以深度與預算控管，不硬剪。
            rest = dfs(child, depth_left - 1)
            if rest is not None:
                return [action] + rest
        return None

    return dfs(env.clone(), max(1, _int(max_depth, 14)))


def maybe_lethal_line(env, side=None, node_budget=150,
                      max_depth=14, slack=2):
    """估計閘門＋精確搜尋：potential 距敵血 slack 內
    （觸發/抽牌可能補足）才跑 DFS，省熱路徑成本。
    slack 預設 2：沙盒批次每步呼叫，過寬閘門使 DFS
    拖慢吞吐（實測中盤局面 24ms/次）。"""
    p = env.active if side is None else side
    if env.done or env.active != p:
        return None
    est = lethal_estimate(env, side=p)
    if est["potential"] < est["opp_hp"] - max(0, slack):
        return None
    return find_lethal_line(env, side=p, max_depth=max_depth,
                            node_budget=node_budget)


# --- 進化收益評估（Nai 2026-12-16 截圖攻擊完才超進化）---
# 進化點稀缺（2EP+2SEP）：收益以本回合可兌現者計——
# 即時直傷＋增攻×剩餘打臉次數（斬殺線口徑）、突進交換、
# 效果（解場/抽牌/回復/守護）。攻擊完才進化且無效果者
# 收益為零（只剩身材），屬浪費：masking＋獎勵扣分，
# 教模型進化要在攻擊前、或留給有效果/可突進者。

def _board_value(env, side):
    return sum(max(0, _int(f.atk)) + max(0, _int(f.hp))
               for f in env.boards[side][:5] if f.hp > 0)


def _evo_face_gain_analytic(env, p, idx, super_evo):
    board = env.boards[p]
    if idx >= len(board):
        return 0
    f = board[idx]
    if f.hp <= 0 or getattr(f, "evolved", False) or \
            getattr(f, "cannot_evolve", False):
        return 0
    branches = (getattr(f, "card_data", {}) or {}).get(
        "effects_v2", {}).get("branches") or []
    direct = _branch_face_damage(branches, ("evolve",))
    buff = _branch_buff_atk(branches, ("evolve",))
    if super_evo:
        direct += _branch_face_damage(
            branches, ("super_evolve",))
        buff += _branch_buff_atk(branches, ("super_evolve",))
        if not any(b.get("trigger") == "super_evolve"
                   for b in branches):
            direct += max(0, _int(getattr(f, "sevo_face", 0)))
    remaining = max(0, _int(getattr(f, "attack_count", 1), 1)
                    - _int(getattr(f, "attacks_used", 0)))
    if getattr(f, "can_face", False) and not getattr(
            f, "cannot_attack", False):
        direct += ((3 if super_evo else 2) + buff) * remaining
    return direct


def evolution_assessment(env, action, side=None):
    """評估單一進化/超進化動作收益（clone 實際結算）。

    回傳 dict 或 None（非進化動作/非法）。face_gain 為
    斬殺口徑收益（即時直傷＋增攻×剩餘打臉），
    opportunity_loss 為與本回合最佳進化目標的 face_gain
    差，wasteful 為攻擊完/不能攻且無任何效果收益，
    adjust 併入訓練 lethal_adjust（夾 [-0.10, +0.06]）。
    """
    try:
        action = int(action)
    except (TypeError, ValueError):
        return None
    if not 117 <= action <= 126:
        return None
    p = env.active if side is None else side
    opp = 1 - p
    super_evo = action >= 122
    idx = action - 122 if super_evo else action - 117
    board = env.boards[p]
    if idx >= len(board) or env.done or env.active != p:
        return None
    f = board[idx]
    atk_before, hp_before = _int(f.atk), _int(f.hp)
    can_attack_before = bool(getattr(f, "can_attack", False))
    ward_before = bool(getattr(f, "ward", False))
    attacks_used = _int(getattr(f, "attacks_used", 0))
    opp_hp_before = _int(env.hp[opp])
    own_hp_before = _int(env.hp[p])
    hand_before = len(env.hands[p])
    own_board_before = _board_value(env, p)
    opp_board_before = _board_value(env, opp)
    try:
        potential_before = lethal_estimate(
            env, side=p, fast=True)["potential"]
    except Exception:
        potential_before = 0
    child = env.clone()
    if not child.step(action):
        return None
    immediate = max(0, opp_hp_before - _int(child.hp[opp]))
    # 進化後目標（同格優先，離場/變身則找同名已進化者）
    target = None
    cboard = child.boards[p]
    if idx < len(cboard) and cboard[idx].name == f.name:
        target = cboard[idx]
    else:
        for g in cboard[:5]:
            if g.name == f.name and getattr(g, "evolved", False):
                target = g
                break
    atk_gain = hp_gain = remaining = 0
    can_face_after = can_attack_after = False
    ward_gain = False
    if target is not None and target.hp > 0:
        atk_gain = max(0, _int(target.atk) - atk_before)
        hp_gain = max(0, _int(target.hp) - hp_before)
        can_attack_after = bool(
            getattr(target, "can_attack", False)) and not \
            getattr(target, "cannot_attack", False)
        can_face_after = bool(getattr(target, "can_face", False))
        if can_attack_after:
            remaining = max(
                0, _int(getattr(target, "attack_count", 1), 1)
                - _int(getattr(target, "attacks_used", 0)))
        ward_gain = bool(getattr(target, "ward", False)) \
            and not ward_before
    face_gain = immediate + (
        atk_gain * remaining if can_face_after else 0)
    trade_gain = atk_gain * remaining if can_attack_after else 0
    opp_board_removed = max(
        0, opp_board_before - _board_value(child, opp))
    own_beyond_stat = max(
        0, (_board_value(child, p) - own_board_before)
        - (atk_gain + hp_gain))
    hand_gain = max(0, len(child.hands[p]) - hand_before)
    heal_gain = max(0, _int(child.hp[p]) - own_hp_before)
    rush_gain = bool(remaining > 0 and not can_attack_before)
    has_effect = bool(
        immediate or opp_board_removed or own_beyond_stat
        or hand_gain or heal_gain or ward_gain or rush_gain)
    wasteful = bool(remaining <= 0 and not has_effect
                    and not ward_before)
    best_alt = 0
    for j in range(len(board)):
        for sup in (False, True):
            if sup and _int(env.sep[p]) <= 0:
                continue
            if not sup and _int(env.ep[p]) <= 0:
                continue
            best_alt = max(best_alt, _evo_face_gain_analytic(
                env, p, j, sup))
    opportunity_loss = max(0, best_alt - face_gain)
    closes_lethal = False
    if child.done and child.winner == p:
        closes_lethal = True
    elif opp_hp_before > 0:
        try:
            after_pot = lethal_estimate(
                child, side=p, fast=True)["potential"] \
                if child.active == p and not child.done else 0
        except Exception:
            after_pot = 0
        closes_lethal = bool(
            immediate + after_pot >= opp_hp_before)
    if wasteful:
        adjust = -0.08 if super_evo else -0.06
    else:
        adjust = min(0.04, 0.01 * face_gain)
        if closes_lethal:
            adjust += 0.02
        if trade_gain >= 4 and not face_gain:
            adjust += 0.01
        if opportunity_loss >= 3 and not face_gain:
            adjust -= 0.02
    adjust = max(-0.10, min(0.06, adjust))
    return {
        "action": action, "super_evo": super_evo,
        "index": idx, "name": str(f.name),
        "immediate_face": int(immediate),
        "atk_gain": int(atk_gain), "hp_gain": int(hp_gain),
        "remaining_attacks": int(remaining),
        "can_face_after": bool(can_face_after),
        "face_gain": int(face_gain),
        "trade_gain": int(trade_gain),
        "effect_value": int(opp_board_removed
                            + own_beyond_stat + hand_gain
                            + heal_gain),
        "attacks_used_before": int(attacks_used),
        "opportunity_loss": int(opportunity_loss),
        "closes_lethal": bool(closes_lethal),
        "wasteful": wasteful, "adjust": round(adjust, 6),
    }


def wasteful_evolution_actions(env, side, legal_mask):
    """浪費進化動作清單（masking 對象，熱路徑廉價預篩）。

    只篩攻擊次數已用完（或不能攻擊）、無守護防守價值、
    且進化/超進化分支無任何動作、無 sevo 直傷者——
    此類進化確定零收益，不需 clone；有效果分支者交
    evolution_assessment 獎勵判讀，不硬遮（效果可能
    依局面有價值）。"""
    out = []
    try:
        board = env.boards[side]
    except Exception:
        return out
    for action in range(117, 127):
        try:
            if legal_mask[action] <= 0:
                continue
        except Exception:
            continue
        super_evo = action >= 122
        idx = action - 122 if super_evo else action - 117
        if idx >= len(board):
            continue
        f = board[idx]
        if f.hp <= 0 or getattr(f, "ward", False):
            continue
        remaining = _int(getattr(f, "attack_count", 1), 1) \
            - _int(getattr(f, "attacks_used", 0))
        if remaining > 0 and not getattr(
                f, "cannot_attack", False):
            continue
        branches = (getattr(f, "card_data", {}) or {}).get(
            "effects_v2", {}).get("branches") or []
        triggers = ("evolve", "super_evolve") if super_evo \
            else ("evolve",)
        if any(b.get("trigger") in triggers
               and (b.get("actions") or []) for b in branches):
            continue
        if super_evo and _int(getattr(f, "sevo_face", 0)) > 0 \
                and not any(b.get("trigger") == "super_evolve"
                            for b in branches):
            continue
        out.append(action)
    return out


# --- 線LE255 補充：跨回合（兩回合）斬殺規劃 ---
# Nai 例：7費打7攻、8費再打8可斬——本回合傷害＋鋪場/
# 留牌下回合傷害，合計須覆蓋敵血＋對手回合預估回復。

# 職業回復先驗（牌型未知時）：下回合期望回復量粗估，
# 非官方數值，僅規劃保守扣減；已知牌型時改逐卡計算。
# class_id: 1精靈 2皇家 3巫師 4龍族 5夢魘 6主教 7超越者
CLASS_HEAL_PRIOR = {1: 1.0, 2: 1.0, 3: 1.0, 4: 2.0,
                    5: 3.0, 6: 4.0, 7: 1.0}
TWO_TURN_PROGRESS_BONUS = 0.05
TWO_TURN_MISS_PENALTY = -0.08


def _card_heal_value(card):
    """單卡打出當回合可回復主戰者量（fanfare/evolve/
    super_evolve/act heal 分支，choose 群組取最大；
    吸血疾馳/突進進場攻擊回復以 atk 計）。"""
    branches = (card.get("effects_v2") or {}).get(
        "branches") or []
    best_by_trigger = {}
    for br in branches:
        trig = br.get("trigger")
        if trig not in ("fanfare", "evolve", "super_evolve",
                        "act"):
            continue
        heal = 0
        for a in br.get("actions") or []:
            if a.get("action_type") == "heal" and not \
                    a.get("value_source"):
                tgt = a.get("target") or "my_leader"
                if tgt in ("my_leader", "both_leaders",
                           "lowest_hp_leaders"):
                    heal += max(0, _int(a.get("value", 0)))
        g = _int(br.get("choose_group", 0))
        key = (trig, g)
        if g > 0:
            best_by_trigger[key] = max(
                best_by_trigger.get(key, 0), heal)
        else:
            best_by_trigger[key] = \
                best_by_trigger.get(key, 0) + heal
    # fanfare 與 evolve 可同回合疊加，取 fanfare+evolve
    # 與 super_evolve 較大者（進化每回合一次）
    fanfare = sum(v for (t, _g), v in best_by_trigger.items()
                  if t == "fanfare")
    evo = sum(v for (t, _g), v in best_by_trigger.items()
              if t == "evolve")
    sevo = sum(v for (t, _g), v in best_by_trigger.items()
               if t == "super_evolve")
    act = sum(v for (t, _g), v in best_by_trigger.items()
              if t == "act")
    total = fanfare + max(evo, sevo) + act
    if not branches:
        total += max(0, _int((card.get("effects") or {}).get(
            "heal", 0)))
    kw = _keywords(card)
    if "drain" in kw and ("storm" in kw or "rush" in kw):
        total += max(0, _int(card.get("atk", 0)))
    return total


def estimate_opponent_heal(env, opp, deck_cards=None,
                           opp_class=None):
    """對手下回合預估回復量。

    deck_cards 給定（已知牌型構築，card dict 清單）時：
    逐卡回復值×剩餘張數（構築張數－已進場/墓地/場上
    已見），PP=min(10,max_pp+1)（含未用額外PP）約束下
    選回復最大子集為 max_possible；expected 再乘抽到
    機率近似 min(1,(手牌+1)/剩餘牌池)，作規劃扣減。
    未知牌型以職業先驗 CLASS_HEAL_PRIOR。場上吸血從者
    下回合攻擊回復另計入兩者。
    """
    pp_next = min(10, _int(env.max_pp[opp]) + 1)
    if _is_second(env, opp) and not env.extra_pp_used[1]:
        pp_next = min(10, pp_next + 1)
    board_drain = sum(
        max(0, _int(f.atk)) for f in env.boards[opp][:5]
        if f.hp > 0 and getattr(f, "drain", False)
        and not getattr(f, "cannot_attack", False))
    if not deck_cards:
        prior = CLASS_HEAL_PRIOR.get(_int(opp_class, -1), 1.5)
        return {"expected": float(prior + board_drain),
                "max_possible": float(prior + board_drain),
                "pp_next": pp_next, "board_drain": board_drain,
                "sources": [], "known_deck": False}
    from collections import Counter
    seen = Counter()
    for name, cnt in (getattr(
            env, "entered_name_counts", [{}, {}])[opp]
            or {}).items():
        seen[str(name)] += _int(cnt)
    for c in getattr(env, "graveyard_cards", [[], []])[opp]:
        if isinstance(c, dict):
            seen[str(c.get("name", ""))] += 1
    for f in env.boards[opp][:5]:
        seen[str(f.name)] += 1
    comp = Counter()
    heal_by_name = {}
    cost_by_name = {}
    for c in deck_cards:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name", ""))
        comp[name] += 1
        heal_by_name[name] = _card_heal_value(c)
        cost_by_name[name] = max(0, _int(c.get("cost", 0))
                                 - _int(c.get(
                                     "cost_reduction", 0)))
    items = []  # (cost, heal, name, remaining)
    remaining_pool = 0
    for name, total in comp.items():
        remaining = max(0, total - seen.get(name, 0))
        remaining_pool += remaining
        if heal_by_name.get(name, 0) > 0 and remaining > 0:
            items.append((cost_by_name[name],
                          heal_by_name[name], name, remaining))
    # PP 約束子集（每卡剩餘張數展開，上限防爆）
    expanded = []
    for cost, heal, name, remaining in items:
        expanded.extend([(cost, heal, name)] * min(remaining, 3))
    expanded = expanded[:18]
    best = 0
    best_sources = []
    for bits in range(1 << len(expanded)):
        chosen = [expanded[i] for i in range(len(expanded))
                  if bits >> i & 1]
        if sum(c for c, _h, _n in chosen) > pp_next:
            continue
        heal = sum(h for _c, h, _n in chosen)
        if heal > best:
            best, best_sources = heal, chosen
    hand_next = len(env.hands[opp]) + 1
    avail = min(1.0, hand_next / max(1, remaining_pool)) \
        if remaining_pool else 0.0
    return {"expected": float(best * avail + board_drain),
            "max_possible": float(best + board_drain),
            "pp_next": pp_next, "board_drain": board_drain,
            "sources": [(n, h, c) for c, h, n in best_sources],
            "known_deck": True,
            "remaining_pool": remaining_pool}


def _hand_two_turn_options(env, p):
    """手牌兩回合選項：cost/direct/storm攻擊/setup下回合
    攻擊/buff。"""
    options = []
    for card in env.hands[p][:9]:
        if not isinstance(card, dict) or card.get("unusable"):
            continue
        branches = (card.get("effects_v2") or {}).get(
            "branches") or []
        kw = _keywords(card)
        is_follower = str(card.get("type", "")) in (
            "1", "follower", "從者")
        try:
            cost = env._effective_cost(card) \
                if p == env.active else max(
                    0, _int(card.get("cost", 0))
                    - _int(card.get("cost_reduction", 0)))
        except Exception:
            cost = max(0, _int(card.get("cost", 0)))
        direct = _branch_face_damage(branches, ("fanfare",))
        buff = _branch_buff_atk(branches, ("fanfare",))
        if not branches:
            eff = card.get("effects") or {}
            direct += max(0, _int(eff.get("dmg_face", 0)))
            buff += max(0, _int(eff.get("buff_atk", 0)))
        atk = max(0, _int(card.get("atk", 0))) \
            if is_follower else 0
        storm = atk if is_follower and "storm" in kw else 0
        # 鋪場：本回合打出、下回合攻擊（疾馳亦可留到
        # 下回合打，setup 含疾馳/突進/一般從者）
        setup = atk if is_follower else 0
        if direct or buff or storm or setup:
            options.append({
                "name": str(card.get("name", "")),
                "cost": cost, "direct": direct, "buff": buff,
                "storm": storm, "setup": setup,
                "ignore_ward": "ignore_ward" in kw,
                "bane": "bane" in kw,
                "space": 1 if is_follower else 0})
    return options


def two_turn_lethal_plan(env, side=None, opp_deck_cards=None,
                         opp_class=None):
    """兩回合斬殺規劃估計。

    總傷害 = 本回合（場攻＋手牌分配）＋下回合（場上
    存活攻擊＋本回合鋪場＋留牌，PP+1），進化增傷兩
    回合合計一次；需求 = 敵血＋對手預估回復。手牌逐張
    分配 本回合/下回合/不用（相關牌>8 時依價值截斷）。
    回傳 feasible/margin/damage_this_turn/damage_next_turn/
    needed/heal_estimate/setup_names 等。
    """
    p = env.active if side is None else side
    opp = 1 - p
    opp_hp = max(0, _int(env.hp[opp]))
    heal = estimate_opponent_heal(
        env, opp, deck_cards=opp_deck_cards,
        opp_class=opp_class)
    needed = opp_hp + heal["expected"]
    est = lethal_estimate(env, side=p)
    pp1 = est["pp_budget"]
    pp2 = min(10, _int(env.max_pp[p]) + 1)
    if _is_second(env, p) and not env.extra_pp_used[1]:
        pp2 = min(10, pp2 + 1)
    wards = _ward_blockers(env, opp)
    ward_hp = sum(wards)
    # 場上攻擊：本回合實例與下回合全額
    attacks1 = []
    board_next = 0
    for f in env.boards[p][:5]:
        if f.hp <= 0 or getattr(f, "cannot_attack", False):
            continue
        atk = max(0, _int(f.atk))
        board_next += atk * max(
            1, _int(getattr(f, "attack_count", 1), 1))
        if getattr(f, "can_attack", False):
            remaining = max(0, _int(
                getattr(f, "attack_count", 1), 1)
                - _int(getattr(f, "attacks_used", 0)))
            for _ in range(remaining):
                attacks1.append((
                    atk, bool(getattr(f, "ignore_ward", False)),
                    bool(getattr(f, "can_face", False)),
                    bool(getattr(f, "bane", False))))
    occupied = len(env.boards[p][:5]) + len(
        getattr(env, "amulet_entities", [[], []])[p])
    free_slots = max(0, 5 - occupied)
    options = _hand_two_turn_options(env, p)
    options.sort(key=lambda o: -(o["direct"] + o["storm"]
                                 + o["setup"] + o["buff"]))
    options = options[:7]
    # 進化增傷兩回合一次，鋪場/下回合攻擊者亦可承載
    evo_bonus = est["evo_bonus"]
    if not getattr(env, "evolved_this_turn",
                   [False, False])[p]:
        _second = _is_second(env, p)
        _can_evo = env.turn >= (4 if _second else 5) \
            and _int(env.ep[p]) > 0
        _can_sevo = env.turn >= (6 if _second else 7) \
            and _int(env.sep[p]) > 0
        if _can_sevo:
            evo_bonus = max(evo_bonus, 3)
        elif _can_evo:
            evo_bonus = max(evo_bonus, 2)
    best = [None]

    def _assign(idx, chosen1, chosen2, cost1, cost2, space1):
        if cost1 > pp1 or cost2 > pp2 or space1 > free_slots:
            return
        if idx == len(options):
            atk1 = list(attacks1)
            direct1 = 0
            setup_next = 0
            for o in chosen1:
                direct1 += o["direct"] + o["buff"]
                if o["storm"]:
                    atk1.append((o["storm"], o["ignore_ward"],
                                 True, o["bane"]))
                elif o["setup"]:
                    setup_next += o["setup"]
            dmg1 = _max_face_after_wards(
                atk1, direct1, wards, fast=True)
            dmg2 = board_next + setup_next + sum(
                o["direct"] + o["buff"] + o["storm"]
                for o in chosen2)
            ward_cleared = (sum(a for a, _i, _c, _b in atk1)
                            + direct1) >= ward_hp
            if wards and not ward_cleared:
                dmg2 = max(0, dmg2 - ward_hp)
            total = dmg1 + dmg2 + evo_bonus
            if best[0] is None or (total, dmg1) > (
                    best[0][0], best[0][1]):
                best[0] = (total, dmg1, dmg2 + evo_bonus,
                           [o["name"] for o in chosen1
                            if o["setup"] and not o["storm"]],
                           [o["name"] for o in chosen2])
            return
        o = options[idx]
        _assign(idx + 1, chosen1, chosen2, cost1, cost2, space1)
        _assign(idx + 1, chosen1 + [o], chosen2,
                cost1 + o["cost"], cost2, space1 + o["space"])
        _assign(idx + 1, chosen1, chosen2 + [o],
                cost1, cost2 + o["cost"], space1)

    _assign(0, [], [], 0, 0, 0)
    best = best[0]
    total, dmg1, dmg2, setup_names, hold_names = best
    return {
        "feasible": bool(total >= needed and opp_hp > 0),
        "total_damage": int(total),
        "damage_this_turn": int(dmg1),
        "damage_next_turn": int(dmg2),
        "needed": float(needed),
        "opp_hp": int(opp_hp),
        "heal_estimate": heal,
        "margin": float(total - needed),
        "setup_names": setup_names,
        "hold_names": hold_names,
        "pp_this_turn": int(pp1), "pp_next_turn": int(pp2),
        "immediate_potential": est["potential"],
    }


def assess_two_turn_action(env, action, side=None,
                           opp_deck_cards=None,
                           opp_class=None, plan=None):
    """評估單一動作對兩回合斬殺窗口的推進/錯過。

    窗口存在（plan feasible）時：動作後仍 feasible、
    或造成主戰者傷害、或鋪場增攻、或結束回合時敵血已
    在下回合傷害＋回復範圍內 -> progress（+0.05）；
    窗口被動作弄丟（不再 feasible 且無傷害/鋪場）或
    結束回合未達下回合斬殺門檻 -> miss（-0.08）。
    無窗口回 adjust=0。
    """
    p = env.active if side is None else side
    if plan is None:
        plan = two_turn_lethal_plan(
            env, side=p, opp_deck_cards=opp_deck_cards,
            opp_class=opp_class)
    result = {"plan": plan, "adjust": 0.0,
              "progress": False, "miss": False,
              "damage_dealt": 0, "setup_gain": 0}
    if not plan["feasible"] or env.done:
        return result
    opp = 1 - p
    board_atk_before = sum(
        max(0, _int(f.atk)) for f in env.boards[p][:5]
        if f.hp > 0)
    child = env.clone()
    if not child.step(action):
        result.update(adjust=TWO_TURN_MISS_PENALTY,
                      miss=True)
        return result
    damage = max(0, _int(env.hp[opp]) - _int(child.hp[opp]))
    board_atk_after = sum(
        max(0, _int(f.atk)) for f in child.boards[p][:5]
        if f.hp > 0)
    setup_gain = max(0, board_atk_after - board_atk_before)
    result["damage_dealt"] = damage
    result["setup_gain"] = setup_gain
    if child.done and child.winner == p:
        result.update(adjust=TWO_TURN_PROGRESS_BONUS,
                      progress=True)
        return result
    if action == END_TURN_ACTION or child.active != p:
        # 結束回合：下回合傷害須覆蓋敵血＋預估回復
        heal = plan["heal_estimate"]["expected"]
        if child.hp[opp] + heal <= \
                plan["damage_next_turn"] + damage:
            result.update(adjust=TWO_TURN_PROGRESS_BONUS,
                          progress=True)
        else:
            result.update(adjust=TWO_TURN_MISS_PENALTY,
                          miss=True)
        return result
    plan_after = two_turn_lethal_plan(
        child, side=p, opp_deck_cards=opp_deck_cards,
        opp_class=opp_class)
    result["plan_after"] = plan_after
    if plan_after["feasible"] or damage > 0 or setup_gain > 0:
        result.update(adjust=TWO_TURN_PROGRESS_BONUS,
                      progress=True)
    else:
        result.update(adjust=TWO_TURN_MISS_PENALTY,
                      miss=True)
    return result
