# -*- coding: utf-8 -*-
"""線KL255：對局不變量稽核器——自動發現 sim bug，不靠人看回放。

用法（Nai 本機，真卡庫+14套主流）：
    python invariant_audit.py --games 2000 --seed 255
用法（無 cards.json 環境，合成數值+真 override 效果）：
    python invariant_audit.py --games 2000 --seed 255 --decks synthetic

原理：大量隨機/啟發式對局，每步動作前後快照比對不變量：
- 硬異常（hard）：規則上不可能——場上>5、手牌>9、血<=0未離場、
  PP/EP負數、回合>上限、mask合法但step拒絕、無合法動作（含結束回合）、
  攻擊次數超過attack_count且未刷新、主戰者血<=0未終局、同實體重複在場。
- 可疑（suspicious）：需人工判讀——攻擊未受反擊傷害（無免疫/屏障）、
  戰鬥交換傷害與攻力不符、連擊/連携/墓地/牌庫/手牌/PP異常增減、
  同動作連續重複（疑似觸發迴圈）、血量變化無對應動作。

每筆異常帶 seed+局+步+動作+前後狀態摘要，同 seed 可重現。
退出碼：有 hard 異常回 1，否則 0（供排程/CI 守門）。
契約 ACTION246/GLOBAL32/ITEM24 未動，本檔只讀 env 狀態。
"""
import argparse
import copy
import json
import os
import random
import re
import sys
import time
import zlib
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _stub_optional_deps():
    """headless 環境缺 cv2 等感知依賴時 stub（同 tests 慣例）；
    稽核只用 sim，不碰感知。真環境有裝則不 stub。"""
    import importlib.util
    import types
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        if name not in sys.modules \
                and importlib.util.find_spec(name) is None:
            sys.modules[name] = types.ModuleType(name)
    if "pydantic" not in sys.modules \
            and importlib.util.find_spec("pydantic") is None:
        stub = types.ModuleType("pydantic")
        stub.BaseModel = object
        stub.Field = lambda *a, **k: None
        sys.modules["pydantic"] = stub


_stub_optional_deps()

MAX_BOARD = 5
MAX_HAND = 9
MAX_EMBLEMS = 5
TURN_LIMIT = 60
END_TURN = 158


def _branch_card_gain(card, triggers):
    """指定 trigger 分支合法淨增牌庫+手牌量（add_to_deck/
    add_to_hand/複製入入手；draw/tutor 牌庫→手牌淨增0不計）。
    線KN255：琳庫露超進化 add_to_deck 10 張同名為官方效果，
    稽核門檻須扣除此合法量，否則真卡庫58筆全誤報。"""
    total = 0
    for br in ((card or {}).get("effects_v2") or {}).get(
            "branches", []):
        if br.get("trigger") not in triggers:
            continue
        for a in br.get("actions", []):
            if a.get("action_type") in (
                    "add_to_deck", "add_to_hand",
                    "copy_opp_deck_to_hand",
                    "copy_opp_hand_to_hand"):
                v = a.get("value", 1)
                if isinstance(v, int) and 0 < v <= 20:
                    total += v
    return total


def _follower_snap(f):
    return {
        "key": id(f), "name": getattr(f, "name", "?"),
        "atk": f.atk, "hp": f.hp, "max_hp": f.max_hp,
        "can_attack": bool(getattr(f, "can_attack", False)),
        "attack_count": int(getattr(f, "attack_count", 1) or 1),
        "attacks_used": int(getattr(f, "attacks_used", 0) or 0),
        "barrier": bool(getattr(f, "barrier", False)),
        "immune_damage": bool(getattr(f, "immune_damage", False)),
        "super_traits": bool(getattr(f, "super_traits_active", False)
                             or getattr(f, "super_evolved", False)),
        "silenced": bool(getattr(f, "silenced", False)),
        "ward": bool(getattr(f, "ward", False)),
        "bane": bool(getattr(f, "bane", False)),
        "damage_cap": getattr(f, "damage_cap", None),
        "acted": bool(getattr(f, "acted_this_turn", False)),
        "act_repeatable": _act_repeatable(getattr(f, "card_data", None)),
        # 線KM255：交戰觸發/抗能力破壞供攻擊檢查排除誤報
        # （clash 先殺防禦者不反擊、必殺不破抗能力破壞者）
        "triggers": sorted({br.get("trigger") for br in
                            ((getattr(f, "card_data", None) or {})
                             .get("effects_v2") or {})
                            .get("branches", [])} - {None}),
        "cannot_be_destroyed": bool(getattr(
            f, "cannot_be_destroyed_by_effects", False)),
        # 線KN255：進化/超進化合法加牌量（超進化同時觸發
        # 進化時+超進化時；監視分支供雙方進化事件扣除）
        "evolve_card_gain": _branch_card_gain(
            getattr(f, "card_data", None), ("evolve",)),
        "super_evolve_card_gain": _branch_card_gain(
            getattr(f, "card_data", None),
            ("evolve", "super_evolve")),
        "ally_evolved_card_gain": _branch_card_gain(
            getattr(f, "card_data", None),
            ("ally_evolved", "ally_super_evolved")),
        "opp_evolved_card_gain": _branch_card_gain(
            getattr(f, "card_data", None),
            ("opp_evolved", "opp_super_evolved")),
    }


def _act_repeatable(card):
    for br in ((card or {}).get("effects_v2") or {}).get(
            "branches", []):
        if br.get("trigger") == "act":
            return bool(br.get("act_repeatable"))
    return False


def snapshot(env):
    return {
        "turn": env.turn, "active": env.active,
        "hp": list(env.hp), "max_hp_leader": list(env.max_hp_leader),
        "cur_pp": list(env.cur_pp), "max_pp": list(env.max_pp),
        "ep": list(env.ep), "sep": list(env.sep),
        "combo": list(env.combo_count),
        "rally": list(env.rally_count),
        "graveyard": list(env.graveyard),
        "graveyard_cards": [len(env.graveyard_cards[s]) for s in (0, 1)],
        "hand": [len(env.hands[s]) for s in (0, 1)],
        "hand_names": [[c.get("name", "?") for c in env.hands[s]]
                       for s in (0, 1)],
        "deck": [len(env.decks[s]) for s in (0, 1)],
        "boards": [[_follower_snap(f) for f in env.boards[s]]
                   for s in (0, 1)],
        "amulets": [len(env.amulet_entities[s]) for s in (0, 1)],
        "amulet_detail": [[{
            "name": (e.get("card") or {}).get("name", "?"),
            "acted": bool(e.get("acted_this_turn", False)),
            "act_repeatable": _act_repeatable(e.get("card")),
            "countdown": e.get("countdown"),
        } for e in env.amulet_entities[s]] for s in (0, 1)],
        "emblems": [len(env.emblems[s]) for s in (0, 1)],
        "done": bool(env.done), "winner": env.winner,
    }


def _summary(snap):
    boards = []
    for s in (0, 1):
        boards.append("/".join(
            f"{f['name']}{f['atk']}/{f['hp']}" for f in snap["boards"][s])
            or "-")
    return (f"T{snap['turn']} act{snap['active']} "
            f"hp{snap['hp']} pp{snap['cur_pp']}/{snap['max_pp']} "
            f"hand{snap['hand']} deck{snap['deck']} "
            f"combo{snap['combo']} rally{snap['rally']} "
            f"gy{snap['graveyard']} board[{boards[0]}|{boards[1]}] "
            f"amu{snap['amulets']} emb{snap['emblems']}")


class Auditor:
    """單局稽核狀態：跨步追蹤攻擊次數與動作重複。"""

    def __init__(self, game, seed, deck_names):
        self.game, self.seed = game, seed
        self.deck_names = deck_names
        self.anomalies = []
        self._attacks = {}       # (turn,active,key) -> 次數
        self._last_used = {}     # key -> 上次攻擊後 attacks_used
        self._repeat_action = None
        self._repeat_streak = 0
        self._seen_state = set()

    def _add(self, severity, category, step, action, detail, pre, post):
        self.anomalies.append({
            "severity": severity, "category": category,
            "game": self.game, "seed": self.seed,
            "decks": self.deck_names, "step": step,
            "turn": pre["turn"], "active": pre["active"],
            "action": action, "detail": detail,
            "pre": _summary(pre), "post": _summary(post)})

    def check_state(self, snap, step, action, pre):
        for s in (0, 1):
            entities = len(snap["boards"][s]) + snap["amulets"][s]
            if entities > MAX_BOARD:
                self._add("hard", "board_overflow", step, action,
                          f"side{s} 場上實體{entities}>5", pre, snap)
            if snap["hand"][s] > MAX_HAND:
                self._add("hard", "hand_overflow", step, action,
                          f"side{s} 手牌{snap['hand'][s]}>9", pre, snap)
            if snap["emblems"][s] > MAX_EMBLEMS:
                self._add("hard", "emblem_overflow", step, action,
                          f"side{s} 領袖區{snap['emblems'][s]}>5", pre, snap)
            if snap["cur_pp"][s] < 0 or snap["max_pp"][s] > 10:
                self._add("hard", "pp_range", step, action,
                          f"side{s} pp{snap['cur_pp'][s]}/"
                          f"{snap['max_pp'][s]}", pre, snap)
            if snap["ep"][s] < 0 or snap["sep"][s] < 0:
                self._add("hard", "evo_points_negative", step, action,
                          f"side{s} ep{snap['ep'][s]} sep{snap['sep'][s]}",
                          pre, snap)
            if snap["hp"][s] > snap["max_hp_leader"][s]:
                self._add("suspicious", "leader_hp_over_max", step, action,
                          f"side{s} hp{snap['hp'][s]}>"
                          f"max{snap['max_hp_leader'][s]}", pre, snap)
            keys = [f["key"] for f in snap["boards"][s]]
            if len(keys) != len(set(keys)):
                self._add("hard", "duplicate_follower", step, action,
                          f"side{s} 同實體重複在場", pre, snap)
            for f in snap["boards"][s]:
                if f["hp"] <= 0:
                    self._add("hard", "dead_follower_on_board", step,
                              action, f"side{s} {f['name']} hp{f['hp']}",
                              pre, snap)
                if f["atk"] < 0:
                    self._add("hard", "negative_atk", step, action,
                              f"side{s} {f['name']} atk{f['atk']}",
                              pre, snap)
                if f["hp"] > f["max_hp"]:
                    self._add("suspicious", "hp_over_max", step, action,
                              f"side{s} {f['name']} hp{f['hp']}>"
                              f"max{f['max_hp']}", pre, snap)
        both = [f["key"] for s in (0, 1) for f in snap["boards"][s]]
        if len(both) != len(set(both)):
            self._add("hard", "follower_on_both_boards", step, action,
                      "同實體同時在雙方場上", pre, snap)
        if snap["turn"] > TURN_LIMIT + 1:
            self._add("hard", "turn_over_limit", step, action,
                      f"turn{snap['turn']}>{TURN_LIMIT}", pre, snap)
        if not snap["done"] and min(snap["hp"]) <= 0:
            self._add("hard", "lethal_not_done", step, action,
                      f"hp{snap['hp']} 未終局", pre, snap)

    def check_transition(self, pre, action, post, step, step_ok,
                         mask_legal):
        p, opp = pre["active"], 1 - pre["active"]
        if mask_legal and not step_ok:
            self._add("hard", "mask_step_mismatch", step, action,
                      "mask合法但step拒絕", pre, post)
        if not mask_legal:
            self._add("hard", "illegal_action_chosen", step, action,
                      "選了mask外動作", pre, post)
        self.check_state(post, step, action, pre)

        # 回合切換只應發生在結束回合
        if post["active"] != p and action != END_TURN:
            self._add("hard", "active_switch_without_end", step, action,
                      f"active{p}->{post['active']}", pre, post)
        if action == END_TURN and not post["done"] \
                and post["active"] == p:
            self._add("hard", "end_turn_no_switch", step, action,
                      "結束回合未換邊", pre, post)

        # 連擊：出牌+1、結束回合歸零。線KM255：gain_combo 效果
        # （弓兵指揮者入場曲/進化連擊+1 等）使出牌+2、進化+1
        # 合法（真卡庫292筆全此型）；只抓不增/減少/暴增。
        _cdelta = post["combo"][p] - pre["combo"][p]
        if action < 117:
            if not 1 <= _cdelta <= 2:
                self._add("suspicious", "combo_delta", step, action,
                          f"出牌{self._played_name(pre, action, p)} "
                          f"連擊{pre['combo'][p]}->"
                          f"{post['combo'][p]}（應+1~2）", pre, post)
        elif action != END_TURN and not 0 <= _cdelta <= 1:
            self._add("suspicious", "combo_delta", step, action,
                      f"非出牌連擊{pre['combo'][p]}->"
                      f"{post['combo'][p]}", pre, post)

        # 連携只增不減；墓地影子只增（回收/死靈術消耗除外，標可疑）
        for s in (0, 1):
            if post["rally"][s] < pre["rally"][s]:
                self._add("hard", "rally_decrease", step, action,
                          f"side{s} 連携{pre['rally'][s]}->"
                          f"{post['rally'][s]}", pre, post)
            if post["graveyard"][s] < 0:
                self._add("hard", "graveyard_negative", step, action,
                          f"side{s} 墓地{post['graveyard'][s]}", pre, post)
            # 牌庫+手牌憑空增加（生成/洗回合法，量大才可疑）
            # 線KM255：生成/洗回合法量可達6~10（加多張入手/入庫、
            # 手牌全洗回），原門檻3/5真卡庫誤報105/58筆；
            # 提高門檻並帶出牌卡名供判讀，仍抓憑空暴增。
            gain = (post["deck"][s] + post["hand"][s]) - \
                (pre["deck"][s] + pre["hand"][s])
            # 線KN255：進化/超進化合法加牌扣除——琳庫露
            # （10534110）超進化官方效果加10張同名入牌堆，
            # 真卡庫殘留58筆全此型（動作122/123淨增恰10）。
            _allow = 6
            _actor = f"出牌{self._played_name(pre, action, p)}"
            if 117 <= action <= 126:
                _slot = action - 117 if action <= 121 \
                    else action - 122
                if _slot < len(pre["boards"][p]):
                    _f = pre["boards"][p][_slot]
                    _actor = (f"{'超進化' if action >= 122 else '進化'}"
                              f"{_f['name']}")
                    if s == p:
                        _allow += _f[
                            "super_evolve_card_gain"
                            if action >= 122
                            else "evolve_card_gain"]
                _watch = ("ally_evolved_card_gain" if s == p
                          else "opp_evolved_card_gain")
                _allow += sum(f[_watch] for f in pre["boards"][s])
            if gain > _allow:
                self._add("suspicious", "cards_created_many", step, action,
                          f"side{s} {_actor} "
                          f"牌庫+手牌淨增{gain}", pre, post)
            if post["deck"][s] > pre["deck"][s] + 10 + (_allow - 6):
                self._add("suspicious", "deck_gain_many", step, action,
                          f"side{s} {_actor} "
                          f"牌庫{pre['deck'][s]}->"
                          f"{post['deck'][s]}", pre, post)

        # PP：非出牌/策動/融合/結束回合不應減少。線KM255：
        # 融合165-245 的 hand_fusion 付費段合法扣PP（真卡庫
        # 664筆全動作166型），原排除漏融合。
        if action not in (END_TURN, 157) and 117 <= action < 165 \
                and post["cur_pp"][p] < pre["cur_pp"][p] \
                and not (160 <= action <= 164):
            self._add("suspicious", "pp_spent_without_play", step, action,
                      f"pp{pre['cur_pp'][p]}->{post['cur_pp'][p]}",
                      pre, post)
        # restore_pp 效果合法回復至3（入場曲/進化），門檻+3
        if post["cur_pp"][p] > pre["cur_pp"][p] + 3 \
                and action != END_TURN:
            self._add("suspicious", "pp_gain_many", step, action,
                      f"pp{pre['cur_pp'][p]}->{post['cur_pp'][p]}",
                      pre, post)

        # 主戰者血量變化：攻擊主戰/效果皆可，單步巨變標可疑
        for s in (0, 1):
            dhp = post["hp"][s] - pre["hp"][s]
            # 線KM255：後期OTK單步20+傷/大回復合法（真卡庫49筆
            # 多為終局斬殺）；只抓早期巨變與極端值。
            if (dhp < -15 and pre["turn"] < 8) or dhp < -30 \
                    or (dhp > 10 and pre["turn"] < 8) or dhp > 20:
                self._add("suspicious", "leader_hp_swing", step, action,
                          f"side{s} T{pre['turn']} 出牌"
                          f"{self._played_name(pre, action, p)} "
                          f"hp{pre['hp'][s]}->{post['hp'][s]}",
                          pre, post)

        if 127 <= action <= 156:
            self._check_attack(pre, action, post, step, p, opp)

        if 160 <= action <= 164:
            self._check_engage(pre, action, post, step, p)
        # 同動作連續重複（疑似觸發迴圈/攻擊未消耗）。線KM255：
        # 出牌/融合/進化同槽位重複是手牌/場面位移後的新卡，
        # 合法常見；只追蹤攻擊/策動且同一實體。
        _rkey = self._repeat_entity_key(pre, action, p)
        if _rkey is not None and action == self._repeat_action \
                and _rkey == getattr(self, "_repeat_key", None) \
                and not self._engage_repeatable(pre, action, p):
            self._repeat_streak += 1
            if self._repeat_streak >= 4:
                self._add("suspicious", "same_action_repeat", step, action,
                          f"同實體同動作連續{self._repeat_streak + 1}次",
                          pre, post)
        else:
            self._repeat_action, self._repeat_streak = action, 0
            self._repeat_key = _rkey

    @staticmethod
    def _played_name(pre, action, p):
        if action < 117:
            names = pre.get("hand_names", [[], []])[p]
            j = action // 13
            if 0 <= j < len(names):
                return names[j]
        return "-"

    def _repeat_entity_key(self, pre, action, p):
        if 127 <= action <= 156:
            j = (action - 127) // 6
            board = pre["boards"][p]
            return board[j]["key"] if j < len(board) else None
        if 160 <= action <= 164:
            ent = self._engage_entity(pre, action, p)
            return ent[0] if ent else None
        return None

    def _engage_entity(self, pre, action, p):
        # _board_entities 順序：從者後接護符（與 sim 一致的近似；
        # 實體索引對不上時回 None 不誤報）
        ents = [(f["name"], f["acted"], f["act_repeatable"])
                for f in pre["boards"][p]] + [
                (e["name"], e["acted"], e["act_repeatable"])
                for e in pre["amulet_detail"][p]]
        j = action - 160
        return ents[j] if 0 <= j < len(ents) else None

    def _engage_repeatable(self, pre, action, p):
        if not 160 <= action <= 164:
            return False
        ent = self._engage_entity(pre, action, p)
        return bool(ent and ent[2])

    def _check_engage(self, pre, action, post, step, p):
        ent = self._engage_entity(pre, action, p)
        if ent and ent[1] and not ent[2]:
            self._add("hard", "engage_repeat_nonrepeatable", step,
                      action,
                      f"{ent[0]} 本回合已策動且不可重複，mask仍放行",
                      pre, post)

    def _check_attack(self, pre, action, post, step, p, opp):
        rel = action - 127
        atk_idx, tgt_idx = rel // 6, rel % 6
        if atk_idx >= len(pre["boards"][p]):
            self._add("hard", "attack_index_oob", step, action,
                      "攻擊者索引越界", pre, post)
            return
        attacker = pre["boards"][p][atk_idx]
        defender = None
        if tgt_idx > 0:
            if tgt_idx - 1 >= len(pre["boards"][opp]):
                self._add("hard", "attack_target_oob", step, action,
                          "攻擊目標索引越界", pre, post)
                return
            defender = pre["boards"][opp][tgt_idx - 1]

        # 攻擊次數：attacks_used 未刷新卻超過 attack_count = 硬異常
        # 線KV255：key 含 id(f)+名稱，同回合舊實體死亡後 id 被
        # 不同名新實體重用時計數不殘留（武皇三連擊第3擊誤報
        # 第4次）；同名同 id 超次仍抓。
        key = (pre["turn"], p, attacker["key"], attacker["name"])
        count = self._attacks.get(key, 0) + 1
        self._attacks[key] = count
        # 刷新判定：attacks_used 較上次攻擊後實際回退才算被刷新
        last_used = self._last_used.get(key)
        refreshed = last_used is not None \
            and attacker["attacks_used"] < last_used
        if count > attacker["attack_count"] and not refreshed:
            self._add("hard", "attack_over_count", step, action,
                      f"{attacker['name']} 本回合第{count}次攻擊"
                      f"（上限{attacker['attack_count']}，"
                      f"attacks_used={attacker['attacks_used']}）",
                      pre, post)
        if attacker["attacks_used"] >= attacker["attack_count"]:
            self._add("hard", "attack_exhausted_allowed", step, action,
                      f"{attacker['name']} attacks_used"
                      f"{attacker['attacks_used']}>="
                      f"count{attacker['attack_count']}仍可攻擊",
                      pre, post)

        post_atk = next((f for f in post["boards"][p]
                         if f["key"] == attacker["key"]), None)
        self._last_used[key] = post_atk["attacks_used"] \
            if post_atk is not None else attacker["attacks_used"] + 1
        if defender is None:
            # 打主戰：對方血應減少（屏障/免疫除外，標可疑供判讀）
            if attacker["atk"] > 0 and post["hp"][opp] >= pre["hp"][opp] \
                    and not post["done"]:
                self._add("suspicious", "face_attack_no_damage", step,
                          action,
                          f"{attacker['name']} atk{attacker['atk']} "
                          f"打主戰血{pre['hp'][opp]}->{post['hp'][opp]}",
                          pre, post)
            return
        post_def = next((f for f in post["boards"][opp]
                         if f["key"] == defender["key"]), None)
        # 線KM255 交戰觸發階段（clash/strike/attacked）在戰鬥交換
        # 前結算：可先殺防禦者（不反擊，如賽蕾絲交戰4傷殺1/1）、
        # 降攻、回血、給屏障。快照比對須排除，否則真卡庫
        # no_counter80/combat_mismatch105 多為誤報。
        _clashy = bool({"clash", "strike"} & set(attacker["triggers"])
                       or {"clash", "attacked"}
                       & set(defender["triggers"]))
        # 反擊傷害：防禦者攻>0、攻擊者存活、無免疫/屏障/上限。
        # 期望反擊 = 交換時防禦者攻力（存活看 post，降攻已反映；
        # 死亡且無交戰觸發看 pre，同時交換必反擊）。
        # 攻擊者 max_hp 增加（buff）可抵銷血量減少，一併計入。
        invincible = attacker["super_traits"] and not attacker["silenced"]
        _counter = post_def["atk"] if post_def is not None \
            else defender["atk"]
        _buff = max(0, post_atk["max_hp"] - attacker["max_hp"]) \
            if post_atk is not None else 0
        if _counter > 0 and post_atk is not None \
                and post_atk["hp"] > attacker["hp"] + _buff - _counter \
                and not invincible and not attacker["barrier"] \
                and not attacker["immune_damage"] \
                and not attacker["damage_cap"] \
                and not (post_def is None and _clashy) \
                and post_atk["barrier"] == attacker["barrier"]:
            self._add("suspicious", "no_counter_damage", step, action,
                      f"{attacker['name']}{attacker['atk']}/"
                      f"{attacker['hp']} 攻 {defender['name']}"
                      f"{defender['atk']}/{defender['hp']}，"
                      f"攻擊者血未減足（{post_atk['hp']}，"
                      f"應受{_counter}）", pre, post)
        # 戰鬥傷害：防禦者存活且有效減血 < 交換時攻擊者攻力。
        # max_hp 增加抵銷、交戰觸發回血/降攻、受傷觸發回血皆排除。
        if post_def is not None and attacker["atk"] > 0 \
                and not defender["barrier"] \
                and not defender["immune_damage"] \
                and not (defender["super_traits"]
                         and not defender["silenced"]
                         and opp == pre["active"]) \
                and not defender["damage_cap"] \
                and not _clashy \
                and "follower_damaged" not in defender["triggers"] \
                and post_def["barrier"] == defender["barrier"]:
            _exp_atk = post_atk["atk"] if post_atk is not None \
                else attacker["atk"]
            dealt = defender["hp"] + max(
                0, post_def["max_hp"] - defender["max_hp"]) \
                - post_def["hp"]
            if dealt < _exp_atk:
                self._add("suspicious", "combat_damage_mismatch", step,
                          action,
                          f"{attacker['name']} atk{attacker['atk']} "
                          f"{defender['name']} 血{defender['hp']}->"
                          f"{post_def['hp']}（有效減{dealt}）",
                          pre, post)
        # 必殺屬能力破壞：抗能力破壞者不被破壞（Step203）；
        # 攻擊者在交戰觸發階段死亡則未進交換、必殺不發。
        if post_def is not None and attacker["bane"] \
                and not defender["cannot_be_destroyed"] \
                and not (post_atk is None and _clashy):
            self._add("suspicious", "bane_not_kill", step, action,
                      f"必殺{attacker['name']} 未破壞{defender['name']}",
                      pre, post)


def _action_kind(action):
    if action < 117:
        return "play"
    if action <= 121:
        return "evolve"
    if action <= 126:
        return "super_evolve"
    if action <= 156:
        return "attack"
    if action == 157:
        return "bonus_pp"
    if action == END_TURN:
        return "end_turn"
    if action <= 164:
        return "engage"
    return "fusion"


def _choose_random(env, rng):
    mask = env.get_legal_mask()
    legal = [i for i in range(len(mask)) if mask[i] > 0]
    if not legal:
        return None, mask
    non_end = [a for a in legal if a != END_TURN]
    if non_end and rng.random() < 0.92:
        return rng.choice(non_end), mask
    return rng.choice(legal), mask


def run_game(deck_a, deck_b, seed, game=0, policy="random",
             max_steps=1000, deck_names=("", "")):
    from module_2_simulator import SVHeadlessEnv
    env = SVHeadlessEnv(copy.deepcopy(deck_a), copy.deepcopy(deck_b),
                        seed=seed)
    auditor = Auditor(game, seed, deck_names)
    rng = random.Random(seed ^ 0x5EED)
    heuristic = None
    if policy == "heuristic":
        from evolution import make_heuristic_greedy_policy
        heuristic = make_heuristic_greedy_policy()
    pre = snapshot(env)
    auditor.check_state(pre, -1, -1, pre)
    steps = 0
    coverage = Counter()
    while not env.done and steps < max_steps:
        if heuristic is not None:
            mask = env.get_legal_mask()
            action = int(heuristic(env, env.active))
            if not (0 <= action < len(mask)) or mask[action] <= 0:
                action, mask = _choose_random(env, rng)
        else:
            action, mask = _choose_random(env, rng)
        if action is None:
            auditor._add("hard", "no_legal_action", steps, -1,
                         "mask全零（連結束回合都不可）", pre, pre)
            break
        mask_legal = bool(mask[action] > 0)
        coverage[_action_kind(action)] += 1
        if action < 117:
            hand = env.hands[env.active]
            if action // 13 < len(hand):
                coverage["played:" + str(
                    hand[action // 13].get("name", "?"))] += 1
        try:
            ok = env.step(action)
        except Exception as exc:  # 崩潰即異常，記錄後停局
            auditor._add("hard", "step_crash", steps, action,
                         f"{type(exc).__name__}: {exc}", pre, pre)
            break
        post = snapshot(env)
        auditor.check_transition(pre, action, post, steps, ok, mask_legal)
        pre = post
        steps += 1
    if not env.done:
        auditor._add("suspicious", "game_not_finished", steps, -1,
                     f"{max_steps}步未終局 turn{env.turn}", pre, pre)
    return {"game": game, "seed": seed, "steps": steps,
            "turn": env.turn, "done": bool(env.done),
            "winner": env.winner, "anomalies": auditor.anomalies,
            "coverage": dict(coverage)}


# ---------- 牌組來源 ----------

def load_meta_decks():
    """Nai 本機：cards.json + meta_archetypes.json 的 14 套主流。"""
    from module_1_database import CardDatabase
    from module_4_brain import load_archetype_decks_named
    db = CardDatabase()
    if not db.cards:
        raise RuntimeError("cards.json 不存在或為空，改用 --decks synthetic")
    decks, warnings = load_archetype_decks_named(db)
    if not decks:
        raise RuntimeError(f"主流牌組載入失敗：{warnings[:3]}")
    return decks  # [(name, [card dict])]


def _synthetic_card(name, entry):
    """無卡庫時：效果用真 override，數值依 card_id 確定性合成（明示）。"""
    # crc32 確定性（hash() 跨程序隨機，會破壞 seed 重現）
    fallback = zlib.crc32(name.encode("utf-8")) % 90000000 + 10000000
    cid = entry["card_ids"][0] if entry and entry.get("card_ids") \
        else fallback
    effects = copy.deepcopy(entry["effects"]) if entry else {
        "branches": [], "keywords": [], "target_mode": "none"}
    triggers = {b.get("trigger") for b in effects.get("branches", [])}
    # 倒數/策動為主且無入場曲者近似護符；其餘從者（法術誤判為從者
    # 仍會觸發 fanfare 段，稽核目的為抓結算異常，非強度評估）
    ctype = "amulet" if ("act" in triggers
                         and "fanfare" not in triggers) else "follower"
    cost = 1 + (cid % 8)
    return {"card_id": cid, "id": str(cid), "name": name, "type": ctype,
            "cost": cost, "atk": max(0, cost - 1 + (cid % 3)),
            "hp": cost + (cid % 3), "keywords": [],
            "effects_v2": effects}


def load_synthetic_decks():
    """meta_decks/*.txt 14 套牌表名單 + override 效果 + 合成數值。"""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "effect_overrides.json"),
              encoding="utf-8") as f:
        overrides = json.load(f)["overrides"]
    def _norm(n):
        # 牌表日文名與 override 名常差「・/＆/&/空白」（如
        # 歩む《愚者》リンクル vs 歩む《愚者》・リンクル），
        # 精確比對會漏配成空效果（線KV255：Spellboost 17/40 張）。
        return re.sub(r"[・·＆&\s]", "", str(n))

    by_name = {}
    for entry in overrides:
        for n in entry.get("names", []):
            by_name.setdefault(_norm(n), entry)
    decks = []
    meta_dir = os.path.join(here, "meta_decks")
    for fname in sorted(os.listdir(meta_dir)):
        if not re.match(r"\d\d_.*\.txt$", fname):
            continue
        cards = []
        with open(os.path.join(meta_dir, fname), encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^(.+?)\s+x(\d+)\s*$", line.strip())
                if m:
                    cards.extend([_synthetic_card(
                        m.group(1), by_name.get(_norm(m.group(1))))]
                        * int(m.group(2)))
        if len(cards) >= 20:
            decks.append((fname[:-4], cards))
    if not decks:
        raise RuntimeError("synthetic 牌組載入失敗")
    return decks


def run_audit(games=2000, seed=255, policy="random", decks_mode="auto",
              max_steps=1000):
    if decks_mode == "meta":
        decks, mode = load_meta_decks(), "meta(真卡庫)"
    elif decks_mode == "synthetic":
        decks, mode = load_synthetic_decks(), "synthetic(合成數值+真override)"
    else:
        try:
            decks, mode = load_meta_decks(), "meta(真卡庫)"
        except Exception:
            decks, mode = load_synthetic_decks(), \
                "synthetic(合成數值+真override)"
    started = time.time()
    results, anomalies = [], []
    coverage = Counter()
    for g in range(games):
        i, j = g % len(decks), (g // len(decks) + g) % len(decks)
        game_seed = seed * 1000003 + g
        res = run_game(decks[i][1], decks[j][1], game_seed, game=g,
                       policy=policy, max_steps=max_steps,
                       deck_names=(decks[i][0], decks[j][0]))
        results.append(res)
        anomalies.extend(res["anomalies"])
        coverage.update(res.get("coverage", {}))
    hard = [a for a in anomalies if a["severity"] == "hard"]
    suspicious = [a for a in anomalies if a["severity"] != "hard"]
    return {
        "mode": mode, "policy": policy, "games": games, "seed": seed,
        "deck_count": len(decks),
        "finished": sum(1 for r in results if r["done"]),
        "draws": sum(1 for r in results
                     if r["done"] and r["winner"] not in (0, 1)),
        "avg_steps": round(sum(r["steps"] for r in results)
                           / max(1, games), 1),
        "seconds": round(time.time() - started, 1),
        "hard_count": len(hard), "suspicious_count": len(suspicious),
        "hard_by_category": dict(Counter(a["category"] for a in hard)),
        "suspicious_by_category": dict(
            Counter(a["category"] for a in suspicious)),
        "coverage": {k: v for k, v in coverage.items()
                     if not k.startswith("played:")},
        "distinct_cards_played": sum(
            1 for k in coverage if k.startswith("played:")),
        "anomalies": anomalies,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="對局不變量稽核器")
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=255)
    parser.add_argument("--policy", choices=("random", "heuristic"),
                        default="random")
    parser.add_argument("--decks", choices=("auto", "meta", "synthetic"),
                        default="auto")
    parser.add_argument("--out", default=None,
                        help="異常報告 JSON 輸出路徑")
    parser.add_argument("--show", type=int, default=20,
                        help="終端顯示異常筆數上限")
    args = parser.parse_args(argv)
    report = run_audit(args.games, args.seed, args.policy, args.decks)
    print(f"[稽核] {report['mode']} policy={report['policy']} "
          f"局數{report['games']} 完成{report['finished']} "
          f"和局{report['draws']} 均步{report['avg_steps']} "
          f"耗時{report['seconds']}s")
    print(f"[稽核] 覆蓋{report['coverage']} "
          f"打出卡種{report['distinct_cards_played']}")
    print(f"[稽核] 硬異常{report['hard_count']} "
          f"{report['hard_by_category']}")
    print(f"[稽核] 可疑{report['suspicious_count']} "
          f"{report['suspicious_by_category']}")
    for a in report["anomalies"][:args.show]:
        print(f"  [{a['severity']}] {a['category']} 局{a['game']} "
              f"seed{a['seed']} 步{a['step']} 動作{a['action']} "
              f"{a['detail']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"[稽核] 報告寫入 {args.out}")
    return 1 if report["hard_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
