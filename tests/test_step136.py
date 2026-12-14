# -*- coding: utf-8 -*-
"""Step136：亡者召還、證據護符、召喚真理修正（Nai 指正）。"""
import json
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


def _act(action_type, value=0, secondary=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": secondary, "keyword": "",
           "target": ""}
    act.update(extra)
    return act


def _branch(trigger, actions, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0, "actions": actions}
    br.update(extra)
    return br


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower",
          branches=None, **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False,
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=136)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _reanimate(env, n, times=1):
    card = _card("亡召法術", ctype="spell", branches=[
        _branch("fanfare", [_act("reanimate", n, times)])])
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


def _evidence_amulet(name="神域的物證", branches=None):
    if branches is None:
        branches = [_branch(
            "act",
            [_act("draw", 1), _act("gain_evidence", -1)],
            act_cost=1, act_repeatable=True)]
    return _card(name, cost=1, atk=0, hp=0, ctype="amulet",
                 branches=branches, tribes=[21])


def _summon_evidence(env, side=0):
    card = _card("召喚物證", ctype="spell", branches=[
        _branch("fanfare", [_act(
            "summon_follower", 0, 1, filter_type="amulet",
            token_name="神域的物證", side="my", hp_value=0)])])
    env.execute_compiled_branches(card, trigger="fanfare",
                                  owner=side)


class TestReanimate(unittest.TestCase):
    def test_fallback_to_lower_cost_tier(self):
        # Nai 例：亡招2、無2費被破壞者、只有1費 -> 拉1費同名。
        env = _env()
        env.destroyed_followers[0] = [
            _card("一費亡者", cost=1, atk=1, hp=1, _entered_field=True)]
        _reanimate(env, 2)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["一費亡者"])

    def test_highest_tier_only(self):
        env = _env()
        env.destroyed_followers[0] = [
            _card("一費亡者", cost=1, atk=1, hp=1, _entered_field=True),
            _card("二費亡者", cost=2, atk=2, hp=2, _entered_field=True),
            _card("三費亡者", cost=3, atk=3, hp=3, _entered_field=True)]
        _reanimate(env, 2)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["二費亡者"])

    def test_copy_does_not_consume_record_or_graveyard(self):
        env = _env()
        env.destroyed_followers[0] = [
            _card("二費亡者", cost=2, atk=2, hp=2, _entered_field=True)]
        env.graveyard[0] = 1
        env.graveyard_cards[0] = list(env.destroyed_followers[0])
        _reanimate(env, 2, times=2)
        # 同名複本可重複拉；被破壞紀錄與墓地數不動。
        self.assertEqual([f.name for f in env.boards[0]],
                         ["二費亡者", "二費亡者"])
        self.assertEqual(len(env.destroyed_followers[0]), 1)
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual(len(env.graveyard_cards[0]), 1)

    def test_no_eligible_no_placeholder(self):
        env = _env()
        env.graveyard[0] = 5  # 墓地有數但無被破壞從者紀錄
        _reanimate(env, 4)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.graveyard[0], 5)

    def test_discarded_follower_not_in_pool(self):
        env = _env()
        env.hands[0] = [_card("被捨棄者", cost=2, atk=2, hp=2)]
        env._discard_card_at(0, 0)
        self.assertEqual(env.destroyed_followers[0], [])
        _reanimate(env, 2)
        self.assertEqual(env.boards[0], [])

    def test_destroyed_follower_enters_pool(self):
        env = _env()
        env.boards[0] = [Follower(
            _card("戰死者", cost=2, atk=2, hp=1),
            summon_sick=False)]
        env.boards[0][0].hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(
            [c["name"] for c in env.destroyed_followers[0]],
            ["戰死者"])
        _reanimate(env, 2)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["戰死者"])

    def test_burial_enters_pool(self):
        env = _env()
        spell = _card("葬送亡招", ctype="spell", branches=[
            _branch("fanfare", [_act("reanimate", 3, 1)],
                    condition_type="burial_rite",
                    condition_threshold=1)])
        env.hands[0] = [spell, _card("素材", cost=3, atk=3, hp=3)]
        env.step(0)
        self.assertEqual([f.name for f in env.boards[0]], ["素材"])


class TestEvidence(unittest.TestCase):
    def test_no_turn_accumulation(self):
        env = _env()
        self.assertEqual(env.evidence_count, [0, 0])
        env.active = 0
        env.step(158)  # 結束回合 -> 對手回合開始
        self.assertEqual(env.evidence_count, [0, 0])
        env.step(158)
        self.assertEqual(env.evidence_count, [0, 0])

    def test_summon_consolidates(self):
        env = _env()
        _summon_evidence(env)
        self.assertEqual(env.evidence_count[0], 1)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        _summon_evidence(env)
        # 第二張進場：舊者消失合計，場上仍只有一張，證據 2。
        self.assertEqual(env.evidence_count[0], 2)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.amulet_count[0], 1)
        self.assertEqual(env.amulet_entities[0][0]["evidence"], 2)

    def test_play_evidence_amulet_consolidates_and_heals(self):
        env = _env()
        env.hp[0] = 18
        _summon_evidence(env)
        _summon_evidence(env)  # 證據 2 的神域的物證
        ideal = _evidence_amulet("理想鄉‧尼坎赫亞", branches=[
            _branch("banished", [
                _act("heal", 2, target="my_leader")]),
            _branch("act",
                    [_act("draw", 1), _act("gain_evidence", -1)],
                    act_cost=1, act_repeatable=True)])
        env.hands[0] = [ideal]
        env.cur_pp[0] = 10
        env.step(0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(
            env.amulet_entities[0][0]["card"]["name"],
            "理想鄉‧尼坎赫亞")
        self.assertEqual(env.evidence_count[0], 3)  # 2 + 1
        # 再召喚神域的物證：理想鄉消失 -> 回復 2，證據合計 4。
        _summon_evidence(env)
        self.assertEqual(env.hp[0], 20)
        self.assertEqual(env.evidence_count[0], 4)
        self.assertEqual(len(env.amulet_entities[0]), 1)

    def test_engage_consumes_and_zero_destroys_not_banish(self):
        env = _env()
        env.hp[0] = 18
        ideal = _evidence_amulet("理想鄉‧尼坎赫亞", branches=[
            _branch("banished", [
                _act("heal", 2, target="my_leader")]),
            _branch("act",
                    [_act("draw", 1), _act("gain_evidence", -1)],
                    act_cost=1, act_repeatable=True)])
        env._enter_amulet_entity(0, ideal)
        env.pending_act[0].append(ideal)
        self.assertEqual(env.evidence_count[0], 1)
        hand_before = len(env.hands[0])
        done = env._try_act(ideal, owner=0)
        self.assertEqual(done, 1)
        self.assertEqual(len(env.hands[0]), hand_before + 1)
        # 證據歸零：護符被破壞（進已被破壞區），非消失，不回復。
        self.assertEqual(env.evidence_count[0], 0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.hp[0], 18)
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地

    def test_gain_evidence_without_amulet_no_phantom(self):
        env = _env()
        card = _card("證據加一", ctype="spell", branches=[
            _branch("fanfare", [_act("gain_evidence", 1)])])
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual(env.evidence_count[0], 0)

    def test_banish_evidence_only(self):
        env = _env()
        _summon_evidence(env)
        other = _card("一般護符", cost=2, atk=0, hp=0,
                      ctype="amulet")
        env._enter_amulet_entity(0, other)
        self.assertEqual(len(env.amulet_entities[0]), 2)
        card = _card("洛克塔的審問", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "banish_amulet", 0, 0, filter_trait="證據",
                side="my")])])
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual(env.evidence_count[0], 0)
        self.assertEqual(
            [e["card"]["name"] for e in env.amulet_entities[0]],
            ["一般護符"])

    def test_evidence_condition_and_consume(self):
        env = _env()
        _summon_evidence(env)
        _summon_evidence(env)  # 證據 2
        card = _card("極惡犯的羈押", ctype="amulet", atk=0, hp=0,
                     branches=[_branch(
                         "fanfare", [_act("gain_evidence", -2)],
                         condition_type="evidence",
                         condition_threshold=2)])
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual(env.evidence_count[0], 0)
        self.assertEqual(env.amulet_entities[0], [])

    def test_full_board_evidence_play_legal(self):
        env = _env()
        _summon_evidence(env)
        env.boards[0] = [Follower(_card(f"從者{i}"))
                         for i in range(4)]
        self.assertTrue(env._board_full(0))
        env.hands[0] = [_evidence_amulet()]
        env.cur_pp[0] = 10
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 1.0)
        env.step(0)
        self.assertEqual(env.evidence_count[0], 2)
        self.assertEqual(len(env.amulet_entities[0]), 1)


class TestTruthSummons(unittest.TestCase):
    def test_clay_golem_token(self):
        hit = lookup_token("泥塵巨像")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                         (2, 2, 1))

    def test_generated_truth_summons_is_2cost_spell(self):
        env = _env()
        gen = env._generated_card({
            "action_type": "add_to_hand", "source": "generated",
            "token_name": "召喚真理", "value": 3})
        self.assertEqual(gen["type"], "spell")
        self.assertEqual(gen["cost"], 2)
        # 打出後召喚泥塵巨像 2/2，場上不是召喚真理 1/1。
        env.hands[0] = [gen]
        env.cur_pp[0] = 10
        env.step(0)
        self.assertEqual(len(env.boards[0]), 1)
        f = env.boards[0][0]
        self.assertEqual(f.name, "泥塵巨像")
        self.assertEqual((f.atk, f.hp), (2, 2))
        self.assertEqual(env.cur_pp[0], 8)

    def test_generated_evidence_amulet_identity(self):
        env = _env()
        gen = env._generated_card({
            "action_type": "add_to_hand", "source": "generated",
            "token_name": "神域的物證", "value": 1,
            "filter_type": "amulet"})
        self.assertEqual(gen["type"], "amulet")
        self.assertEqual(gen["cost"], 1)
        self.assertEqual(gen["tribes"], [21])
        env.hands[0] = [gen]
        env.cur_pp[0] = 10
        env.step(0)
        self.assertEqual(env.evidence_count[0], 1)
        self.assertEqual(len(env.amulet_entities[0]), 1)

    def test_override_ideal_banished_trigger(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        by_id = {cid: e for e in data["overrides"]
                 for cid in e.get("card_ids", [])}
        ideal = by_id[11003210]
        triggers = [b["trigger"] for b in
                    ideal["effects"]["branches"]]
        self.assertIn("banished", triggers)
        self.assertNotIn("last_words", triggers)
        reaction = by_id[10931310]
        act = reaction["effects"]["branches"][0]["actions"][0]
        self.assertEqual(act.get("filter_type"), "spell")
        self.assertEqual(act.get("filter_cost"), 2)


if __name__ == "__main__":
    unittest.main()
