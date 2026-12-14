# -*- coding: utf-8 -*-
"""線B226：手牌/牌庫區域稽核。

(1) 複製入手新實例不得沿用來源 _instance_uid（原卡與
複本同手牌時手牌觸發只發一張）。
(2) 魔力增幅逐次快照：觸發中抽入的增幅卡吃後續次數。
(3) banish_hand「消費最低」以有效費用計。
(4) transform_hand_card 明文 value=0 不變身、缺欄位預設1。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa


def env():
    e = SVHeadlessEnv([], [], seed=226)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 5; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]; e.max_hp_leader = [20, 20]
    return e


def watcher(name="W"):
    return {"name": name, "type": "follower", "cost": 3,
            "atk": 2, "hp": 2, "effects_v2": {"branches": [{
                "trigger": "hand_ally_evolved", "actions": [{
                    "action_type": "cost_reduce_self", "value": 1}]}]}}


def fire(e, action):
    e.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [
            {"trigger": "fanfare", "actions": [action]}]}},
        trigger="fanfare", owner=0)


class TestLineB226(unittest.TestCase):
    def test_copy_to_hand_fresh_instance_triggers_each(self):
        e = env(); src = watcher()
        src["effects_v2"]["branches"].append({
            "trigger": "fanfare", "actions": [
                {"action_type": "copy_to_hand", "value": 2}]})
        e.hands[0] = [src]; e._hand_snapshot_keys(0)
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 3)
        e._fire_hand_triggers(0, "hand_ally_evolved")
        self.assertEqual([c.get("cost_reduction") for c in e.hands[0]],
                         [1, 1, 1])

    def test_copy_from_destroyed_and_opp_fresh_instance(self):
        e = env(); dead = watcher(); dead["_entered_field"] = True
        e.destroyed_cards[0] = [dead]; e._card_instance_key(dead)
        fire(e, {"action_type": "copy_from_destroyed", "value": 2})
        e._fire_hand_triggers(0, "hand_ally_evolved")
        self.assertEqual([c.get("cost_reduction") for c in e.hands[0]],
                         [1, 1])
        e = env(); opp = watcher(); e.hands[1] = [opp]
        e._hand_snapshot_keys(1)
        fire(e, {"action_type": "copy_opp_hand_to_hand", "value": 1})
        self.assertIsNot(e.hands[0][0].get("_instance_uid"),
                         opp.get("_instance_uid"))
        e = env(); deck_card = watcher(); e.decks[1] = [deck_card]
        e._card_instance_key(deck_card)
        fire(e, {"action_type": "copy_opp_deck_to_hand", "value": 1})
        self.assertIsNot(e.hands[0][0].get("_instance_uid"),
                         deck_card.get("_instance_uid"))

    def test_spellboost_drawn_card_gets_later_instance(self):
        def sb(name, acts):
            return {"name": name, "type": "follower", "cost": 3,
                    "atk": 1, "hp": 1, "effects_v2": {"branches": [{
                        "trigger": "hand_spellboost", "actions": acts}]}}
        e = env()
        e.hands[0] = [sb("Drawer", [{"action_type": "draw", "value": 1}])]
        # decks pop from end: Drawn first, Filler second
        e.decks[0] = [sb("Filler", [{"action_type": "cost_reduce_self",
                                     "value": 1}]),
                      sb("Drawn", [{"action_type": "cost_reduce_self",
                                    "value": 1}])]
        e._apply_spellboost_to_hand(0, 2)
        by_name = {c["name"]: c for c in e.hands[0]}
        self.assertEqual(by_name["Drawn"].get("spellboost_count"), 1)
        self.assertEqual(by_name["Drawn"].get("cost_reduction"), 1)

    def test_banish_hand_uses_effective_cost(self):
        e = env()
        e.hands[0] = [
            {"name": "A5red0", "type": "follower", "cost": 5,
             "cost_reduction": 5, "atk": 1, "hp": 1},
            {"name": "B1", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1}]
        fire(e, {"action_type": "banish_hand", "value": 1})
        self.assertEqual([c["name"] for c in e.hands[0]], ["B1"])

    def test_transform_hand_card_zero_and_default(self):
        e = env()
        e.hands[0] = [{"name": "A", "type": "follower", "cost": 1,
                       "atk": 1, "hp": 1}]
        e.decks[1] = [{"name": "Opp", "type": "follower", "cost": 2,
                       "atk": 2, "hp": 2}]
        fire(e, {"action_type": "transform_hand_card", "value": 0})
        self.assertEqual([c["name"] for c in e.hands[0]], ["A"])
        fire(e, {"action_type": "transform_hand_card"})
        self.assertEqual([c["name"] for c in e.hands[0]], ["Opp"])


if __name__ == "__main__":
    unittest.main()
