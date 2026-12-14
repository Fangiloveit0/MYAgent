# -*- coding: utf-8 -*-
"""D5 複製/亡者召還/墓地回收身分。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    e = SVHeadlessEnv([], [], seed=5)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 5
    return e


def _act(e, a):
    e.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [a]}]}},
        trigger="fanfare", owner=0)


class TestD5(unittest.TestCase):
    def test_reanimate_copy_original_identity(self):
        e = _env()
        e.destroyed_followers = [[{
            "name": "亡", "type": "follower", "cost": 2, "atk": 2,
            "hp": 2, "evolved": True, "silenced": True,
            "_entered_field": True,
            "effects_v2": {"branches": []}}], []]
        _act(e, {"action_type": "reanimate", "value": 2,
                 "secondary_value": 1})
        self.assertFalse(e.boards[0][0].evolved)
        self.assertFalse(e.boards[0][0].silenced)

    def test_summon_from_destroyed_identity(self):
        e = _env()
        e.destroyed_cards = [[{
            "name": "亡", "type": "follower", "cost": 2, "atk": 2,
            "hp": 2, "super_evolved": True, "silenced": True,
            "_entered_field": True,
            "effects_v2": {"branches": []}}], []]
        _act(e, {"action_type": "summon_from_destroyed", "value": 1})
        self.assertFalse(e.boards[0][0].super_evolved)
        self.assertFalse(e.boards[0][0].silenced)

    def test_graveyard_recover_spell_no_shadow_deduct(self):
        e = _env(); e.graveyard = [1, 0]
        e.graveyard_cards = [[{"name": "法術", "type": "spell",
                               "cost": 1}], []]
        _act(e, {"action_type": "add_to_hand", "value": 1,
                 "source": "graveyard", "filter_type": "spell"})
        self.assertEqual(e.hands[0][0]["name"], "法術")
        self.assertEqual(e.graveyard[0], 1)

    def test_copy_follower_card_data_independent(self):
        e = _env()
        f = Follower({"name": "原", "type": "follower", "cost": 3,
                      "atk": 2, "hp": 5, "keywords": ["ward"],
                      "effects_v2": {"branches": [],
                                     "keywords": ["ward"]}},
                     summon_sick=False)
        e.boards[0] = [f]
        _act(e, {"action_type": "copy_follower", "value": 1,
                 "target": "chosen_my_follower"})
        clone = e.boards[0][1]
        self.assertIsNot(clone.card_data, f.card_data)
        clone.card_data["atk"] = 99
        self.assertEqual(f.card_data["atk"], 2)


if __name__ == "__main__":
    unittest.main()
