# -*- coding: utf-8 -*-
"""線C10：破壞 destroy 全流程含抗破壞稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=10)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.hp = [20, 20]; e.turn = 8; e.active = 0
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    return e


def _f(name, kw=(), branches=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": 2, "hp": 5, "keywords": list(kw),
                     "effects_v2": {"branches": list(branches),
                                    "keywords": list(kw)}},
                    summon_sick=False)


def _act(e, a, owner=0, **kw):
    e.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [a]}]}},
        trigger="fanfare", owner=owner, **kw)


class TestC10(unittest.TestCase):
    def test_destroy_all_amulets_both_sides(self):
        e = _env()
        e._enter_amulet_entity(0, {"name": "我符", "type": "amulet",
                                   "cost": 1, "effects_v2": {"branches": []}})
        e._enter_amulet_entity(1, {"name": "敵符", "type": "amulet",
                                   "cost": 1, "effects_v2": {"branches": []}})
        _act(e, {"action_type": "destroy_amulet",
                 "target": "all_followers", "value": 1})
        self.assertEqual(e.amulet_count, [0, 0])
        self.assertEqual(e.amulet_entities, [[], []])

    def test_destroy_all_followers_respects_cannot(self):
        e = _env()
        e.boards[1] = [_f("a"),
                       _f("b", kw=["cannot_be_destroyed_by_effects"]),
                       _f("c")]
        _act(e, {"action_type": "destroy_follower",
                 "target": "all_opp_followers", "value": 1})
        self.assertEqual([x.name for x in e.boards[1]], ["b"])
        self.assertEqual(e.graveyard, [0, 2])

    def test_destroy_self_cannot_blocked_silence_unlocks(self):
        e = _env()
        s = _f("s", kw=["cannot_be_destroyed_by_effects"])
        e.boards[1] = [s]
        _act(e, {"action_type": "destroy_opp_follower",
                 "target": "chosen_opp_follower", "value": 1})
        self.assertEqual(len(e.boards[1]), 1)
        _act(e, {"action_type": "silence",
                 "target": "chosen_opp_follower", "value": 1})
        _act(e, {"action_type": "destroy_opp_follower",
                 "target": "chosen_opp_follower", "value": 1})
        self.assertEqual(e.boards[1], [])

    def test_destroy_vanish_on_leave_no_graveyard(self):
        e = _env()
        s = _f("怨靈"); s.vanish_on_leave = True
        e.boards[1] = [s]
        _act(e, {"action_type": "destroy_opp_follower",
                 "target": "chosen_opp_follower", "value": 1})
        self.assertEqual(e.boards[1], [])
        self.assertEqual(e.graveyard, [0, 0])
        self.assertEqual(e.destroyed_followers, [[], []])


if __name__ == "__main__":
    unittest.main()
