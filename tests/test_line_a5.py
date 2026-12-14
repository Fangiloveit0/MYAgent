# -*- coding: utf-8 -*-
"""線A5：守護/潛行/威嚇攻擊合法性。"""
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
    e.active = 0; e.turn = 5; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    return e


def _f(name, kw=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": 2, "hp": 5, "keywords": list(kw),
                     "effects_v2": {"branches": [],
                                    "keywords": list(kw)}},
                    summon_sick=False)


class TestWardAmbushIntimidate(unittest.TestCase):
    def test_dead_ward_does_not_block(self):
        e = _env(); e.boards[0] = [_f("a")]
        w = _f("w", ["ward"]); w.hp = 0
        e.boards[1] = [w, _f("x")]
        m = e.get_legal_mask()
        self.assertEqual((m[127], m[128], m[129]), (1, 0, 1))

    def test_dead_attacker_cannot_attack(self):
        e = _env(); a = _f("a"); a.hp = 0
        e.boards[0] = [a]; e.boards[1] = [_f("x")]
        m = e.get_legal_mask()
        self.assertEqual((m[127], m[128]), (0, 0))

    def test_ambush_intimidate_ward_not_forcing(self):
        for kw in (["ward", "ambush"], ["ward", "intimidate"],
                   ["ward", "cannot_be_attacked"]):
            e = _env(); e.boards[0] = [_f("a")]
            e.boards[1] = [_f("w", kw), _f("x")]
            m = e.get_legal_mask()
            self.assertEqual((m[127], m[128], m[129]), (1, 0, 1))

    def test_ignore_ward_and_ambush_loss(self):
        e = _env(); e.boards[0] = [_f("a", ["ignore_ward"])]
        e.boards[1] = [_f("w", ["ward"]), _f("x")]
        m = e.get_legal_mask()
        self.assertEqual((m[127], m[129]), (1, 1))
        e = _env(); a = _f("a", ["ambush"])
        e.boards[0] = [a]; e.boards[1] = [_f("x")]
        e.step(127)
        self.assertFalse(a.ambush)


if __name__ == "__main__":
    unittest.main()
