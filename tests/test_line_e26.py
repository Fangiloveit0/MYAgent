# -*- coding: utf-8 -*-
"""線E26 潛行二輪稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _card(name, kw=None):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 3, "keywords": kw or [],
            "effects_v2": {"keywords": kw or [], "branches": []}}


def _acts(text):
    r = C(text)
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestE26(unittest.TestCase):
    def test_ambush_condition(self):
        for text, metric, thr in (
                ("入場曲：若自己的場上有【潛行】從者，則抽1張牌。",
                 "my_ambush", 1),
                ("入場曲：若敵方的場上沒有【潛行】從者，則抽1張牌。",
                 "opp_ambush", 0),
                ("入場曲：自己的場上有2個以上【潛行】從者時，抽1張牌。",
                 "my_ambush", 2),
                ("入場曲：敵方的【潛行】從者為2個以上時，抽1張牌。",
                 "opp_ambush", 2),
                ("入場曲：若自己的場上有【潛伏】從者，則抽1張牌。",
                 "my_ambush", 1),
                ("入場曲：若自己的場上沒有【潛行】從者，則抽1張牌。",
                 "my_ambush", 0)):
            r = C(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertNotIn("ambush", r["keywords"], text)
            b = r["branches"][0]
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_threshold"]),
                ("threshold", metric, thr), text)

    def test_ambush_metric_counts(self):
        e = SVHeadlessEnv([], [], seed=26)
        e.boards = [[Follower(_card("a", ["ambush"])),
                     Follower(_card("b", ["ambush"])),
                     Follower(_card("c"))],
                    [Follower(_card("d", ["ambush"]))]]
        self.assertEqual(e._metric("my_ambush", 0), 2)
        self.assertEqual(e._metric("opp_ambush", 0), 1)
        e.boards[0][0].hp = 0
        self.assertEqual(e._metric("my_ambush", 0), 1)
        e.boards[0][1].lose_ambush()
        self.assertEqual(e._metric("my_ambush", 0), 0)

    def test_faith_split_loses_ambush(self):
        e = SVHeadlessEnv([], [], seed=0)
        e.faith_count = [10, 0]; e.hp = [10, 20]
        f = Follower(_card("f", ["ambush"]))
        e.boards = [[f], []]; e.hands = [[], []]
        c = {"name": "x", "type": "follower", "cost": 0,
             "atk": 0, "hp": 0,
             "effects_v2": {"branches": [{
                 "trigger": "fanfare", "actions": [
                     {"action_type": "faith_random_split"}]}]}}
        e.execute_compiled_branches(c, "fanfare", owner=0,
                                    self_follower=f)
        self.assertLess(e.hp[1], 20)
        self.assertFalse(f.ambush)


if __name__ == "__main__":
    unittest.main()
