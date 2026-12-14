# -*- coding: utf-8 -*-
"""線E12 進化/超進化監視：ally_super/opp 分派+編譯標記。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from compile_effects_llm import compile_with_local_heuristic  # noqa


def card(name, branches=None):
    return {"name": name, "type": "follower", "cost": 3, "atk": 2,
            "hp": 2, "effects_v2": {"branches": branches or []}}


def watcher(trigger):
    return Follower(card("W", [{"trigger": trigger,
                                "condition_type": "none",
                                "actions": [{"action_type": "heal",
                                             "value": 1}]}]))


class TestE12(unittest.TestCase):
    def env(self):
        e = SVHeadlessEnv([], [], seed=12)
        e.turn = 7; e.active = 0; e.hp = [10, 10]
        e.cur_pp = [10, 10]; e.max_pp = [10, 10]
        return e

    def test_point_super_fires_ally_and_opp_super_watchers(self):
        e = self.env()
        e.boards[0] = [Follower(card("E")), watcher("ally_super_evolved")]
        e.boards[1] = [watcher("opp_super_evolved"),
                       watcher("opp_evolved")]
        e.step(122)
        self.assertEqual(e.hp, [11, 12])  # ally_super + opp_super/opp

    def test_point_evolve_no_super_watcher(self):
        e = self.env()
        e.boards[0] = [Follower(card("E")), watcher("ally_super_evolved")]
        e.boards[1] = [watcher("opp_evolved")]
        e.step(117)
        self.assertEqual(e.hp, [10, 11])

    def test_effect_super_fires_watchers_not_bracket(self):
        e = self.env()
        f = Follower(card("E", [{"trigger": "super_evolve",
                                 "condition_type": "none",
                                 "actions": [{"action_type": "draw",
                                              "value": 1}]}]))
        e.boards[0] = [f, watcher("ally_super_evolved")]
        e.boards[1] = [watcher("opp_super_evolved")]
        e.decks[0] = [card("D")]
        e.execute_compiled_branches(
            card("S", [{"trigger": "fanfare", "condition_type": "none",
                        "actions": [{"action_type":
                                     "super_evolve_follower",
                                     "target": "chosen_my_follower"}]}]),
            trigger="fanfare", owner=0)
        self.assertEqual(e.hp, [11, 11])
        self.assertEqual(len(e.hands[0]), 0)  # 括號不觸發

    def test_compile_markers(self):
        for text, trig, other in [
                ("自己的從者進化時，回復自己的主戰者1點生命。",
                 "ally_evolved", False),
                ("自己的其他從者超進化時，回復自己的主戰者1點生命。",
                 "ally_super_evolved", True),
                ("敵方從者進化時，回復自己的主戰者1點生命。",
                 "opp_evolved", False),
                ("敵方從者超進化時，回復自己的主戰者1點生命。",
                 "opp_super_evolved", False)]:
            out = compile_with_local_heuristic(text)
            brs = [b for b in out.get("branches", [])
                   if b.get("trigger") == trig]
            self.assertTrue(brs, (text, out))
            self.assertEqual(bool(brs[0].get("event_other")), other)


if __name__ == "__main__":
    unittest.main()
