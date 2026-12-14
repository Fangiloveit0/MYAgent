# -*- coding: utf-8 -*-
"""線E25 威壓二輪稽核。"""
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


class TestE25(unittest.TestCase):
    def test_intimidate_condition(self):
        for text, metric, thr in (
                ("入場曲：若自己的場上有【威壓】從者，則抽1張牌。",
                 "my_intimidate", 1),
                ("入場曲：若敵方的場上沒有【威壓】從者，則抽1張牌。",
                 "opp_intimidate", 0),
                ("入場曲：自己的場上有2個以上【威壓】從者時，抽1張牌。",
                 "my_intimidate", 2),
                ("入場曲：敵方的【威壓】從者為2個以上時，抽1張牌。",
                 "opp_intimidate", 2)):
            r = C(text)
            self.assertFalse(r["needs_llm"], text)
            b = r["branches"][0]
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_threshold"]),
                ("threshold", metric, thr), text)

    def test_intimidate_metric_counts(self):
        e = SVHeadlessEnv([], [], seed=25)
        e.boards = [[Follower(_card("a", ["intimidate"])),
                     Follower(_card("b", ["intimidate"])),
                     Follower(_card("c"))],
                    [Follower(_card("d", ["intimidate"]))]]
        self.assertEqual(e._metric("my_intimidate", 0), 2)
        self.assertEqual(e._metric("opp_intimidate", 0), 1)
        e.boards[0][0].hp = 0
        self.assertEqual(e._metric("my_intimidate", 0), 1)

    def test_gain_random_and_other_my(self):
        for text, tgt in (
                ("入場曲：隨機給予1個敵方從者【威壓】。",
                 "random_opp_follower"),
                ("入場曲：隨機使1個自己的從者獲得【威壓】。",
                 "random_my_follower"),
                ("入場曲：給予自己的其他全體從者【威壓】。",
                 "all_other_my_followers"),
                ("入場曲：自己的其他全體從者獲得【威壓】。",
                 "all_other_my_followers")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(
                [(a["action_type"], a.get("target")) for a in acts],
                [("gain_keyword", tgt)], text)
        r, acts = _acts("入場曲：給予敵方的其他全體從者【威壓】。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts, [])

    def test_remove_variants_not_inverted(self):
        for text, tgt in (
                ("入場曲：使全體從者失去【威壓】。", "all_followers"),
                ("入場曲：使雙方全體從者失去【威壓】。", "all_followers"),
                ("入場曲：使敵方的從者全體失去【威壓】。",
                 "all_opp_followers"),
                ("入場曲：使敵方全體從者失去【威壓】。",
                 "all_opp_followers"),
                ("入場曲：使自己的全體從者失去【威壓】。",
                 "all_my_followers"),
                ("入場曲：使自己的其他全體從者失去【威壓】。",
                 "all_other_my_followers"),
                ("入場曲：隨機使1個敵方從者失去【威壓】。",
                 "random_opp_follower")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(
                [(a["action_type"], a.get("target")) for a in acts],
                [("remove_keyword", tgt)], text)
        r, acts = _acts("入場曲：使2個敵方從者失去【威壓】。")
        self.assertEqual(
            [(a["action_type"], a.get("target"),
              a.get("target_count")) for a in acts],
            [("remove_keyword", "chosen_opp_follower", 2)])

    def test_remove_all_sim_execution(self):
        e = SVHeadlessEnv([], [], seed=25)
        src = Follower(_card("src"))
        mine = Follower(_card("mine", ["intimidate"]))
        foe = Follower(_card("foe", ["intimidate"]))
        src.card_data["effects_v2"]["branches"] = [{
            "trigger": "fanfare", "actions": [{
                "action_type": "remove_keyword",
                "keyword": "intimidate", "target": "all_followers"}]}]
        e.boards = [[src, mine], [foe]]
        e.hands = [[], []]
        e.execute_compiled_branches(
            src.card_data, "fanfare", owner=0, self_follower=src)
        self.assertFalse(mine.intimidate)
        self.assertFalse(foe.intimidate)


if __name__ == "__main__":
    unittest.main()
