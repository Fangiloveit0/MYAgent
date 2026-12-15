# -*- coding: utf-8 -*-
"""line E31 bane/drain round4."""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C
from module_2_simulator import SVHeadlessEnv, Follower

def _acts(t):
    return [(a["action_type"], a.get("keyword"), a.get("target"),
             a.get("target_count"), a.get("filter_keyword"))
            for b in C(t)["branches"] for a in b["actions"]]

def _fol(n, a, h, kw=()):
    return Follower({"name": n, "type": "follower", "cost": 2, "atk": a,
                     "hp": h, "keywords": list(kw),
                     "effects_v2": {"branches": []}})

class TestE31(unittest.TestCase):
    def test_condition_subject_has_and_exists(self):
        for text, metric in (
                ("若自己的從者具有【必殺】，則抽1張卡片", "my_bane"),
                ("若敵方的從者具有【吸血】，則抽1張卡片", "opp_drain"),
                ("若自己的戰場上存在具有【必殺】的從者，則抽1張卡片",
                 "my_bane"),
                ("若自己的戰場上存在【吸血】從者，則抽1張卡片",
                 "my_drain")):
            r = C(text)
            b = r["branches"][0]
            self.assertEqual((b["condition_metric"],
                              b["condition_threshold"],
                              b["condition_op"]), (metric, 1, ">="), text)
            self.assertEqual(r["keywords"], [], text)
            self.assertFalse(r["needs_llm"], text)
        b = C("若自己的吸血從者恰好為1個，則抽1張卡片")["branches"][0]
        self.assertEqual((b["condition_metric"], b["condition_op"]),
                         ("my_drain", "=="))
        self.assertEqual(C("必殺")["keywords"], ["bane"])

    def test_random_remove_not_chosen_or_gain(self):
        self.assertEqual(
            _acts("【入場曲】隨機移除1個敵方從者的【必殺】"),
            [("remove_keyword", "bane", "random_opp_follower",
              None, None)])
        self.assertEqual(
            _acts("【入場曲】移除隨機1個敵方從者的【必殺】"),
            [("remove_keyword", "bane", "random_opp_follower",
              None, None)])
        self.assertEqual(
            _acts("【入場曲】隨機移除2個自己的從者的【吸血】"),
            [("remove_keyword", "drain", "random_my_follower",
              2, None)])
        r = C("【入場曲】移除1個敵方從者的【必殺】")
        self.assertEqual(r["target_mode"], "opp_follower")
        self.assertEqual(
            _acts("【入場曲】隨機給予1個自己的從者【必殺】"),
            [("gain_keyword", "bane", "random_my_follower",
              None, None)])

    def test_all_keyword_filter_damage(self):
        for text in ("【入場曲】給予全部具有【必殺】的敵方從者3點傷害",
                     "【入場曲】給予敵方具有【必殺】的從者全體3點傷害",
                     "【入場曲】給予敵方必殺從者全體3點傷害"):
            r = C(text)
            self.assertEqual(r["target_mode"], "none", text)
            self.assertEqual(
                [(a["action_type"], a.get("target"),
                  a.get("filter_keyword"), a.get("value"))
                 for b in r["branches"] for a in b["actions"]],
                [("dmg_all_opp", "all_opp_followers", "bane", 3)], text)

    def test_sim_all_filter_damage_only_bane(self):
        e = SVHeadlessEnv([], [], seed=31)
        src = _fol("src", 2, 5)
        bane_f = _fol("b", 3, 5, ["bane"])
        plain = _fol("p", 3, 5)
        e.boards = [[src], [bane_f, plain]]
        card = {"name": "x", "type": "follower", "cost": 0, "atk": 0,
                "hp": 0, "effects_v2": C(
                    "【入場曲】給予全部具有【必殺】的敵方從者3點傷害")}
        e.execute_compiled_branches(card, "fanfare", owner=0,
                                    self_follower=src)
        self.assertEqual(bane_f.hp, 2)
        self.assertEqual(plain.hp, 5)

if __name__ == "__main__":
    unittest.main()
