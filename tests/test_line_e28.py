# -*- coding: utf-8 -*-
"""line E28 bane/drain round3."""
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
             a.get("target_count"))
            for b in C(t)["branches"] for a in b["actions"]]

def _fol(n, a, h, kw=()):
    return Follower({"name": n, "type": "follower", "cost": 2, "atk": a,
                     "hp": h, "keywords": list(kw),
                     "effects_v2": {"branches": []}})

class TestE28(unittest.TestCase):
    def test_all_gain_no_remove(self):
        self.assertEqual(_acts("【入場曲】使自己的從者全體獲得【必殺】"),
            [("gain_keyword", "bane", "all_my_followers", None)])
        self.assertEqual(_acts("【入場曲】使敵方從者全體獲得【吸血】"),
            [("gain_keyword", "drain", "all_opp_followers", None)])
        self.assertEqual(_acts("【入場曲】使自己的從者全體失去【必殺】"),
            [("remove_keyword", "bane", "all_my_followers", None)])
        self.assertEqual(_acts("【入場曲】移除敵方從者全體的【吸血】"),
            [("remove_keyword", "drain", "all_opp_followers", None)])

    def test_make_n_gain_chosen(self):
        r = C("【入場曲】使1個自己的從者獲得【必殺】")
        self.assertEqual(r["target_mode"], "my_follower")
        self.assertEqual(_acts("【入場曲】使1個自己的從者獲得【必殺】"),
            [("gain_keyword", "bane", "chosen_my_follower", None)])
        r = C("【入場曲】使1個敵方從者獲得【吸血】")
        self.assertEqual(r["target_mode"], "opp_follower")
        self.assertEqual(_acts("【入場曲】使2個自己的從者獲得【必殺】"),
            [("gain_keyword", "bane", "chosen_my_follower", 2)])

    def test_bane_drain_condition_compile(self):
        b = C("若自己的戰場上有具有【必殺】的從者，則抽1張卡片")["branches"][0]
        self.assertEqual((b["condition_type"], b["condition_metric"],
                          b["condition_threshold"], b["condition_op"]),
                         ("threshold", "my_bane", 1, ">="))
        b = C("若敵方【吸血】從者有2個以上，則抽1張卡片")["branches"][0]
        self.assertEqual((b["condition_metric"], b["condition_threshold"]),
                         ("opp_drain", 2))
        b = C("若敵方戰場上沒有【吸血】從者，則抽1張卡片")["branches"][0]
        self.assertEqual((b["condition_metric"], b["condition_op"]),
                         ("opp_drain", "=="))

    def test_sim_all_gain_and_metric(self):
        e = SVHeadlessEnv([], [], seed=28)
        a, d = _fol("a", 2, 5), _fol("d", 3, 5, ["drain"])
        e.boards = [[a], [d]]
        card = {"name": "x", "type": "follower", "cost": 0, "atk": 0,
                "hp": 0, "effects_v2": C(
                    "【入場曲】使自己的從者全體獲得【必殺】")}
        e.execute_compiled_branches(card, "fanfare", owner=0,
                                    self_follower=a)
        self.assertTrue(a.bane)
        self.assertEqual(e._metric("my_bane", 0), 1)
        self.assertEqual(e._metric("opp_drain", 0), 1)
        self.assertEqual(e._metric("my_drain", 0), 0)

if __name__ == "__main__":
    unittest.main()
