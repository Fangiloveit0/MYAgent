# -*- coding: utf-8 -*-
"""線E32 疾馳突進四輪：疾馳/突進條件 metric（E29 未合併
重做）、過濾授予/失去原誤歸 self 或 needs_llm、雙方從者
全體授予/失去、和並列第二關鍵字與光環句式常駐洩漏。"""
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


def _card(name, kw=None, branches=None):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 3, "keywords": kw or [],
            "effects_v2": {"keywords": kw or [],
                           "branches": branches or []}}


def _acts(text):
    r = C(text, "x", "follower")
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestE32(unittest.TestCase):
    def test_storm_rush_condition(self):
        for text, metric, thr, op in (
                ("入場曲 若自己的戰場上有具有【疾馳】的從者，"
                 "則抽1張牌。", "my_storm", 1, ">="),
                ("入場曲 若敵方戰場上有具有【突進】的從者，"
                 "則抽1張牌。", "opp_rush", 1, ">="),
                ("入場曲 若自己的疾馳從者有2個以上，則抽1張牌。",
                 "my_storm", 2, ">="),
                ("入場曲 若敵方的突進從者數量為2個以上，"
                 "則抽1張牌。", "opp_rush", 2, ">="),
                ("入場曲 若自己的戰場上沒有具有【疾馳】的從者，"
                 "則抽1張牌。", "my_storm", 0, "=="),
                ("入場曲 若自己的突進從者為1個以下，則抽1張牌。",
                 "my_rush", 1, "<=")):
            r = C(text, "x", "follower")
            self.assertFalse(r["needs_llm"], text)
            b = r["branches"][0]
            self.assertEqual((b["condition_metric"],
                              b["condition_threshold"],
                              b["condition_op"]),
                             (metric, thr, op), text)

    def test_sim_storm_rush_metric(self):
        e = SVHeadlessEnv([], [], seed=32)
        mine = [Follower(_card("s", ["storm"])),
                Follower(_card("r", ["rush"])),
                Follower(_card("p"))]
        e.boards = [mine, [Follower(_card("o", ["storm"]))]]
        e.hands = [[], []]; e.active = 0
        self.assertEqual(e._metric("my_storm", 0), 1)
        self.assertEqual(e._metric("my_rush", 0), 1)
        self.assertEqual(e._metric("opp_storm", 0), 1)
        self.assertEqual(e._metric("opp_rush", 0), 0)
        mine[2].apply_keyword("storm", "")
        self.assertEqual(e._metric("my_storm", 0), 2)
        mine[0].remove_keyword("storm")
        self.assertEqual(e._metric("my_storm", 0), 1)

    def test_filtered_grant_not_self(self):
        for text, tgt, fkey, fval in (
                ("入場曲 使自己的已進化從者全體獲得【疾馳】。",
                 "all_my_followers", "filter_evolved", 1),
                ("入場曲 使1個自己的未進化從者獲得【突進】。",
                 "chosen_my_follower", "filter_evolved", 0),
                ("入場曲 使自己的精靈從者全體獲得【疾馳】。",
                 "all_my_followers", "filter_class_id", 1),
                ("入場曲 使自己的費用3以下的從者全體獲得【疾馳】。",
                 "all_my_followers", "filter_cost_max", 3),
                ("入場曲 使自己攻擊力3以下的從者全體獲得【疾馳】。",
                 "all_my_followers", "filter_atk_max", 3),
                ("入場曲 使自己的機械從者全體獲得【疾馳】。",
                 "all_my_followers", "filter_trait", "機械"),
                ("入場曲 使自己具有「機械」特徵的從者全體"
                 "獲得【疾馳】。",
                 "all_my_followers", "filter_trait", "機械")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(len(acts), 1, text)
            self.assertEqual(acts[0]["target"], tgt, text)
            self.assertEqual(acts[0].get(fkey), fval, text)

    def test_both_sides_and_filtered_remove(self):
        r, acts = _acts("入場曲 使雙方從者全體獲得【疾馳】。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([(a["action_type"], a["target"])
                          for a in acts],
                         [("gain_keyword", "all_followers")])
        r, acts = _acts("入場曲 使雙方從者全體失去【突進】。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([(a["action_type"], a["target"])
                          for a in acts],
                         [("remove_keyword", "all_followers")])
        for text, tgt, fkey, fval in (
                ("入場曲 使敵方的已進化從者全體失去【疾馳】。",
                 "all_opp_followers", "filter_evolved", 1),
                ("入場曲 使1個敵方的未進化從者失去【突進】。",
                 "chosen_opp_follower", "filter_evolved", 0),
                ("入場曲 使敵方的精靈從者全體失去【疾馳】。",
                 "all_opp_followers", "filter_class_id", 1)):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(acts[0]["target"], tgt, text)
            self.assertEqual(acts[0].get(fkey), fval, text)

    def test_no_innate_leak(self):
        for text in ("入場曲 使自己的從者全體獲得【疾馳】和【突進】。",
                     "入場曲 使自己的從者全體獲得【疾馳】和【守護】。",
                     "入場曲 使1個自己的從者獲得【疾馳】和【突進】。"):
            r, acts = _acts(text)
            self.assertEqual(r["keywords"], [], text)
            self.assertEqual(len(acts), 2, text)
        r = C("自己的從者全體具有【疾馳】。入場曲 抽1張牌。",
              "x", "follower")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["keywords"], [])
        r = C("【疾馳】自己的其他從者具有【突進】。",
              "x", "follower")
        self.assertEqual(r["keywords"], ["storm"])
        r = C("【疾馳】", "x", "follower")
        self.assertEqual(r["keywords"], ["storm"])

    def test_sim_filtered_grant(self):
        e = SVHeadlessEnv([], [], seed=32)
        evo = Follower(_card("e")); evo.evolved = True
        plain = Follower(_card("p"))
        e.boards = [[evo, plain], []]; e.hands = [[], []]
        e.active = 0
        src = _card("s", branches=C(
            "入場曲 使自己的已進化從者全體獲得【疾馳】。",
            "x", "follower")["branches"])
        e.execute_compiled_branches(src, "fanfare", owner=0)
        self.assertEqual([f._storm_rush_state()[0]
                          for f in (evo, plain)],
                         [True, False])


if __name__ == "__main__":
    unittest.main()
