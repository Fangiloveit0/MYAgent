# -*- coding: utf-8 -*-
"""線E30 守護四輪：其他敵方/我方/裸其他授予與移除（原誤歸
self 或 needs_llm）、關鍵字過濾授予、守護從者引用誤授予自身、
常駐洩漏。"""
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
    return r, r["branches"][0]["actions"]


class TestE30(unittest.TestCase):
    def test_grant_other_opp(self):
        # 其他敵方=敵方全體（來源在自己場），原誤歸 self
        for text in ("入場曲 使其他敵方從者獲得【守護】。",
                     "入場曲 其他敵方從者獲得【守護】。",
                     "入場曲 給予其他敵方從者全體【守護】。",
                     "入場曲 使敵方其他從者全體獲得【守護】。"):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual([(a["action_type"], a["target"],
                               a["keyword"]) for a in acts],
                             [("gain_keyword", "all_opp_followers",
                               "ward")], text)
        r, acts = _acts("入場曲 使1個其他敵方從者獲得【守護】。")
        self.assertEqual(acts[0]["target"], "chosen_opp_follower")
        self.assertEqual(r["target_mode"], "opp_follower")
        self.assertFalse(r["needs_llm"])
        r, acts = _acts("入場曲 使2個其他敵方從者獲得【守護】。")
        self.assertEqual((acts[0]["target"],
                          acts[0].get("target_count")),
                         ("chosen_opp_follower", 2))
        r, acts = _acts("入場曲 使隨機1個其他敵方從者獲得【守護】。")
        self.assertEqual(acts[0]["target"], "random_opp_follower")
        self.assertFalse(r["needs_llm"])

    def test_grant_other_my_and_bare_other(self):
        for text, tgt in (
                ("入場曲 使其他我方從者獲得【守護】。",
                 "all_other_my_followers"),
                ("入場曲 使我方其他從者獲得【守護】。",
                 "all_other_my_followers"),
                ("入場曲 使自己其他從者獲得【守護】。",
                 "all_other_my_followers"),
                ("入場曲 使其他從者獲得【守護】。",
                 "all_other_followers"),
                ("入場曲 使雙方其他從者獲得【守護】。",
                 "all_other_followers"),
                ("入場曲 使1個其他從者獲得【守護】。",
                 "chosen_other_any_follower"),
                ("入場曲 使隨機1個其他從者獲得【守護】。",
                 "random_other_any_follower")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual([(a["action_type"], a["target"])
                              for a in acts],
                             [("gain_keyword", tgt)], text)
        r, acts = _acts("入場曲 使2個其他我方從者獲得【守護】。")
        self.assertEqual((acts[0]["target"],
                          acts[0].get("target_count")),
                         ("chosen_other_my_follower", 2))

    def test_remove_other_no_gain_cancel(self):
        for text, tgt in (
                ("入場曲 使其他敵方從者失去【守護】。",
                 "all_opp_followers"),
                ("入場曲 移除其他敵方從者的【守護】。",
                 "all_opp_followers"),
                ("入場曲 使1個其他敵方從者失去【守護】。",
                 "chosen_opp_follower"),
                ("入場曲 使其他自己的從者失去【守護】。",
                 "all_other_my_followers"),
                ("入場曲 使其他從者失去【守護】。",
                 "all_other_followers"),
                ("入場曲 使1個其他從者失去【守護】。",
                 "chosen_other_any_follower")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual([(a["action_type"], a["target"])
                              for a in acts],
                             [("remove_keyword", tgt)], text)

    def test_filter_keyword_grant_and_reference_guard(self):
        for text, tgt in (
                ("入場曲 使自己的守護從者獲得【必殺】。",
                 "all_my_followers"),
                ("入場曲 使自己的具有【守護】的從者獲得【必殺】。",
                 "all_my_followers"),
                ("入場曲 給予自己的守護從者全體【必殺】。",
                 "all_my_followers"),
                ("入場曲 使敵方守護從者全體獲得【必殺】。",
                 "all_opp_followers")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(r["keywords"], [], text)
            self.assertEqual([(a["action_type"], a["target"],
                               a["keyword"], a.get("filter_keyword"))
                              for a in acts],
                             [("gain_keyword", tgt, "bane", "ward")],
                             text)
        r, acts = _acts("入場曲 使1個自己的守護從者獲得【必殺】。")
        self.assertEqual((acts[0]["target"],
                          acts[0].get("filter_keyword")),
                         ("chosen_my_follower", "ward"))
        self.assertEqual(r["target_mode"], "my_follower")
        # 守護從者全體+1/+1 是引用他者增益，不得誤授予自身守護
        r = C("入場曲 給予自己的守護從者全體+1/+1。", "x", "follower")
        self.assertTrue(r["needs_llm"])
        self.assertNotIn("gain_keyword",
                         [a["action_type"] for b in r["branches"]
                          for a in b["actions"]])
        # 自身授予不受守衛影響
        r, acts = _acts("入場曲 獲得【守護】。")
        self.assertEqual(acts[0]["target"], "self")
        r, acts = _acts("入場曲 給予自己【疾馳】。")
        self.assertEqual((acts[0]["target"], acts[0]["keyword"]),
                         ("self", "storm"))

    def test_sim_other_and_filter_grant(self):
        e = SVHeadlessEnv([], [], seed=30)
        src = _card("s", branches=C(
            "入場曲 使其他從者獲得【守護】。", "x",
            "follower")["branches"])
        mine = [Follower(src), Follower(_card("a"))]
        foe = [Follower(_card("c"))]
        e.boards = [mine, foe]; e.hands = [[], []]; e.active = 0
        e.execute_compiled_branches(src, "fanfare", owner=0,
                                    self_follower=mine[0])
        self.assertEqual([f.ward for f in mine], [False, True])
        self.assertEqual([f.ward for f in foe], [True])
        e2 = SVHeadlessEnv([], [], seed=30)
        mine2 = [Follower(_card("w", ["ward"])),
                 Follower(_card("p"))]
        e2.boards = [mine2, []]; e2.hands = [[], []]; e2.active = 0
        src2 = _card("s2", branches=C(
            "入場曲 使自己的守護從者獲得【必殺】。", "x",
            "follower")["branches"])
        e2.execute_compiled_branches(src2, "fanfare", owner=0)
        self.assertEqual([(f.ward, f.bane) for f in mine2],
                         [(True, True), (False, False)])


if __name__ == "__main__":
    unittest.main()
