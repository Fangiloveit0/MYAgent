# -*- coding: utf-8 -*-
"""線E22 守護二輪：全體語序授予/移除、多指定、己方守護條件、
常駐洩漏、破壞關鍵字過濾、metric 計數、mask 過濾泛化。"""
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


def _act(text):
    return C(text, "x", "follower")["branches"][0]["actions"][0]


class TestE22(unittest.TestCase):
    def test_grant_all_word_order(self):
        for text, tgt in (
                ("入場曲 給予自己的從者全體【守護】。", "all_my_followers"),
                ("入場曲 自己的從者全體獲得【守護】。", "all_my_followers"),
                ("入場曲 給予我方從者全體【守護】。", "all_my_followers"),
                ("入場曲 給予敵方從者全體【守護】。", "all_opp_followers"),
                ("入場曲 敵方從者全體獲得【守護】。", "all_opp_followers")):
            a = _act(text)
            self.assertEqual((a["action_type"], a["keyword"], a["target"]),
                             ("gain_keyword", "ward", tgt), text)

    def test_grant_multi_chosen(self):
        a = _act("入場曲 給予2個自己的從者【守護】。")
        self.assertEqual((a["target"], a.get("target_count")),
                         ("chosen_my_follower", 2))
        a = _act("入場曲 給予2個敵方從者【守護】。")
        self.assertEqual((a["target"], a.get("target_count")),
                         ("chosen_opp_follower", 2))

    def test_remove_all_word_order(self):
        for text, tgt in (
                ("入場曲 使敵方從者全體失去【守護】。", "all_opp_followers"),
                ("入場曲 使自己的從者全體失去【守護】。", "all_my_followers")):
            a = _act(text)
            self.assertEqual((a["action_type"], a["target"]),
                             ("remove_keyword", tgt), text)

    def test_ward_conditions(self):
        for text, metric, thr, op in (
                ("入場曲 若自己的場上有守護從者，抽1張牌。", "my_ward", 1, ">="),
                ("入場曲 若自己場上有【守護】從者，抽1張牌。", "my_ward", 1, ">="),
                ("入場曲 若自己的場上沒有守護從者，抽1張牌。", "my_ward", 0, "=="),
                ("入場曲 若敵方場上沒有【守護】從者，抽1張牌。", "opp_ward", 0, "=="),
                ("入場曲 若自己的守護從者為2個以上，抽1張牌。", "my_ward", 2, ">="),
                ("入場曲 若敵方守護從者為2個以上，抽1張牌。", "opp_ward", 2, ">=")):
            r = C(text, "x", "follower")
            b = r["branches"][0]
            self.assertEqual(
                (b["condition_type"], b["condition_metric"],
                 b["condition_threshold"], b["condition_op"]),
                ("threshold", metric, thr, op), text)
            self.assertEqual(r["keywords"], [], text)
            self.assertFalse(r["needs_llm"], text)

    def test_static_keyword_reference_not_own(self):
        self.assertEqual(C("【守護】", "x", "follower")["keywords"],
                         ["ward"])
        for text in ("入場曲 破壞1個敵方守護從者。",
                     "入場曲 召喚1個【守護】的從者。"):
            self.assertEqual(C(text, "x", "follower")["keywords"], [],
                             text)

    def test_destroy_keyword_filter(self):
        for text, tgt in (
                ("入場曲 破壞1個具有【守護】的敵方從者。",
                 "chosen_opp_follower"),
                ("入場曲 破壞1個敵方守護從者。", "chosen_opp_follower"),
                ("入場曲 破壞1個守護從者。", "chosen_any_follower")):
            a = _act(text)
            self.assertEqual((a["target"], a.get("filter_keyword")),
                             (tgt, "ward"), text)

    def test_metric_counts_and_condition_executes(self):
        e = SVHeadlessEnv([], [], seed=22)
        e.boards = [[Follower(_card("w1", ["ward"])),
                     Follower(_card("w2", ["ward"])),
                     Follower(_card("n"))], []]
        e.hands = [[], []]; e.active = 0
        self.assertEqual(e._metric("my_ward", 0), 2)
        self.assertEqual(e._metric("opp_ward", 0), 0)
        for thr, expect in ((2, 1), (3, 0)):
            e.hands = [[], []]
            e.decks = [[_card("d")], []]
            src = _card("s", branches=[{
                "trigger": "fanfare", "condition_type": "threshold",
                "condition_metric": "my_ward",
                "condition_threshold": thr, "condition_op": ">=",
                "actions": [{"action_type": "draw", "value": 1}]}])
            e.execute_compiled_branches(src, "fanfare", owner=0)
            self.assertEqual(len(e.hands[0]), expect, thr)

    def test_grant_remove_all_execute(self):
        e = SVHeadlessEnv([], [], seed=22)
        mine = [Follower(_card("a")), Follower(_card("b"))]
        foe = [Follower(_card("c", ["ward"]))]
        e.boards = [mine, foe]; e.hands = [[], []]; e.active = 0
        src = _card("s", branches=C(
            "入場曲 給予自己的從者全體【守護】。", "x",
            "follower")["branches"])
        e.execute_compiled_branches(src, "fanfare", owner=0)
        self.assertTrue(all(f.ward for f in mine))
        src2 = _card("s2", branches=C(
            "入場曲 使敵方從者全體失去【守護】。", "x",
            "follower")["branches"])
        e.execute_compiled_branches(src2, "fanfare", owner=0)
        self.assertFalse(foe[0].ward)

    def test_mask_keyword_filter_generic(self):
        e = SVHeadlessEnv([], [], seed=22)
        spell = {"name": "s", "type": "spell", "cost": 1,
                 "effects_v2": {"target_mode": "opp_follower",
                                "branches": [{
                                    "trigger": "fanfare",
                                    "actions": [{
                                        "action_type":
                                            "destroy_opp_follower",
                                        "target": "chosen_opp_follower",
                                        "filter_keyword": "bane"}]}]}}
        e.hands = [[spell], []]
        e.boards = [[], [Follower(_card("plain")),
                          Follower(_card("bane", ["bane"]))]]
        e.active = 0; e.cur_pp = [10, 10]; e.turn = 8
        mask = e.get_legal_mask()
        self.assertEqual(mask[2], 0.0)
        self.assertEqual(mask[3], 1.0)


if __name__ == "__main__":
    unittest.main()
