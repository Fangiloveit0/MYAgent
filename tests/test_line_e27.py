# -*- coding: utf-8 -*-
"""線E27 守護三輪：條件具有/計數變體、其他自己的授予、
ignore_ward 句式（原誤判自身守護）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _br(text):
    r = C(text, "x", "follower")
    return r, r["branches"][0]


class TestE27(unittest.TestCase):
    def test_ward_condition_has_variant(self):
        for text, metric in (
                ("入場曲 若自己的場上有具有【守護】的從者，則抽1張牌。", "my_ward"),
                ("入場曲 若敵方的場上有具有【守護】的從者，則抽1張牌。", "opp_ward")):
            r, b = _br(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((b["condition_metric"], b["condition_threshold"],
                              b["condition_op"]), (metric, 1, ">="), text)
        r, b = _br("入場曲 若自己的場上沒有具有【守護】的從者，則抽1張牌。")
        self.assertEqual((b["condition_metric"], b["condition_op"]),
                         ("my_ward", "=="))

    def test_ward_condition_counts(self):
        cases = (
            ("入場曲 若敵方場上有2個以下【守護】從者，則抽1張牌。",
             "opp_ward", 2, "<="),
            ("入場曲 若自己的【守護】從者未滿2個，則抽1張牌。",
             "my_ward", 1, "<="),
            ("入場曲 若敵方【守護】從者恰好1個，則抽1張牌。",
             "opp_ward", 1, "=="),
            ("入場曲 若敵方場上有至少2個【守護】從者，則抽1張牌。",
             "opp_ward", 2, ">="),
            ("入場曲 若自己的守護從者數量為1，則抽1張牌。",
             "my_ward", 1, "=="),
            ("入場曲 若自己的場上有2個以上具有【守護】的從者，則抽1張牌。",
             "my_ward", 2, ">="))
        for text, metric, val, op in cases:
            r, b = _br(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((b["condition_metric"],
                              b["condition_threshold"], b["condition_op"]),
                             (metric, val, op), text)

    def test_grant_other_my(self):
        for text in ("入場曲 使其他自己的從者獲得【守護】。",
                     "入場曲 其他自己的從者獲得【守護】。",
                     "入場曲 給予其他自己的從者【守護】。"):
            r, b = _br(text)
            a = b["actions"][0]
            self.assertEqual((a["action_type"], a["target"], a["keyword"]),
                             ("gain_keyword", "all_other_my_followers",
                              "ward"), text)
        r, b = _br("入場曲 使1個其他自己的從者獲得【守護】。")
        self.assertEqual(b["actions"][0]["target"],
                         "chosen_other_my_follower")

    def test_ignore_ward_phrases(self):
        for text in ("攻擊不受守護影響。", "攻擊不受【守護】影響。",
                      "無視守護攻擊。", "此從者攻擊不受【守護】影響。"):
            r = C(text, "x", "follower")
            self.assertTrue(r["ignore_ward"], text)
            self.assertNotIn("ward", r["keywords"], text)
            self.assertFalse(r["needs_llm"], text)
        r = C("【疾馳】攻擊不受【守護】影響。", "x", "follower")
        self.assertEqual(r["keywords"], ["storm"])
        self.assertTrue(r["ignore_ward"])


if __name__ == "__main__":
    unittest.main()
