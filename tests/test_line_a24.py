# -*- coding: utf-8 -*-
"""線A24：compile 變身句式二輪稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _acts(text):
    r = C(text, "測試")
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestA24(unittest.TestCase):
    def test_random_and_multi_not_dropped(self):
        r, acts = _acts("入場曲 抽1張牌，使隨機2個敵方從者變身為1/1的青蛙。")
        self.assertFalse(r["needs_llm"])
        tr = [a for a in acts if a["action_type"] == "transform_follower"]
        self.assertEqual(len(tr), 1)
        self.assertEqual(tr[0]["target"], "random_opp_follower")
        self.assertEqual(tr[0]["target_count"], 2)
        r, acts = _acts("入場曲 使2個敵方從者變身為1/1的青蛙。")
        self.assertEqual(acts[0]["target"], "chosen_opp_follower")
        self.assertEqual(acts[0]["target_count"], 2)
        r, acts = _acts("入場曲 使隨機1個自己的從者變身為2/2的士兵。")
        self.assertEqual(acts[0]["target"], "random_my_follower")

    def test_other_and_word_order(self):
        for text in ("入場曲 使其他1個從者變身為4/4的壯麗大神隼。",
                     "入場曲 使1個其他從者變身為4/4的壯麗大神隼。"):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(acts[0]["target"],
                             "chosen_other_any_follower", text)
        for text, tgt, mode in (
                ("入場曲 將1個敵方從者變身為1/1的青蛙。",
                 "chosen_opp_follower", "opp_follower"),
                ("入場曲 使敵方的1個從者變身為1/1的青蛙。",
                 "chosen_opp_follower", "opp_follower"),
                ("入場曲 使1個我方從者變身為3/3的士兵。",
                 "chosen_my_follower", "my_follower"),
                ("入場曲 使自己的1個從者變身為2/2的士兵。",
                 "chosen_my_follower", "my_follower")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(acts[0]["target"], tgt, text)
            self.assertEqual(r["target_mode"], mode, text)

    def test_all_and_named(self):
        for text, tgt in (
                ("入場曲 敵方全體從者變身為1/1的青蛙。",
                 "all_opp_followers"),
                ("入場曲 使全體自己的從者變身為2/2的士兵。",
                 "all_my_followers"),
                ("入場曲 使所有其他從者變身為1/1的青蛙。",
                 "all_other_followers"),
                ("入場曲 使自己的其他全體從者變身為2/2的士兵。",
                 "all_other_my_followers")):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(acts[0]["target"], tgt, text)
        r, acts = _acts("入場曲 使敵方全體從者變身為「青蛙」。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts[0]["target"], "all_opp_followers")
        r, acts = _acts("入場曲 抽1張牌，自身變身為「破滅的創造物α」。")
        self.assertFalse(r["needs_llm"])
        tr = [a for a in acts if a["action_type"] == "transform_follower"]
        self.assertEqual((tr[0]["target"], tr[0]["value"],
                          tr[0]["hp_value"]), ("self", 3, 5))

    def test_multiple_and_keyword(self):
        r, acts = _acts(
            "入場曲 使1個敵方從者變身為1/1的青蛙，"
            "使1個自己的從者變身為2/2的士兵。")
        tr = [a for a in acts if a["action_type"] == "transform_follower"]
        self.assertEqual([a["target"] for a in tr],
                         ["chosen_opp_follower", "chosen_my_follower"])
        r, acts = _acts(
            "入場曲 使1個敵方從者變身為1/1且擁有【守護】的青蛙。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts[0]["keyword"], "ward")
        self.assertEqual(acts[0]["token_name"], "青蛙")
        r, acts = _acts(
            "入場曲 使1個敵方從者變身為1/1且擁有【守護】與【疾馳】的青蛙。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts[0]["keyword"], "ward")


if __name__ == "__main__":
    unittest.main()
