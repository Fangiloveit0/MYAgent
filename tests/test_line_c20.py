# -*- coding: utf-8 -*-
"""線C20：compile 紋章句式二輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

class TestC20(unittest.TestCase):
    def test_remove_all_emblems_side(self):
        for text, side in (
                ("入場曲 使敵方所有紋章消失。", "opp"),
                ("入場曲 使自己的全部紋章消失。", "my"),
                ("入場曲 使所有紋章消失。", None),
                ("入場曲 使雙方全部紋章消失。", None)):
            r = C(text, "測試")
            acts = r["branches"][0]["actions"]
            self.assertEqual(acts[0]["action_type"], "remove_emblems", text)
            self.assertEqual(acts[0].get("side"), side, text)
            self.assertFalse(r["needs_llm"], text)

    def test_single_emblem_vanish_not_clear_all(self):
        r = C("入場曲 使敵方1個紋章消失，抽1張牌。", "測試")
        self.assertTrue(r["needs_llm"])
        self.assertTrue(r["branches"][0].get("partial"))
        self.assertNotIn("remove_emblems",
                         [a["action_type"] for a in r["branches"][0]["actions"]])

    def test_emblem_count_condition(self):
        for text, metric, val, op in (
                ("入場曲 若自己擁有紋章，則抽1張牌。", "my_emblem_count", 1, ">="),
                ("入場曲 若自己擁有2個以上紋章，則抽1張牌。", "my_emblem_count", 2, ">="),
                ("入場曲 自己的紋章數量為2以上時，抽1張牌。", "my_emblem_count", 2, ">="),
                ("入場曲 若敵方擁有紋章，則抽1張牌。", "opp_emblem_count", 1, ">="),
                ("入場曲 敵方紋章數量為1以下時，抽1張牌。", "opp_emblem_count", 1, "<="),
                ("入場曲 若自己沒有紋章，則抽1張牌。", "my_emblem_count", 0, "==")):
            r = C(text, "測試"); br = r["branches"][0]
            self.assertEqual(br["condition_type"], "threshold", text)
            self.assertEqual(br["condition_metric"], metric, text)
            self.assertEqual(br["condition_threshold"], val, text)
            self.assertEqual(br["condition_op"], op, text)
            self.assertFalse(r["needs_llm"], text)

    def test_emblem_countdown_filter(self):
        r = C("入場曲 使自己全部紋章的倒數回合數+1。", "測試")
        act = r["branches"][0]["actions"][0]
        self.assertEqual(act["action_type"], "adjust_countdown")
        self.assertEqual(act["value"], 1)
        self.assertEqual(act.get("filter_name"), "紋章：")
        self.assertFalse(r["needs_llm"])
        r = C("入場曲 使雙方全部紋章倒數-1。", "測試")
        acts = r["branches"][0]["actions"]
        self.assertEqual([a.get("side") for a in acts], [None, "opp"])
        self.assertEqual([a["value"] for a in acts], [-1, -1])

    def test_gain_emblem_not_silently_dropped(self):
        # 定義不在卡文：不生成空紋章，同段收益標 partial
        for text in ("入場曲 抽1張牌，獲得『焦灰紋章』。",
                     "入場曲 獲得紋章『躍進的姊妹』，抽1張牌。"):
            r = C(text, "測試")
            self.assertTrue(r["needs_llm"], text)
            self.assertTrue(r["branches"][0].get("partial"), text)
            self.assertNotIn("gain_emblem",
                             [a["action_type"] for a in r["branches"][0]["actions"]])

if __name__ == "__main__":
    unittest.main()
