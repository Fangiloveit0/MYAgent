# -*- coding: utf-8 -*-
"""線H30 入場曲三輪：雙觸發標頭/信仰條件句式。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def branches(text):
    r = C(text, "測試", "follower")
    return [(b.get("trigger"), b.get("condition_type"),
             b.get("condition_threshold")) for b in r.get("branches", [])], \
        r.get("needs_llm"), r.get("target_mode")

class TestH30(unittest.TestCase):
    def test_dual_trigger_header(self):
        for t in ("【入場曲】【謝幕曲】抽1張卡片。",
                  "入場曲/謝幕曲 抽1張卡片。",
                  "入場曲・謝幕曲 抽1張卡片。",
                  "入場曲 謝幕曲 抽1張卡片。"):
            self.assertEqual(branches(t),
                             ([("fanfare", "none", 0),
                               ("last_words", "none", 0)], False, "none"))
        self.assertEqual(branches("【謝幕曲】【入場曲】抽1張卡片。")[0],
                         [("last_words", "none", 0),
                          ("fanfare", "none", 0)])
        self.assertEqual(branches("【進化時】【超進化時】抽1張卡片。")[0],
                         [("evolve", "none", 0),
                          ("super_evolve", "none", 0)])
        self.assertEqual(branches("入場曲 入場曲 抽1張卡片。")[0],
                         [("fanfare", "none", 0)])
        self.assertEqual(
            branches("入場曲 抽1張卡片。謝幕曲 抽2張卡片。")[0],
            [("fanfare", "none", 0), ("last_words", "none", 0)])

    def test_dual_header_prefix_condition_and_target(self):
        self.assertEqual(
            branches("爆能強化_5 【入場曲】【謝幕曲】抽1張卡片。")[0],
            [("fanfare", "enhance", 5), ("last_words", "enhance", 5)])
        b, llm, tm = branches(
            "【入場曲】【謝幕曲】給予1個敵方從者2點傷害。")
        self.assertEqual([x[0] for x in b], ["fanfare", "last_words"])
        self.assertEqual(tm, "opp_follower"); self.assertFalse(llm)

    def test_faith_condition_phrasing(self):
        for t in ("入場曲 若信仰為5以上，抽1張卡片。",
                  "入場曲 若自己的信仰為5以上，抽1張卡片。",
                  "入場曲 若信仰5以上，抽1張卡片。"):
            self.assertEqual(branches(t),
                             ([("fanfare", "threshold", 5)],
                              False, "none"))
        for t in ("入場曲 若敵方信仰值為5以上，抽1張卡片。",
                  "入場曲 若對手信仰為5以上，抽1張卡片。"):
            # Step251聯集：C36已承載敵方信仰 opp_faith_count，
            # 取代H30 unsupported（metric由c36測試驗證）
            b, llm, _ = branches(t)
            self.assertEqual(b, [("fanfare", "threshold", 5)])
            self.assertFalse(llm)

if __name__ == "__main__":
    unittest.main()
