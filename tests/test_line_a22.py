# -*- coding: utf-8 -*-
"""線A22 compile 信仰句式：消耗/門檻/敵方/多筆/value_source。

修前：信仰值-N（無使）/消耗N點/信仰值N以上/未滿/以下
皆 condition=none 獎勵免費；敵方信仰值+1 誤加自己；
多筆只取第一筆；等同於信仰值 needs_llm。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def br(text):
    return C(text, "測試", "follower").get("branches", [])

class TestA22(unittest.TestCase):
    def test_consuming(self):
        for t in ("入場曲：信仰值-5，抽1張牌。",
                  "入場曲：使信仰值-5，抽1張牌。",
                  "入場曲：消耗5點信仰值，抽1張牌。",
                  "【信仰_5】抽1張牌。"):
            b = br(t)[0]
            self.assertEqual((b["condition_type"],
                              b["condition_threshold"]),
                             ("faith", 5), t)
        b = br("自己的回合結束時，信仰值10以上則消耗10點信仰值，抽1張牌。")[0]
        self.assertEqual((b["condition_type"],
                          b["condition_threshold"]), ("faith", 10))

    def test_threshold_nonconsuming(self):
        b = br("入場曲：信仰值5以上時，抽1張牌。")[0]
        self.assertEqual((b["condition_type"], b["condition_metric"],
                          b["condition_op"]),
                         ("threshold", "faith_count", ">="))
        b = br("入場曲：信仰值未滿5時，抽1張牌。")[0]
        self.assertEqual(b["condition_op"], "<")
        b = br("入場曲：信仰值5以下時，抽1張牌。")[0]
        self.assertEqual(b["condition_op"], "<=")

    def test_gain_variants_and_opp(self):
        for t in ("入場曲：信仰+1。", "入場曲：獲得1點信仰值。",
                  "入場曲：信仰值增加1。", "入場曲：信仰值+1。"):
            a = br(t)[0]["actions"]
            self.assertEqual([(x["action_type"], x["value"])
                              for x in a], [("gain_faith", 1)], t)
        a = br("入場曲：敵方信仰值+1。")[0]["actions"]
        self.assertEqual(a[0].get("side"), "opp")
        b = br("入場曲：使敵方信仰值-2。")[0]
        self.assertEqual(b["condition_type"], "none")
        self.assertEqual((b["actions"][0]["value"],
                          b["actions"][0].get("side")), (-2, "opp"))
        a = br("入場曲：信仰值+1。信仰值+2。")[0]["actions"]
        self.assertEqual([x["value"] for x in a], [1, 2])

    def test_value_source(self):
        a = br("入場曲：給予敵方主戰者等同於信仰值的傷害。")[0]["actions"]
        self.assertEqual(a[0].get("value_source"), "faith_count")

if __name__ == "__main__":
    unittest.main()
