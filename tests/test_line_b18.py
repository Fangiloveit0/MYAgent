# -*- coding: utf-8 -*-
"""線B18：compile 連擊句式稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def _branches(text):
    return C(text, "測試")["branches"]

class TestB18(unittest.TestCase):
    def test_gain_combo_not_dropped(self):
        # 弓兵指揮者型：同段有傷害時連擊+1 原靜默遺失
        r = C("入場曲 對1個敵方從者造成4點傷害，連擊+1。", "測試")
        acts = r["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["dmg_follower", "gain_combo"])
        self.assertEqual(acts[1]["value"], 1)
        self.assertFalse(r["needs_llm"])

    def test_gain_combo_variants(self):
        for text, val, side in (
                ("入場曲 連擊數+2。", 2, None),
                ("入場曲 連擊＋一。", 1, None),
                ("入場曲 使敵方連擊+1。", 1, "opp")):
            acts = _branches(text)[0]["actions"]
            self.assertEqual(acts[0]["action_type"], "gain_combo", text)
            self.assertEqual(acts[0]["value"], val, text)
            self.assertEqual(acts[0].get("side"), side, text)

    def test_inverted_combo_condition(self):
        for text, op in (("入場曲 連擊3未滿時抽1張牌。", "<"),
                         ("入場曲 連擊未滿3時抽1張牌。", "<"),
                         ("入場曲 連擊不足3時抽1張牌。", "<"),
                         ("入場曲 連擊2以下時抽1張牌。", "<=")):
            br = _branches(text)[0]
            self.assertEqual(br["condition_type"], "threshold", text)
            self.assertEqual(br["condition_metric"], "combo_count", text)
            self.assertEqual(br["condition_op"], op, text)

    def test_combo_count_threshold_phrase(self):
        for text in ("入場曲 連擊數為3以上時抽1張牌。",
                     "入場曲 若連擊數為3以上，抽1張牌。"):
            br = _branches(text)[0]
            self.assertEqual(
                (br["condition_type"], br["condition_threshold"]),
                ("combo", 3), text)

    def test_combo_clause_does_not_condition_previous(self):
        for text in ("入場曲 抽1張牌。連擊3時再抽1張牌。",
                     "入場曲 抽1張牌，連擊3時再抽1張牌。",
                     "入場曲 抽1張牌。【連擊_3】再抽1張牌。"):
            brs = _branches(text)
            self.assertEqual(
                [(b["condition_type"], b["condition_threshold"])
                 for b in brs],
                [("none", 0), ("combo", 3)], text)

    def test_multiple_combo_clauses(self):
        brs = _branches(
            "入場曲 抽1張牌。連擊3時再抽1張牌。連擊5時再抽1張牌。")
        self.assertEqual(
            [(b["condition_type"], b["condition_threshold"])
             for b in brs],
            [("none", 0), ("combo", 3), ("combo", 5)])

    def test_existing_combo_phrases_unchanged(self):
        br = _branches("入場曲【連擊_3】抽1張牌。")[0]
        self.assertEqual((br["condition_type"],
                          br["condition_threshold"]), ("combo", 3))
        br = _branches("手牌中自己的回合結束時，連擊3則此卡費用-1。")[0]
        self.assertEqual(br["trigger"], "hand_end_of_turn")
        self.assertEqual(br["condition_type"], "combo")

if __name__ == "__main__":
    unittest.main()
