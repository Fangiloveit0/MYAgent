# -*- coding: utf-8 -*-
"""線H24 入場曲二輪：前綴條件/入場・登場同義 trigger/連擊為N以上。"""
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
        r.get("needs_llm")

class TestH24(unittest.TestCase):
    def test_prefix_condition_before_fanfare(self):
        # 原爆能/協作/信仰/奧義前綴遺失，入場曲無條件免費執行
        self.assertEqual(branches("爆能強化_5 入場曲 抽2張卡片。"),
                         ([("fanfare", "enhance", 5)], False))
        self.assertEqual(branches("協作_5 入場曲 抽1張卡片。"),
                         ([("fanfare", "rally", 5)], False))
        self.assertEqual(branches("信仰_5 入場曲 抽1張卡片。"),
                         ([("fanfare", "faith", 5)], False))
        self.assertEqual(branches("奧義 入場曲 抽1張卡片。"),
                         ([("fanfare", "skybound", 10)], False))
        self.assertEqual(branches("解放奧義 入場曲 抽1張卡片。"),
                         ([("fanfare", "skybound", 15)], False))
        # 激奏/結晶替代形態應抑制，原同樣免費執行
        for t in ("激奏_3 入場曲 抽1張卡片。", "結晶_2 入場曲 抽1張卡片。"):
            b, llm = branches(t)
            self.assertEqual(b[0][1], "unsupported"); self.assertTrue(llm)

    def test_entered_synonyms(self):
        # 入場時/登場時同進場時（原全誤 unsupported）
        self.assertEqual(branches("自己的其他從者入場時，抽1張卡片。")[0],
                         [("ally_follower_entered", "none", 0)])
        self.assertEqual(branches("當自己的其他從者登場時，抽1張卡片。")[0],
                         [("ally_follower_entered", "none", 0)])
        self.assertEqual(branches("我方從者入場時，抽1張卡片。")[0],
                         [("ally_follower_entered", "none", 0)])
        self.assertEqual(branches("敵方從者入場時，抽1張卡片。")[0],
                         [("opp_follower_entered", "none", 0)])
        self.assertEqual(branches("自己的其他夜魔從者入場時，抽1張卡片。")[0],
                         [("ally_follower_entered", "none", 0)])
        # 自身進場/入場/登場 = self_entered（召喚亦觸發，非 fanfare）
        for t in ("此從者進場時，抽1張卡片。", "此從者入場時，抽1張卡片。",
                  "當這張卡片登場時，抽1張卡片。"):
            self.assertEqual(branches(t)[0], [("self_entered", "none", 0)])
        # 裸入場時同進場/登場 fanfare；護符/無主體抑制不誤歸
        self.assertEqual(branches("入場時，抽1張卡片。")[0],
                         [("fanfare", "none", 0)])
        self.assertEqual(branches("自己的護符入場時，抽1張卡片。")[0][0][0],
                         "unsupported")
        self.assertEqual(branches("從者入場時，抽1張卡片。")[0][0][0],
                         "unsupported")

    def test_hand_entered_synonyms(self):
        # 原手牌入場監視誤歸 fanfare 打出即發且不標 needs_llm
        self.assertEqual(branches("手牌中，自己的從者入場時，抽1張卡片。"),
                         ([("hand_ally_entered", "none", 0)], False))
        self.assertEqual(branches("手牌中，自己的其他從者登場時，抽1張卡片。"),
                         ([("hand_ally_entered", "none", 0)], False))

    def test_combo_wei_threshold(self):
        # 連擊為N以上（無「數」）原 unsupported/無條件
        self.assertEqual(branches("入場曲 若連擊為2以上，抽1張卡片。"),
                         ([("fanfare", "combo", 2)], False))
        self.assertEqual(
            branches("入場曲 抽1張卡片。若連擊為2以上，再抽1張卡片。")[0],
            [("fanfare", "none", 0), ("fanfare", "combo", 2)])

if __name__ == "__main__":
    unittest.main()
