# -*- coding: utf-8 -*-
"""線B15：compile 抽牌/檢索句式稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def _acts(text):
    r=C(text)
    return r["branches"][0]["actions"] if r["branches"] else []

class TestB15(unittest.TestCase):
    def test_self_and_opp_draw_both(self):
        a=_acts("入場曲 自己抽1張牌，敵方抽1張牌。")
        self.assertEqual([x["action_type"] for x in a],["draw","draw"])
        self.assertEqual(a[1].get("target"),"opp_leader")
        a=_acts("入場曲 自己和敵方各抽1張牌。")
        self.assertEqual(a[0].get("target"),"both_players")

    def test_tutor_draw_not_double_counted(self):
        a=_acts("入場曲 從牌組中抽取1張法術卡。")
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]["action_type"],"tutor")
        self.assertTrue(a[0]["counts_as_draw"])
        self.assertEqual(a[0]["filter_type"],"spell")

    def test_distinct_name_tutor(self):
        a=_acts("入場曲 檢索2張不同名稱的從者卡。")
        self.assertTrue(a[0]["distinct_name"])
        self.assertEqual(a[0]["filter_type"],"follower")

    def test_keyword_and_stat_filter_tutor(self):
        a=_acts("入場曲 檢索1張具有【疾馳】的從者卡。")
        self.assertEqual(a[0]["filter_keyword"],"storm")
        self.assertEqual(a[0]["filter_type"],"follower")
        a=_acts("入場曲 檢索1張攻擊力3以上的從者卡。")
        self.assertEqual(a[0]["filter_atk_min"],3)
        a=_acts("入場曲 檢索1張費用2以下具有【守護】的皇家從者卡。")
        self.assertEqual(a[0]["filter_keyword"],"ward")
        self.assertEqual(a[0]["filter_cost_max"],2)
        self.assertEqual(a[0]["filter_class_id"],2)

    def test_filtered_draw_is_tutor(self):
        a=_acts("入場曲 抽1張費用2以下的卡片。")
        self.assertEqual(a[0]["action_type"],"tutor")
        self.assertTrue(a[0]["counts_as_draw"])
        self.assertEqual(a[0]["filter_cost_max"],2)

    def test_plain_draw_unchanged(self):
        self.assertEqual(_acts("入場曲 抽2張牌。")[0]["value"],2)
        a=_acts("入場曲 敵方抽2張牌。")
        self.assertEqual(a[0].get("target"),"opp_leader")
        a=_acts("入場曲 抽牌直到手牌有5張。")
        self.assertEqual(a[0]["action_type"],"draw_until")

if __name__=="__main__":
    unittest.main()
