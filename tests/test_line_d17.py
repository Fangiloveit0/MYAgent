# -*- coding: utf-8 -*-
"""線D17：compile 費用句式。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import compile_effects_llm as C  # noqa

def acts(text):
    r=C.compile_with_local_heuristic(text)
    return r, [a for b in r.get("branches",[])
               for a in b.get("actions",[])]

class TestD17(unittest.TestCase):
    def test_all_hand_reduce_variants(self):
        for text,ftype in [
                ("入場曲：手牌中所有卡片的費用減少1。",""),
                ("入場曲：手牌中所有護符的費用減少1。","amulet"),
                ("入場曲：手牌中所有法術卡的費用-1。","spell"),
                ("入場曲：手牌中的所有卡片費用-1。",""),
                ("入場曲：自己的手牌所有卡片的費用-1。","")]:
            r,a=acts(text)
            self.assertFalse(r["needs_llm"],text)
            self.assertEqual(len(a),1,text)
            self.assertEqual(a[0]["action_type"],"cost_reduce_hand")
            self.assertEqual(a[0].get("filter_type",""),ftype)
    def test_opp_hand_cost_side(self):
        _,a=acts("入場曲：敵方手牌中所有卡片的費用-1。")
        self.assertEqual(a[0].get("target"),"opp_leader")
        _,a=acts("入場曲：敵方的手牌中所有卡片的費用+2。")
        self.assertEqual(a[0]["action_type"],"cost_increase_hand")
        self.assertEqual(a[0].get("target"),"opp_leader")
        self.assertEqual(a[0]["value"],2)
    def test_single_hand_increase(self):
        _,a=acts("入場曲：敵方手牌中隨機1張卡片的費用+1。")
        self.assertEqual(a[0]["action_type"],"cost_increase_hand")
        self.assertEqual(a[0]["secondary_value"],1)
        self.assertEqual(a[0].get("target"),"opp_leader")
    def test_original_cost_filter_not_dropped(self):
        _,a=acts("入場曲：檢索1張原始消費3以下的從者。")
        self.assertEqual(a[0].get("filter_cost_max"),3)
        _,a=acts("入場曲：從牌組中召喚1個原始消費2至4的從者。")
        self.assertEqual((a[0].get("filter_cost_min"),
                          a[0].get("filter_cost_max")),(2,4))
        _,a=acts("入場曲：捨棄1張原始消費5以上的手牌。")
        self.assertEqual(a[0].get("filter_cost_min"),5)
    def test_cost_filter_chosen_not_duplicated(self):
        _,a=acts("入場曲：破壞1個費用為3以下的敵方從者。")
        self.assertEqual(len(a),1)
        self.assertEqual(a[0].get("filter_cost_max"),3)
        _,a=acts("入場曲：對1個費用為5以上的敵方從者造成3點傷害。")
        self.assertEqual(len(a),1)
        self.assertEqual(a[0].get("filter_cost_min"),5)
        # 無1個的費用句式仍承接、攻防過濾不回退
        _,a=acts("入場曲：破壞費用3以下的敵方從者。")
        self.assertEqual(len(a),1)
        _,a=acts("入場曲：破壞1個攻擊力3以下的敵方從者。")
        self.assertEqual(a[0].get("filter_atk_max"),3)
    def test_filtered_hand_reduce(self):
        _,a=acts("入場曲：手牌中費用為3以下的法術的費用-1。")
        self.assertEqual(a[0].get("filter_type"),"spell")
        self.assertEqual(a[0].get("filter_cost_max"),3)

if __name__=="__main__":
    unittest.main()
