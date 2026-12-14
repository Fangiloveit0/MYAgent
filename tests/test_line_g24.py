# -*- coding: utf-8 -*-
"""線G24：compile 費用句式三輪。"""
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

class TestG24(unittest.TestCase):
    def test_both_players_hand_cost(self):
        # 原雙方只作用自己手牌，靜默誤歸
        r,a=acts("入場曲：雙方手牌中所有卡片的費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(a),2)
        self.assertNotIn("target",a[0])
        self.assertEqual(a[1].get("target"),"opp_leader")
        _,a=acts("入場曲：雙方手牌中所有卡片的費用+1。")
        self.assertEqual([x.get("target") for x in a],
                         ["my_leader","opp_leader"])
        self.assertTrue(all(
            x["action_type"]=="cost_increase_hand" for x in a))
    def test_cost_verbs_not_dropped(self):
        for text,atype in [
                ("入場曲：抽1張牌，手牌中所有卡片費用降低1。",
                 "cost_reduce_hand"),
                ("入場曲：手牌中所有卡片費用下降1。",
                 "cost_reduce_hand"),
                ("入場曲：手牌中所有卡片費用增加1。",
                 "cost_increase_hand"),
                ("入場曲：手牌中所有卡片費用上升1。",
                 "cost_increase_hand")]:
            r,a=acts(text)
            self.assertFalse(r["needs_llm"],text)
            self.assertIn(atype,[x["action_type"] for x in a],text)
    def test_n_cards_limit(self):
        _,a=acts("入場曲：手牌中隨機2張卡片的費用-1。")
        self.assertEqual(a[0]["secondary_value"],2)
        _,a=acts("入場曲：手牌中1張隨機卡片的費用-1。")
        self.assertEqual(a[0]["secondary_value"],1)
        _,a=acts("入場曲：指定手牌中1張卡片，使其費用-1。")
        self.assertEqual(a[0]["action_type"],"cost_reduce_hand")
        self.assertEqual(a[0]["secondary_value"],1)
    def test_self_cost_increase(self):
        _,a=acts("入場曲：此卡的費用+1。")
        self.assertEqual(a[0]["action_type"],"cost_reduce_self")
        self.assertEqual(a[0]["value"],-1)
        _,a=acts("入場曲：此從者的費用-1。")
        self.assertEqual(a[0]["value"],1)
    def test_cost_filter_bounds(self):
        _,a=acts("入場曲：檢索1張費用未滿3的從者。")
        self.assertEqual(a[0].get("filter_cost_max"),2)
        _,a=acts("入場曲：檢索1張費用超過3的從者。")
        self.assertEqual(a[0].get("filter_cost_min"),4)
        _,a=acts("入場曲：檢索1張費用3或以下的從者。")
        self.assertEqual(a[0].get("filter_cost_max"),3)
        _,a=acts("入場曲：破壞1個費用未滿3的敵方從者。")
        self.assertEqual(a[0].get("filter_cost_max"),2)
        _,a=acts("入場曲：手牌中所有費用未滿3的卡片費用-1。")
        self.assertEqual(a[0].get("filter_cost_max"),2)
    def test_class_filter_and_second_act(self):
        _,a=acts("入場曲：手牌中所有中立卡片的費用-1。")
        self.assertEqual(a[0].get("filter_class_id"),0)
        _,a=acts("入場曲：手牌中所有龍族從者卡的費用-1。")
        self.assertEqual(a[0].get("filter_class_id"),4)
        self.assertEqual(a[0].get("filter_type"),"follower")
        # 同段第二筆全手牌修正原被 search 吃掉
        _,a=acts("入場曲：手牌中所有法術的費用-1，"
                 "手牌中所有從者的費用-1。")
        self.assertEqual([x.get("filter_type") for x in a],
                         ["spell","follower"])

if __name__=="__main__":
    unittest.main()
