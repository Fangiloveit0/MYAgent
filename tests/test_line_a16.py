# -*- coding: utf-8 -*-
"""線A16 compile破壞句式。"""
import os, sys, types, unittest
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def dest(seg):
    acts,_=_extract_actions(seg)
    return [(a["action_type"],a.get("target"),a.get("target_count"))
            for a in acts if "destroy" in a["action_type"]]

class TestA16(unittest.TestCase):
    def test_cost_filter_not_duplicated(self):
        self.assertEqual(len(dest("破壞1個費用3以下的敵方從者")),1)
        self.assertEqual(len(dest("破壞1個攻擊力3以下的敵方從者")),1)
    def test_chosen_then_destroy(self):
        self.assertEqual(dest("指定1個敵方從者，將其破壞"),
            [("destroy_follower","chosen_opp_follower",None)])
        self.assertEqual(dest("選擇1個從者，將其破壞"),
            [("destroy_follower","chosen_any_follower",None)])
    def test_other_and_all(self):
        self.assertEqual(dest("破壞其他1個自己的從者")[0][1],
                         "chosen_other_my_follower")
        self.assertEqual(dest("破壞雙方全體從者")[0][1],"all_followers")
        self.assertEqual(dest("破壞全部費用2以下的從者")[0][1],
                         "all_followers")
    def test_multi(self):
        self.assertEqual(dest("破壞2個自己的從者"),
            [("destroy_follower","chosen_my_follower",2)])
        self.assertEqual(dest("破壞2個護符"),
            [("destroy_amulet","chosen_any_follower",2)])
    def test_amulet_random_and_own_all(self):
        self.assertEqual(dest("隨機破壞1個護符"),
            [("destroy_amulet","random_follower",None)])
        self.assertEqual(dest("破壞自己的全部護符")[0][1],
                         "all_my_followers")
        self.assertEqual(dest("破壞自己戰場上的全部護符")[0][1],
                         "all_my_followers")
    def test_follower_and_amulet(self):
        d=dest("破壞1個敵方從者與1個敵方護符")
        self.assertEqual(len(d),2);self.assertEqual(d[1][0],"destroy_amulet")
        d=dest("破壞所有敵方從者與護符")
        self.assertEqual(d[1],("destroy_amulet","all_opp_followers",None))
    def test_no_false_positive(self):
        self.assertEqual(dest("此從者被破壞時，抽1張卡"),[])
        self.assertEqual(dest("不會被能力破壞"),[])

if __name__=="__main__":
    unittest.main()
