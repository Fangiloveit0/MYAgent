# -*- coding: utf-8 -*-
"""線C9：手牌增益/減費稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=9)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[20,20];e.turn=5;e.cur_pp=[10,10];e.max_pp=[10,10]
    return e

def _act(e,atype,val=1,sec=0,target="",**kw):
    a={"action_type":atype,"value":val,"secondary_value":sec,
       "target":target};a.update(kw)
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[
            {"trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=0)

class TestC9(unittest.TestCase):
    def test_cost_reduce_copy_fused_kinds_independent(self):
        e=_env()
        c={"name":"a","type":"follower","cost":5,"atk":2,"hp":2,
           "fused_kinds":["x"]}
        e.hands[0]=[c]
        _act(e,"cost_reduce_hand",1)
        e.hands[0][0]["fused_kinds"].append("y")
        self.assertEqual(c["fused_kinds"],["x"])
        self.assertEqual(e._effective_cost(e.hands[0][0]),4)

    def test_gain_keyword_identity(self):
        e=_env()
        c={"name":"a","type":"follower","cost":2,"atk":2,"hp":2}
        e.hands[0]=[dict(c)];e._last_added_hand=[c]
        _act(e,"gain_keyword_hand",0,target="just_added_hand",
             keyword="storm")
        self.assertNotIn("keywords",c)
        self.assertNotIn("keywords",e.hands[0][0])
        e._last_added_hand=[e.hands[0][0]]
        _act(e,"gain_keyword_hand",0,target="just_added_hand",
             keyword="storm")
        self.assertIn("storm",e.hands[0][0]["keywords"])

    def test_buff_hand_hp_floor_and_numeric_type(self):
        e=_env()
        e.hands[0]=[{"name":"a","type":1,"cost":2,"atk":2,"hp":2},
                    {"name":"s","type":4,"cost":2}]
        _act(e,"buff_hand_follower",-5,-5)
        self.assertEqual((e.hands[0][0]["atk"],
                          e.hands[0][0]["hp"]),(0,1))
        self.assertNotIn("atk",e.hands[0][1])

    def test_cost_reduce_filter_and_limit(self):
        e=_env()
        e.hands[0]=[{"name":"a","type":"spell","cost":5},
                    {"name":"b","type":"spell","cost":3},
                    {"name":"c","type":"follower","cost":5,
                     "atk":1,"hp":1}]
        _act(e,"cost_reduce_hand",2,sec=1,filter_type="spell")
        self.assertEqual([e._effective_cost(c)
                          for c in e.hands[0]],[3,3,5])

if __name__=="__main__":
    unittest.main()
