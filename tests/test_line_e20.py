# -*- coding: utf-8 -*-
"""線E20 吸血必殺二輪：信仰分配吸血（防禦者吸血已由線KZ255推翻）。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv,Follower  # noqa
def _fol(n,a,h,kw=()):
    return Follower({"name":n,"type":"follower","cost":2,"atk":a,"hp":h,
        "keywords":list(kw),"effects_v2":{"branches":[]}})
class TestE20(unittest.TestCase):
    def test_defender_drain_no_heal(self):
        e=SVHeadlessEnv([],[],seed=20);e.hands=[[],[]];e.active=0
        e.hp=[20,10];a=_fol("a",2,5);d=_fol("d",3,5,["drain"])
        e.boards=[[a],[d]];a.can_attack=True;a.entered_this_turn=False
        self.assertTrue(e.step(128))
        self.assertEqual(e.hp,[20,10])  # KZ255 防禦反擊不回復
    def test_defender_drain_barrier_no_heal(self):
        e=SVHeadlessEnv([],[],seed=20);e.hands=[[],[]];e.active=0
        e.hp=[20,10];a=_fol("a",2,5,["barrier"]);d=_fol("d",3,5,["drain"])
        e.boards=[[a],[d]];a.can_attack=True;a.entered_this_turn=False
        self.assertTrue(e.step(128))
        self.assertEqual(e.hp,[20,10])
    def test_faith_split_drain(self):
        e=SVHeadlessEnv([],[],seed=0);e.faith_count=[10,0];e.hp=[10,20]
        f=_fol("f",4,4,["drain"]);e.boards=[[f],[]]
        c={"name":"x","type":"follower","cost":0,"atk":0,"hp":0,
           "effects_v2":{"branches":[{"trigger":"fanfare","actions":[
               {"action_type":"faith_random_split"}]}]}}
        e.execute_compiled_branches(c,"fanfare",owner=0,self_follower=f)
        # seed0: Y=0,Z=8（修前 hp=[10,12]），吸血 +4
        self.assertEqual(e.hp,[14,12])
if __name__=="__main__":
    unittest.main()
