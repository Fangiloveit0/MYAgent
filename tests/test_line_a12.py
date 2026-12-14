# -*- coding: utf-8 -*-
"""線A12 指定/光紋/潛行。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def fol(name,atk=2,hp=2,**kw):
    f=Follower({"name":name,"type":"follower","cost":2,
                "atk":atk,"hp":hp,"effects_v2":{}})
    for k,v in kw.items(): setattr(f,k,v)
    return f

class TestA12(unittest.TestCase):
    def test_other_any_must_be_targeted(self):
        env=SVHeadlessEnv([],[],seed=12)
        must=fol("必指",1,1,must_be_targeted=True)
        big=fol("大怪",9,9)
        env.boards[1]=[must,big]
        got=env._resolve_targets(
            {"action_type":"dmg_follower",
             "target":"chosen_other_any_follower"},
            0,-1,-1,-1,None,None,"")
        self.assertEqual(got,[(1,must)])
        got=env._resolve_targets(
            {"action_type":"dmg_follower",
             "target":"chosen_other_any_follower"},
            0,-1,1,-1,None,None,"")
        self.assertEqual(got,[])
    def test_other_any_light_rune_blocked_own_ok(self):
        env=SVHeadlessEnv([],[],seed=12)
        env.boards[1]=[fol("敵光紋",9,9,light_rune=True)]
        own=fol("我光紋",3,3,light_rune=True)
        env.boards[0]=[own]
        got=env._resolve_targets(
            {"action_type":"buff_follower",
             "target":"chosen_other_any_follower"},
            0,-1,-1,-1,None,None,"")
        self.assertEqual(got,[(0,own)])

if __name__=="__main__":
    unittest.main()
