# -*- coding: utf-8 -*-
"""線F12：攻擊/交戰/守護稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=12)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"d","type":"spell","cost":1}]*9,
             [{"name":"d","type":"spell","cost":1}]*9]
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.turn=5
    return e

def _fol(kw=(),atk=2,sick=False):
    return Follower({"name":"f","type":"follower","cost":1,
        "atk":atk,"hp":9,"keywords":list(kw),
        "effects_v2":{"keywords":list(kw),"branches":[]}},
        summon_sick=sick)

class TestF12(unittest.TestCase):
    def test_rush_not_summon_sick_can_face(self):
        # 突進僅進場當回合不可打臉；已在場建立者可打臉
        e=_env();f=_fol(["rush"],sick=False);e.boards=[[f],[]]
        self.assertTrue(f.can_face)
        self.assertEqual(e.get_legal_mask()[127],1.0)
        e2=_env();g=_fol(["rush"],sick=True);e2.boards=[[g],[]]
        self.assertFalse(g.can_face)
        self.assertEqual(e2.get_legal_mask()[127],0.0)

    def test_evaluate_lethal_ward_mirror_mask(self):
        def ev(atk_kw,def_kw):
            e=_env();e.hp=[20,2]
            e.boards=[[_fol(atk_kw)]]+[[_fol(def_kw)] if def_kw else []]
            return e._evaluate_state(0)
        # 真守護擋斬殺；潛伏/威壓守護與穿守護不擋
        self.assertLess(ev([],["ward"]),ev([],["ward","ambush"]))
        self.assertLess(ev([],["ward"]),ev(["ignore_ward"],["ward"]))
        # cannot_attack 不計場攻斬殺
        self.assertLess(ev(["cannot_attack"],[]),ev([],[]))

    def test_ward_mask_basics(self):
        e=_env();e.boards=[[_fol()],[_fol(["ward"]),_fol()]]
        m=e.get_legal_mask()
        self.assertEqual((m[127],m[128],m[129]),(0.0,1.0,0.0))
        e.boards[0]=[_fol(["ignore_ward"])]
        m=e.get_legal_mask()
        self.assertEqual((m[127],m[128],m[129]),(1.0,1.0,1.0))

if __name__=="__main__":
    unittest.main()
