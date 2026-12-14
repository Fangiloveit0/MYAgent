# -*- coding: utf-8 -*-
"""線A6：進化/超進化點數與解鎖時機稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env(active=0,turn=5):
    e=SVHeadlessEnv([],[],seed=6)
    e.hands=[[],[]];e.decks=[[],[]];e.boards=[[],[]]
    e.active=active;e.turn=turn;e.cur_pp=[10,10];e.max_pp=[10,10]
    return e

def _f(sick=True):
    return Follower({"name":"a","type":"follower","cost":2,"atk":2,
        "hp":2,"keywords":[],"effects_v2":{"branches":[]}},
        summon_sick=sick)

class TestA6(unittest.TestCase):
    def test_unlock_turns(self):
        for active,turn,evo,sevo in [(0,4,0,0),(0,5,1,0),(1,3,0,0),
                (1,4,1,0),(0,6,1,0),(0,7,1,1),(1,5,1,0),(1,6,1,1)]:
            e=_env(active,turn);e.boards[active]=[_f()]
            m=e.get_legal_mask()
            self.assertEqual((m[117],m[122]),(float(evo),float(sevo)))

    def test_once_per_turn_and_points(self):
        e=_env(0,7);e.boards[0]=[_f(),_f()]
        e.step(117)
        self.assertEqual(e.ep,[1,2])
        m=e.get_legal_mask()
        self.assertEqual((m[118],m[123]),(0.0,0.0))
        e.decks=[[{"name":"s","type":"spell","cost":1}]*2,
                 [{"name":"s","type":"spell","cost":1}]*2]
        e.step(158);e.step(158)
        self.assertFalse(e.evolved_this_turn[0])
        self.assertEqual(e.get_legal_mask()[118],1.0)

    def test_sick_evolve_rush_only(self):
        for action in (117,122):
            e=_env(0,7);x=_f();e.boards[0]=[x];e.step(action)
            self.assertTrue(x.can_attack)
            self.assertFalse(x.can_face)

    def test_gain_ep_sep_cap_floor(self):
        e=_env();e.ep=[2,2];e.sep=[1,2]
        for at,v in (("gain_ep",1),("gain_sep",5),("gain_ep",-9)):
            e.execute_compiled_branches(
                {"name":"x","effects_v2":{"branches":[{
                    "trigger":"fanfare","actions":[{
                        "action_type":at,"value":v}]}]}},
                trigger="fanfare",owner=0)
        self.assertEqual((e.ep,e.sep),([0,2],[2,2]))

    def test_effect_evolve_keeps_point(self):
        e=_env(0,7);e.boards[0]=[_f(),_f()]
        e.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"evolve_follower","value":1,
                    "target":"chosen_my_follower"}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(e.ep,[2,2])
        self.assertEqual(e.get_legal_mask()[118],1.0)

if __name__=="__main__":
    unittest.main()
