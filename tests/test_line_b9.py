# -*- coding: utf-8 -*-
"""線B9：增益/減益到期還原。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=9)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"x","type":"spell","cost":1}],
             [{"name":"y","type":"spell","cost":1}]]
    e.hp=[20,20];e.cur_pp=[10,10];e.max_pp=[10,10];e.active=0
    return e

def _f(atk=2,hp=2):
    return Follower({"name":"a","type":"follower","cost":2,
        "atk":atk,"hp":hp,"keywords":[],
        "effects_v2":{"branches":[]}},summon_sick=False)

def _buff(e,val,sec,dur="until_end_of_turn"):
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[{
            "trigger":"fanfare","actions":[{
                "action_type":"buff_ally","value":val,
                "secondary_value":sec,"duration":dur,
                "target":"chosen_my_follower"}]}]}},
        trigger="fanfare",owner=e.active,chosen_opp=0)

class TestB9(unittest.TestCase):
    def test_opp_end_buff_not_permanent(self):
        e=_env();x=_f();e.boards[0]=[x]
        _buff(e,2,2,"until_opp_end_of_turn")
        self.assertEqual((x.atk,x.hp),(4,4))
        e.step(158)  # 我方回合結束：不到期
        self.assertEqual((x.atk,x.hp),(4,4))
        e.step(158)  # 敵方回合結束到期
        self.assertEqual((x.atk,x.hp,x.max_hp),(2,2,2))

    def test_temp_debuff_restore(self):
        e=_env();x=_f(2,3);e.boards[0]=[x]
        _buff(e,0,-2)
        self.assertEqual((x.hp,x.max_hp),(1,1))
        e.step(158)
        self.assertEqual((x.hp,x.max_hp),(3,3))

    def test_temp_buff_damage_expire_death(self):
        e=_env();x=_f();e.boards[0]=[x]
        _buff(e,2,2);x.hp-=3
        e.step(158)
        self.assertEqual(e.boards[0],[])

    def test_stack_expire(self):
        e=_env();x=_f();e.boards[0]=[x]
        _buff(e,1,1);_buff(e,2,2)
        e.step(158)
        self.assertEqual((x.atk,x.hp,x.max_hp),(2,2,2))

if __name__=="__main__":
    unittest.main()
