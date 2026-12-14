# -*- coding: utf-8 -*-
"""線D11：召喚/複製/變身邊界。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv,Follower  # noqa
def _env():
    e=SVHeadlessEnv([],[],seed=11)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[20,20];e.cur_pp=[10,10];return e
def _card(name="a"):
    return {"name":name,"type":"follower","cost":2,"atk":2,"hp":2,
            "keywords":[],"effects_v2":{"branches":[]}}
def _act(e,a,self_f=None):
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[
            {"trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=0,self_follower=self_f)
class TestD11(unittest.TestCase):
    def test_summon_zero_count_no_spawn(self):
        e=_env();_act(e,{"action_type":"summon_follower",
            "token_name":"t","value":1,"secondary_value":-2})
        self.assertEqual(e.boards[0],[])
        e=_env();_act(e,{"action_type":"summon_follower",
            "token_name":"t","value":1,"secondary_value":1,
            "secondary_source":"combo_count"})
        self.assertEqual(e.boards[0],[])
        e=_env();_act(e,{"action_type":"summon_follower",
            "token_name":"t","value":1})
        self.assertEqual(len(e.boards[0]),1)  # 缺欄位預設1
    def test_copy_zero_and_detective_sec(self):
        e=_env();f=Follower(_card(),summon_sick=False);e.boards[0]=[f]
        _act(e,{"action_type":"copy_follower","target":"self",
                "value":0},f)
        self.assertEqual(len(e.boards[0]),1)
        _act(e,{"action_type":"copy_follower","target":"self",
                "value":0,"secondary_value":1},f)
        self.assertEqual(len(e.boards[0]),2)  # 偵探語意
    def test_amulet_summon_negative_no_spawn(self):
        e=_env();_act(e,{"action_type":"summon_follower",
            "filter_type":"amulet","token_name":"護符",
            "secondary_value":-1})
        self.assertEqual(e._board_entities(0),[])
    def test_transform_no_rally(self):
        e=_env();f=Follower(_card("原"),summon_sick=False)
        f.entered_recorded=True;e.boards[0]=[f];e.rally_count=[1,0]
        _act(e,{"action_type":"transform_follower","target":"self",
                "token_name":"新","token_atk":3,"token_hp":3},f)
        self.assertEqual(e.rally_count,[1,0])
        self.assertEqual(e.boards[0][0].name,"新")
if __name__=="__main__":
    unittest.main()
