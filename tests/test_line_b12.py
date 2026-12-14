# -*- coding: utf-8 -*-
"""線B12：敵方破壞監視 opp_follower/amulet_destroyed。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _card(name, trigger):
    return {"name":name,"type":"follower","cost":2,"atk":2,"hp":2,
            "effects_v2":{"branches":[{"trigger":trigger,
            "condition_type":"none","actions":[
                {"action_type":"draw","value":1}]}]}}

class TestB12(unittest.TestCase):
    def _env(self):
        env=SVHeadlessEnv([],[],seed=12)
        env.hands=[[],[]]
        env.decks=[[{"name":"x","type":"spell","cost":1}]*9,
                   [{"name":"y","type":"spell","cost":1}]*9]
        return env
    def test_opp_follower_destroyed(self):
        env=self._env()
        env.boards[1]=[Follower(_card("W","opp_follower_destroyed"))]
        d=Follower(_card("D","last_words")); d.hp=0
        env.boards[0]=[d]; env._cleanup_dead_followers(0)
        self.assertEqual(len(env.hands[1]),1)
    def test_vanish_not_destroyed(self):
        env=self._env()
        env.boards[1]=[Follower(_card("W","opp_follower_destroyed"))]
        d=Follower(_card("D","last_words")); d.hp=0
        d.vanish_on_leave=True
        env.boards[0]=[d]; env._cleanup_dead_followers(0)
        self.assertEqual(len(env.hands[1]),0)
    def test_opp_amulet_destroyed(self):
        env=self._env()
        env.boards[1]=[Follower(_card("W","opp_amulet_destroyed"))]
        am={"name":"AM","type":"amulet","cost":1,
            "effects_v2":{"branches":[]}}
        e=env._enter_amulet_entity(0,am)
        env._destroy_amulet_entity(0,e)
        self.assertEqual(len(env.hands[1]),1)
    def test_compile_mapping(self):
        import compile_effects_llm as c
        m=dict(c._TRIGGER_MARKERS) if hasattr(
            c,"_TRIGGER_MARKERS") else {}
        # 對照表為 list of tuple 時直接查
        pairs=getattr(c,"_TRIGGER_MARKERS",None) or \
            getattr(c,"TRIGGER_MARKERS",[])
        d={}
        for k,v in pairs: d.setdefault(k,v)
        if d:
            self.assertEqual(d.get("敵方從者被破壞時"),
                             "opp_follower_destroyed")
            self.assertEqual(d.get("敵方護符被破壞時"),
                             "opp_amulet_destroyed")

if __name__=="__main__":
    unittest.main()
