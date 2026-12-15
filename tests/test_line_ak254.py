# -*- coding: utf-8 -*-
"""線AK254：left_field 離場時觸發。官方用語集：離場=破壞/
消滅/移動至其他場所，變身不算。序：謝幕曲先、離場後；
banished 先、離場後（官方同時誘發選序未查得，固定近似）。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract",
           "keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa

def _env():
    env=SVHeadlessEnv([],[],seed=254)
    env.hands=[[],[]];env.boards=[[],[]]
    env.decks=[[{"name":"牌","type":"follower","cost":1,"atk":1,
                 "hp":1,"keywords":[]}]*5 for _ in range(2)]
    env.active=0;env.cur_pp=[10,10];env.max_pp=[10,10]
    env.hp=[20,20];env.ep=[2,2];env.sep=[2,2];env.turn=8
    return env

def _br(t,v):
    return {"trigger":t,"condition_type":"none","actions":[
        {"action_type":"dmg_face","target":"opp_leader","value":v}]}

def _card(name="離場者",ctype="follower"):
    return {"name":name,"type":ctype,"cost":2,"atk":2,"hp":2,
            "keywords":[],"effects_v2":{"target_mode":"none",
            "keywords":[],"branches":[_br("last_words",1),
            _br("banished",10),_br("left_field",2)]}}

def _spell(atype,**kw):
    act={"action_type":atype,"target":"chosen_opp_follower","value":1}
    act.update(kw)
    return {"name":"法術","type":"spell","cost":1,"atk":0,"hp":0,
            "keywords":[],"effects_v2":{"target_mode":"opp_follower",
            "keywords":[],"branches":[{"trigger":"fanfare",
            "condition_type":"none","actions":[act]}]}}

class TestLeftField(unittest.TestCase):
    def test_destroy_last_words_then_left(self):
        env=_env();f=Follower(_card(),summon_sick=False)
        env.boards[0]=[f];f.hp=0;env._cleanup_dead_followers(0)
        self.assertEqual(env.hp[1],17)  # 謝幕曲1+離場2
        self.assertEqual(env.boards[0],[])
    def test_banish_banished_then_left(self):
        env=_env();env.boards[1]=[Follower(_card(),summon_sick=False)]
        env.hands[0]=[_spell("banish_follower")]
        self.assertTrue(env.step(2))
        self.assertEqual(env.hp[0],8)  # banished10+離場2
    def test_bounce_left_only(self):
        env=_env();env.boards[1]=[Follower(_card(),summon_sick=False)]
        env.hands[0]=[_spell("bounce_follower")]
        self.assertTrue(env.step(2))
        self.assertEqual(env.hp[0],18)
        self.assertEqual([c["name"] for c in env.hands[1]],["離場者"])
    def test_transform_not_left(self):
        env=_env();env.boards[1]=[Follower(_card(),summon_sick=False)]
        env.hands[0]=[_spell("transform_follower",token_name="變身後",
                             secondary_value=3,hp_value=3)]
        self.assertTrue(env.step(2))
        self.assertEqual(env.hp[1],20)
        self.assertEqual(env.boards[1][0].name,"變身後")
    def test_silenced_no_left(self):
        env=_env();f=Follower(_card(),summon_sick=False)
        f.silenced=True;env.boards[0]=[f];f.hp=0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.hp[1],20)
    def test_amulet_destroy_and_banish(self):
        env=_env()
        ent={"card":_card("離場護符","amulet"),"countdown":None}
        env.amulet_entities[0]=[ent];env.amulet_count[0]=1
        self.assertTrue(env._destroy_amulet_entity(0,ent))
        self.assertEqual(env.hp[1],17)
        ent2={"card":_card("離場護符","amulet"),"countdown":None}
        env.amulet_entities[0]=[ent2];env.amulet_count[0]=1
        self.assertTrue(env._banish_amulet_entity(0,ent2))
        self.assertEqual(env.hp[1],5)
    def test_compile_mapping(self):
        from compile_effects_llm import compile_card_rule_based
        out=compile_card_rule_based({"name":"測試","type":1,"cost":2,
            "atk":2,"life":2,"skill_text":"【入場曲】抽1張卡片。"
            "此從者離場時，對敵方主戰者造成2點傷害。"})
        triggers=[b["trigger"] for b in out["branches"]]
        self.assertIn("left_field",triggers)
        self.assertNotIn("last_words",triggers)

if __name__=="__main__":
    unittest.main()
