# -*- coding: utf-8 -*-
"""線C11 增益/關鍵字 duration 稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def fol():
    return Follower({"name":"A","type":"follower","cost":2,
                     "atk":2,"hp":2,"effects_v2":{"branches":[]}},
                    summon_sick=False)
def spell(actions):
    return {"name":"S","type":"spell","cost":1,"effects_v2":{
        "branches":[{"trigger":"fanfare","condition_type":"none",
                     "actions":actions}]}}

class TestC11(unittest.TestCase):
    def test_next_turn_end_keyword(self):
        f=fol(); f.apply_keyword("ward","until_next_turn_end")
        f.remove_temp_effects(own_turn_end=False); self.assertTrue(f.ward)
        f.remove_temp_effects(own_turn_end=True); self.assertTrue(f.ward)
        f.remove_temp_effects(own_turn_end=False); self.assertTrue(f.ward)
        f.remove_temp_effects(own_turn_end=True); self.assertFalse(f.ward)
    def test_unknown_duration_not_permanent(self):
        f=fol(); f.apply_keyword("ward","until_foo")
        f.remove_temp_effects(); self.assertFalse(f.ward)
    def test_next_buff_and_unknown_buff(self):
        env=SVHeadlessEnv([],[],seed=1); f=fol(); env.boards[0]=[f]
        env.execute_compiled_branches(spell([{
            "action_type":"buff_ally","target":"all_my_followers",
            "value":2,"secondary_value":2,
            "duration":"until_next_turn_end"}]),
            trigger="fanfare",owner=0)
        self.assertEqual((f.atk,f.hp),(4,4))
        f.remove_temp_effects(own_turn_end=True)
        self.assertEqual((f.atk,f.hp),(4,4))
        f.remove_temp_effects(own_turn_end=False)
        self.assertEqual((f.atk,f.hp),(4,4))
        f.remove_temp_effects(own_turn_end=True)
        self.assertEqual((f.atk,f.hp),(2,2))
        env.execute_compiled_branches(spell([{
            "action_type":"buff_ally","target":"all_my_followers",
            "value":1,"secondary_value":0,"duration":"until_foo"}]),
            trigger="fanfare",owner=0)
        f.remove_temp_effects(); self.assertEqual(f.atk,2)
    def test_hand_deck_hp_floor_and_hand_kw(self):
        env=SVHeadlessEnv([],[],seed=1)
        env.decks[0]=[{"name":"D","type":"follower","cost":1,
                       "atk":1,"hp":1}]
        env.execute_compiled_branches(spell([{
            "action_type":"buff_deck_followers","value":0,
            "secondary_value":-3}]),trigger="fanfare",owner=0)
        self.assertEqual(env.decks[0][0]["hp"],1)
        c={"name":"H","type":"follower","cost":1,"atk":1,"hp":1}
        sp={"name":"P","type":"spell","cost":1}
        env.hands[0]=[c,sp]
        env.execute_compiled_branches(spell([{
            "action_type":"gain_keyword_hand","keyword":"storm",
            "duration":"until_end_of_turn"}]),
            trigger="fanfare",owner=0)
        self.assertIn("storm",c["keywords"])
        self.assertNotIn("keywords",sp)
        env._expire_hand_temp_keywords(0)
        self.assertNotIn("storm",env.hands[0][0]["keywords"])
    def test_clone_silence_next(self):
        f=fol(); f.apply_keyword("ward","until_next_turn_end")
        g=f.clone(); self.assertEqual(g.temp_keywords_next_end,["ward"])
        f.silence("until_end_of_turn"); self.assertFalse(f.ward)
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

if __name__=="__main__":
    unittest.main()
