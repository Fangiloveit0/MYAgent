# -*- coding: utf-8 -*-
"""線A8：土之印/大地之魔片/土之秘術稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
sys.path.insert(0, os.path.dirname(__file__))
from test_step137 import _env, _sigil, _card, _branch, _act  # noqa
from module_2_simulator import Follower  # noqa

class TestA8(unittest.TestCase):
    def test_opp_bounce_sigil_blocked(self):
        env=_env(); env._enter_amulet_entity(1,_sigil())
        env._adjust_earth_sigils(1,2)
        card=_card('x',ctype='spell',branches=[_branch(
            'fanfare',[_act('bounce_follower',1,
                            target='chosen_opp_card')])])
        card['effects_v2']['target_mode']='opp_card'
        env.execute_compiled_branches(
            card,trigger='fanfare',owner=0,chosen_opp=0)
        self.assertEqual(env.earth_sigils[1],3)
        self.assertEqual(len(env.amulet_entities[1]),1)
        self.assertEqual(env.hands[1],[])

    def test_own_bounce_sigil_allowed(self):
        env=_env(); env._enter_amulet_entity(0,_sigil())
        card=_card('x',ctype='spell',branches=[_branch(
            'fanfare',[_act('bounce_follower',1,
                            target='chosen_my_card')])])
        card['effects_v2']['target_mode']='my_card'
        env.execute_compiled_branches(
            card,trigger='fanfare',owner=0,chosen_my=0)
        self.assertEqual(env.earth_sigils[0],0)
        self.assertEqual(len(env.hands[0]),1)

    def test_full_board_merge_13_plus_1(self):
        env=_env()
        env.boards[0]=[Follower(_card(f'f{i}')) for i in range(4)]
        env._adjust_earth_sigils(0,13)
        env._adjust_earth_sigils(0,1)
        self.assertEqual(env.earth_sigils[0],14)
        self.assertEqual(env._board_slots_used(0),5)

    def test_earth_rite_consumes_and_hand_trigger(self):
        env=_env(); env._adjust_earth_sigils(0,3)
        env.hands[0]=[_card('手牌',ctype='spell',branches=[
            _branch('hand_earth_rite',[_act('draw',1)])])]
        card=_card('x',ctype='spell',branches=[_branch(
            'fanfare',[_act('draw',1)],condition_type='earth_rite',
            condition_threshold=2)])
        env.execute_compiled_branches(card,trigger='fanfare',owner=0)
        self.assertEqual(env.earth_sigils[0],1)
        self.assertEqual(len(env.hands[0]),3)

if __name__=="__main__":
    unittest.main()
