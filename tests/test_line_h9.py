# -*- coding: utf-8 -*-
"""線H9：clone 卡 dict 不與本體共享。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    env=SVHeadlessEnv([],[],seed=9)
    env.hands=[[{"name":"h","type":"follower","cost":2,"atk":2,
        "hp":2,"keywords":["ward"],
        "effects_v2":{"keywords":["ward"],"branches":[]},
        "_buff_base":{"atk":2,"hp":2,"keywords":["ward"],
                      "v2_keywords":["ward"]}}],[]]
    env.decks=[[],[]];env.boards=[[],[]]
    card={"name":"護符","type":"amulet","cost":2,"countdown":3,
          "effects_v2":{"branches":[]}}
    env._enter_amulet_entity(0,card)
    env.pending_act=[[env.amulet_entities[0][0]["card"]],[]]
    env.emblems=[[{"name":"紋章","countdown":2,
                   "effects_v2":{"branches":[]}}],[]]
    env.graveyard_cards=[[{"name":"墓","type":"follower",
        "cost":1,"atk":1,"hp":1,"keywords":[]}],[]]
    return env

class TestH9(unittest.TestCase):
    def test_clone_card_dicts_isolated(self):
        env=_env();c=env.clone()
        c.hands[0][0]["keywords"].append("storm")
        c.hands[0][0]["effects_v2"]["keywords"].append("storm")
        c.hands[0][0]["_buff_base"]["keywords"].append("storm")
        c.amulet_entities[0][0]["card"]["countdown"]=99
        c.pending_act[0][0]["cost"]=99
        c.emblems[0][0]["effects_v2"]["keywords"]=["storm"]
        # 線CG255：池條目共享不可變、list 獨立
        c.graveyard_cards[0].append({"name":"x"})
        self.assertEqual(env.hands[0][0]["keywords"],["ward"])
        self.assertEqual(
            env.hands[0][0]["effects_v2"]["keywords"],["ward"])
        self.assertEqual(
            env.hands[0][0]["_buff_base"]["keywords"],["ward"])
        self.assertEqual(
            env.amulet_entities[0][0]["card"]["countdown"],3)
        self.assertEqual(env.pending_act[0][0]["cost"],2)
        self.assertNotIn("keywords",env.emblems[0][0]["effects_v2"])
        self.assertEqual(len(env.graveyard_cards[0]),1)

    def test_clone_identity_preserved(self):
        env=_env();c=env.clone()
        self.assertIs(c.pending_act[0][0],
                      c.amulet_entities[0][0]["card"])
        self.assertIsNot(c.pending_act[0][0],env.pending_act[0][0])

    def test_clone_mask_and_rng(self):
        env=_env();c=env.clone()
        self.assertEqual(list(env.get_legal_mask()),
                         list(c.get_legal_mask()))
        self.assertEqual([env.rng.randrange(100) for _ in range(3)],
                         [c.rng.randrange(100) for _ in range(3)])

if __name__=="__main__":
    unittest.main()
