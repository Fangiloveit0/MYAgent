# -*- coding: utf-8 -*-
"""Step215 特徵擴充 GLOBAL32/ITEM24。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from config import GLOBAL_DIM, ITEM_DIM  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa
class _DB:
    def card_to_feature_vector(self,c):
        import numpy as np
        v=np.zeros(ITEM_DIM,dtype=np.float32);v[3]=1.0;return v
class Test215(unittest.TestCase):
    def test_shapes_and_features(self):
        self.assertEqual((GLOBAL_DIM,ITEM_DIM),(32,24))
        env=SVHeadlessEnv([],[],seed=215)
        env.hands=[[{"name":"奧義","type":"follower","cost":5,
                     "atk":5,"hp":5,"class_id":0,
                     "fused_count":2,"spellboost_count":3,
                     "effects_v2":{"branches":[
                         {"trigger":"fusion","actions":[]}]}}],[]]
        env.boards=[[],[]];env.decks=[[],[]];env.turn=9
        env.evidence_count=[3,1];env.faith_count=[7,2]
        env.rally_count=[10,4];env.fusion_count=[2,0]
        env.emblems=[[{"name":"紋"}],[]]
        env._enter_amulet_entity(0,{"name":"護符","type":"amulet",
            "cost":2,"effects_v2":{"branches":[]}},countdown=2)
        g,hand,myb,oppb, _ids=env.encode_structured_state(_DB())
        self.assertEqual(g.shape,(32,));self.assertEqual(hand.shape,(9,24))
        self.assertEqual(myb.shape,(5,24))
        self.assertAlmostEqual(float(g[18]),0.3)
        self.assertAlmostEqual(float(g[20]),0.7)
        self.assertAlmostEqual(float(g[22]),0.5)
        self.assertAlmostEqual(float(hand[0,16]),9/15)
        self.assertAlmostEqual(float(hand[0,17]),0.4)
        self.assertEqual(float(hand[0,18]),1.0)
        self.assertEqual(float(myb[0,16]),1.0)
        self.assertAlmostEqual(float(myb[0,17]),3/11)
if __name__=="__main__":
    unittest.main()
