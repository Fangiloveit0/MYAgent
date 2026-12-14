# -*- coding: utf-8 -*-
"""模型線G2：PFSP 權重 NaN/inf 防護與保底。"""
import os, random, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from curriculum import pfsp_deck_weights  # noqa
from shared_model import weighted_sample_indices  # noqa

class TestG2(unittest.TestCase):
    def test_nan_inf_not_poison(self):
        w=pfsp_deck_weights([
            {"origin":"representative","cr":float("nan"),
             "winrate":float("inf")},
            {"origin":"user_imported","cr":99999,
             "winrate":float("nan")}])
        self.assertAlmostEqual(sum(w),1.0)
        self.assertTrue(all(0<=x<=1 for x in w))
    def test_floors_and_hard_opponent(self):
        entries=[{"origin":"representative","cr":1500,
                  "winrate":0.5}]*14+[
                  {"origin":"user_imported","cr":1500,
                   "winrate":0.5},
                  {"origin":"evolved_variant","cr":2100,
                   "winrate":0.1}]
        w=pfsp_deck_weights(entries)
        self.assertAlmostEqual(sum(w),1.0)
        self.assertGreaterEqual(sum(w[:14]),0.35)
        self.assertGreaterEqual(w[14],0.15)
        self.assertGreater(w[15],w[0])
    def test_weighted_sample_nan(self):
        idx=weighted_sample_indices(
            [float("nan"),1.0,1.0],2,random.Random(1))
        self.assertEqual(len(idx),2)
        self.assertNotIn(0,idx)
    def test_empty(self):
        self.assertEqual(pfsp_deck_weights([]),[])

if __name__=="__main__":
    unittest.main()
