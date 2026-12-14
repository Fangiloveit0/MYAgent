# -*- coding: utf-8 -*-
"""模型D2：ladder CR/回饋 buffer 健壯性。"""
import json, os, sys, tempfile, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import ladder_cr as lc  # noqa
import shared_model as sm  # noqa

class TestD2(unittest.TestCase):
    def test_load_state_non_dict(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d,"data"))
            with open(os.path.join(d,"data","ladder_cr.json"),"w") as f:
                f.write("[1,2]")
            self.assertEqual(lc.load_state(d)["model_cr"],1500.0)
    def test_record_negative_counts_clamped(self):
        st=lc.default_state()
        lc.record_matches(st,{"x":{"wins":-2,"losses":3}})
        self.assertEqual((st["model_games"],st["model_wins"],
                          st["model_losses"]),(3,0,3))
    def test_validate_rejects_nan_pi(self):
        arr={"g":np.zeros((1,32),np.float16),
             "hand":np.zeros((1,9,24),np.float16),
             "my_b":np.zeros((1,5,24),np.float16),
             "opp_b":np.zeros((1,5,24),np.float16),
             "pi":np.full((1,246),np.nan,np.float16),
             "target":np.array([0.0],np.float32)}
        self.assertFalse(sm._validate_arrays(arr))
        arr["pi"]=np.zeros((1,246),np.float16); arr["pi"][0,0]=1
        self.assertTrue(sm._validate_arrays(arr))
    def test_sandbox_fingerprint_sync_static(self):
        src=open(os.path.join(os.path.dirname(__file__),"..",
            "sv_ai_v2","ladder_sandbox.py"),encoding="utf-8").read()
        self.assertIn('"fingerprint": _tr[',src)
        self.assertIn("_bw = (_bw + [1.0]",src)

if __name__=="__main__":
    unittest.main()
