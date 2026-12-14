# -*- coding: utf-8 -*-
"""模型線A：訓練管線維度同步 GLOBAL32/ITEM24/ACTION246。"""
import os, sys, tempfile, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import shared_model, parallel_training  # noqa
from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM  # noqa

def _sample():
    state=(np.zeros(32,np.float32),np.zeros((9,24),np.float32),
           np.zeros((5,24),np.float32),np.zeros((5,24),np.float32))
    pi=np.zeros(246,np.float32); pi[158]=1.0
    return (state,pi,0.5)

class TestModelA(unittest.TestCase):
    def test_contract_dims(self):
        self.assertEqual((GLOBAL_DIM,ITEM_DIM,ACTION_SIZE),(32,24,246))
        self.assertEqual(shared_model._STATE_SHAPES,
                         ((32,),(9,24),(5,24),(5,24)))
        self.assertEqual(parallel_training.STATE_SHAPES,
                         shared_model._STATE_SHAPES)
        self.assertEqual(parallel_training.PI_SIZE,246)
        self.assertEqual(shared_model.BUFFER_SCHEMA,2)
    def test_buffer_roundtrip_new_shapes(self):
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"buf.npz")
            info=shared_model.append_training_samples(
                [_sample()],path=path)
            self.assertTrue(info["ok"],info)
            loaded=shared_model.load_buffer_arrays(path=path)
            self.assertIsNotNone(loaded)
            arrays,meta=loaded
            self.assertEqual(arrays["g"].shape,(1,32))
            self.assertEqual(arrays["hand"].shape,(1,9,24))
            self.assertEqual(arrays["pi"].shape,(1,246))
            self.assertEqual(meta["schema"],2)
    def test_old_shapes_rejected(self):
        arrays={"g":np.zeros((1,18)),"hand":np.zeros((1,9,16)),
                "my_b":np.zeros((1,5,16)),"opp_b":np.zeros((1,5,16)),
                "pi":np.zeros((1,246)),"target":np.zeros(1)}
        self.assertFalse(shared_model._validate_arrays(arrays))
    def test_parallel_validate(self):
        result={"episode":1,"winner":0,"steps":1,
                "samples":[_sample()]}
        self.assertEqual(
            parallel_training.validate_episode_result(result),[])

if __name__=="__main__":
    unittest.main()
