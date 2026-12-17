# -*- coding: utf-8 -*-
"""線E11 buffer多樣性/重播比例。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from shared_model import planned_train_steps  # noqa

class TestE11(unittest.TestCase):
    def test_planned_steps_sanitize(self):
        self.assertEqual(planned_train_steps(512,128),8)
        self.assertEqual(planned_train_steps(4096,128),64)
        self.assertEqual(planned_train_steps(float("nan"),128),0)
        self.assertEqual(planned_train_steps("x",128),0)
        # batch<=0/NaN 回退128，不暴增重播
        self.assertEqual(planned_train_steps(512,0),8)
        self.assertEqual(planned_train_steps(512,float("nan")),8)
    def test_batch_sampling_source(self):
        src=open(os.path.join(os.path.dirname(__file__),"..",
            "sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        self.assertIn("replace=False",src)
        self.assertIn("_cum) * 1000003",src)

if __name__=="__main__":
    unittest.main()
