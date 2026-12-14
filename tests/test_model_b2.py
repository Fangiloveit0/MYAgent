# -*- coding: utf-8 -*-
"""模型線B2：梯度更新 lr/裁剪/損失權重守衛。"""
import math, os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import shared_model as sm  # noqa

def _src(name):
    return open(os.path.join(os.path.dirname(__file__),"..",
        "sv_ai_v2",name),encoding="utf-8").read()

class TestModelB2(unittest.TestCase):
    def test_sanitize_lr(self):
        self.assertEqual(sm.sanitize_lr(3e-4),3e-4)
        for bad in (0,-1,float("nan"),float("inf"),None,"x"):
            self.assertEqual(sm.sanitize_lr(bad),sm.SANDBOX_LR)
        self.assertLessEqual(sm.sanitize_lr(10.0),sm.MAX_LR)
    def test_loss_weight_constants(self):
        self.assertEqual(sm.VALUE_LOSS_WEIGHT,0.5)
        self.assertEqual(sm.GRAD_CLIP_NORM,1.0)
        src=_src("shared_model.py")
        self.assertIn("VALUE_LOSS_WEIGHT * _value_loss",src)
        self.assertIn("sanitize_lr(lr)",src)
        # 梯度範數非有限中止且不寫權重
        self.assertIn("梯度範數非有限",src)
    def test_brain_guards(self):
        src=_src("module_4_brain.py")
        self.assertIn("POLICY_LOSS_WEIGHT",src)
        self.assertIn("VALUE_LOSS_WEIGHT",src)
        self.assertIn("loss 非有限",src)
        self.assertIn("梯度範數非有限",src)
        # clip 對 nan/inf 回退預設而非把 nan 傳入 clip
        self.assertIn("math.isfinite",src.split(
            "def clip_gradients")[1].split("def ")[0])
        # lr 排程對無效 base/min_ratio 防護
        seg=src.split("def lr_for_episode")[1].split("def ")[0]
        self.assertIn("isfinite",seg)

if __name__=="__main__":
    unittest.main()
