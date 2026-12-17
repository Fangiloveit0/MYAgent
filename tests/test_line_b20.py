# -*- coding: utf-8 -*-
"""線B20 訓練更新二輪：壞輸入防護（探測重現後修）。"""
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

class TestB20(unittest.TestCase):
    def test_guard_entropy_bad_steps(self):
        self.assertEqual(sm.guard_strength(float("nan")),1.0)
        self.assertEqual(sm.guard_strength(float("inf")),1.0)
        self.assertEqual(sm.guard_strength(10000),sm.GUARD_MIN)  # 線KY255
        self.assertEqual(sm.entropy_coef(float("nan")),0.015)
        self.assertAlmostEqual(sm.entropy_coef(10000),0.005)
    def test_planned_batch_inf(self):
        self.assertEqual(sm.planned_train_steps(512,float("inf")),8)
        self.assertEqual(sm.planned_train_steps(512,float("nan")),8)
    def test_awr_bad_beta_wmax(self):
        for kw in ({"beta":float("nan")},{"beta":-1},{"beta":"x"},
                   {"w_max":float("nan")},{"w_max":-5},{"w_max":0}):
            w,ess=sm.awr_weights([1,-1,0],**kw)
            self.assertTrue(all(math.isfinite(x) and x>=0 for x in w),kw)
            self.assertAlmostEqual(float(w.mean()),1.0,places=6)
            self.assertTrue(math.isfinite(ess))
    def test_health_nan_alerts(self):
        h=sm.training_health({"entropy":float("nan"),
            "awr_ess":float("inf"),"param_delta":float("nan")},
            value_ev=float("nan"))
        self.assertFalse(h["ok"]); self.assertGreaterEqual(len(h["alerts"]),4)
        self.assertTrue(sm.training_health({"entropy":1.0})["ok"])
    def test_weighted_k_bad(self):
        self.assertEqual(sm.weighted_sample_indices([1,1],float("nan")),[])
        self.assertEqual(len(sm.weighted_sample_indices([1,1],1)),1)
    def test_brain_guards_static(self):
        src=_src("module_4_brain.py")
        for fn in ("temperature_for_step","sample_action_from_pi",
                   "gradient_updates_for_episode"):
            seg=src.split(f"def {fn}")[1].split("\ndef ")[0]
            self.assertIn("isfinite",seg,fn)
        ssrc=_src("shared_model.py")
        self.assertIn("_safe_int",ssrc.split(
            "def train_on_sandbox_buffer")[1])

if __name__=="__main__":
    unittest.main()
