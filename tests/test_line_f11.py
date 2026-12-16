# -*- coding: utf-8 -*-
"""線F11 value/policy 損失平衡。"""
import os, sys, types, unittest
import numpy as np
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import shared_model as sm  # noqa

class TestF11(unittest.TestCase):
    def test_awr_weights_mean_one(self):
        rng = np.random.default_rng(11)
        for adv in (rng.normal(0, 0.7, 128),
                    np.where(rng.random(128) < 0.5, 1.0, -1.0),
                    np.where(rng.random(128) < 0.8, 0.3, -1.2),
                    [1.0, 0.5, 0.0, -0.5, -1.0]):
            w, ess = sm.awr_weights(adv)
            self.assertAlmostEqual(float(w.mean()), 1.0, places=9)
            self.assertTrue(0 < ess <= 1)
        w, _ = sm.awr_weights([1.0, 0.5, 0.0, -0.5, -1.0])
        self.assertTrue(all(w[i] > w[i+1] for i in range(4)))
        w2, _ = sm.awr_weights([0.0] * 10)
        self.assertTrue(np.allclose(w2, 1.0))
        w3, ess3 = sm.awr_weights([])
        self.assertEqual(w3.size, 0); self.assertEqual(ess3, 0.0)

    def test_entropy_masked_to_support(self):
        src = open(os.path.join(ROOT, "sv_ai_v2",
                                "shared_model.py"),
                   encoding="utf-8").read()
        self.assertIn("masked_fill(~_support", src)  # LQ255 支撐=pi>0∪{act}
        self.assertNotIn("entropy = -(logp.exp() * logp)", src)

    def test_main_diag_split(self):
        src = open(os.path.join(ROOT, "sv_ai_v2",
                                "module_4_brain.py"),
                   encoding="utf-8").read()
        for k in ("policy_loss_ema", "value_loss_ema",
                  "_value_loss = F.mse_loss(v_pred, z_b)"):
            self.assertIn(k, src)

if __name__ == "__main__":
    unittest.main()
