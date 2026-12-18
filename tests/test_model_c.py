# -*- coding: utf-8 -*-
"""模型線C：AWR/value 健康警戒可觀測。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import shared_model as sm  # noqa
import reward_system as rs  # noqa

class TestModelC(unittest.TestCase):
    def test_health_awr_param_fingerprint(self):
        bad=sm.training_health({"awr_ess":0.05,"param_delta":0,
            "fingerprint_before":"a","fingerprint_after":"a"},
            value_ev=0.1)
        self.assertFalse(bad["ok"]); self.assertEqual(len(bad["alerts"]),4)
        ok=sm.training_health({"awr_ess":0.5,"param_delta":0.1,
            "fingerprint_before":"a","fingerprint_after":"b"},
            value_ev=0.5)
        self.assertTrue(ok["ok"])
    def test_reward_ordering_and_hint(self):
        self.assertGreater(rs.training_value_target(0,0),
                           rs.training_value_target(-1,0))
        self.assertIn("±0.15", rs.REWARD_MECHANISM_HINT)
    def test_train_log_fields_static(self):
        src=open(os.path.join(os.path.dirname(__file__),"..",
            "sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        for k in ("policy_loss","value_loss","train_entropy","_ev_z"):
            self.assertIn(k,src)

if __name__=="__main__":
    unittest.main()
