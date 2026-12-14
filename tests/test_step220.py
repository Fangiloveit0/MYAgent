# -*- coding: utf-8 -*-
"""Step220 Nai：連擊靜態減費含本卡。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

class Test220(unittest.TestCase):
    def test_combo_static_cost_includes_self(self):
        env=SVHeadlessEnv([],[],seed=220)
        card={"name":"連擊減費","type":"follower","cost":5,
              "atk":3,"hp":3,"effects_v2":{"branches":[{
                  "trigger":"fanfare","condition_type":"combo",
                  "condition_threshold":3,"actions":[{
                      "action_type":"cost_reduce_self",
                      "value":2}]}]}}
        env.combo_count=[2,0]
        self.assertEqual(env._effective_cost(card),3)
        env.combo_count=[1,0]
        self.assertEqual(env._effective_cost(card),5)

if __name__=="__main__":
    unittest.main()
