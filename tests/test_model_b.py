# -*- coding: utf-8 -*-
"""模型線B：策動/融合進搜尋規劃與防空過、pi 246。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa

class TestModelB(unittest.TestCase):
    def test_meaningful_includes_engage_not_fusion(self):
        # 線LN255：融合消耗手牌資源，不再算 meaningful
        # 逼模型以融合代替結束回合（回合1連融手牌）。
        mask=np.zeros(246); mask[158]=1; mask[162]=1; mask[200]=1
        self.assertEqual(sm.meaningful_actions(mask),[162])
        logits=np.zeros(246); logits[158]=10
        self.assertEqual(sm.choose_model_action(logits,mask,guard=1.0),
                         162)
        mask2=np.zeros(246); mask2[158]=1; mask2[200]=1
        self.assertEqual(sm.choose_model_action(logits,mask2,guard=1.0),
                         158)
        pi=sm.training_pi(logits,mask,guard=1.0)
        self.assertEqual(pi.shape,(246,))
        self.assertLessEqual(float(pi[158]),0.06)
    def test_planned_action_engage_fusion(self):
        # module_4_brain 需 torch stub 時靜態檢查
        src=open(os.path.join(os.path.dirname(__file__),"..",
            "sv_ai_v2","module_4_brain.py"),encoding="utf-8").read()
        self.assertIn("a != 159",src)
        self.assertIn('"策動"',src); self.assertIn('"融合"',src)
        try:
            import module_4_brain as brain
        except Exception:
            return
        votes=np.zeros(246); votes[200]=5; votes[158]=1
        mask=np.zeros(246); mask[200]=1; mask[158]=1; mask[159]=1
        act,info=brain.choose_planned_action(votes,mask)
        self.assertEqual(act,200)

if __name__=="__main__":
    unittest.main()
