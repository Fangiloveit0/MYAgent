"""線LI255 論文機制再引入：DAgger教師糾正+KL錨。"""
import os, sys, types, unittest
import numpy as np
for n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
p=types.ModuleType("pydantic"); p.BaseModel=object; p.Field=lambda *a,**k: None
sys.modules.setdefault("pydantic",p)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"sv_ai_v2"))
import shared_model as sm

class _Env:
    def __init__(self,turn=6,hand=None):
        self.turn=turn; self.hands=[hand or [],[]]
        self.cur_pp=[3,0]; self.max_pp=[6,0]
def _mask(*acts):
    m=np.zeros(246); m[158]=1
    for a in acts: m[a]=1
    return m

class TestTeacher(unittest.TestCase):
    def test_rate_decay_floor(self):
        self.assertAlmostEqual(sm.teacher_correction_rate(0),0.5)
        self.assertAlmostEqual(sm.teacher_correction_rate(25000),0.35)
        self.assertAlmostEqual(sm.teacher_correction_rate(999999),0.2)
        self.assertAlmostEqual(sm.teacher_correction_rate("bad"),0.5)
    def test_query_attack_or_develop(self):
        self.assertTrue(sm.teacher_query_state(_Env(),0,_mask(128)))
        self.assertTrue(sm.teacher_query_state(_Env(hand=[{"type":"follower"}]),0,_mask(0)))
        self.assertTrue(sm.teacher_query_state(_Env(hand=[{"type":2}]),0,_mask(0)))
    def test_query_spell_hold_not_queried(self):
        self.assertFalse(sm.teacher_query_state(_Env(hand=[{"type":"spell"}]),0,_mask(0)))
        # 線ME255：打臉教師不分回合
        self.assertTrue(sm.teacher_query_state(_Env(turn=3),0,_mask(127)))
        self.assertFalse(sm.teacher_query_state(None,0,None))
    def test_blend_pi(self):
        pi=np.zeros(246,dtype=np.float32); pi[158]=0.8; pi[127]=0.2
        out=sm.blend_teacher_pi(pi,127)
        self.assertAlmostEqual(float(out.sum()),1.0,places=5)
        self.assertAlmostEqual(float(out[127]),0.8,places=5)  # mix 0.50->0.75
        self.assertAlmostEqual(float(out[158]),0.2,places=5)
    def test_blend_bad(self):
        pi=np.zeros(246,dtype=np.float32); pi[158]=1
        out=sm.blend_teacher_pi(pi,9999)
        self.assertAlmostEqual(float(out[158]),1.0,places=5)
    def test_wiring_source(self):
        src=open(os.path.join(ROOT,"sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        self.assertIn("teacher_corrections",src)
        self.assertIn("make_heuristic_greedy_policy",src)
        self.assertIn("KL_ANCHOR_COEF * _kl_loss",src)
        self.assertIn("kl_anchor_loss",src)
        # 回放局不糾正、斬殺優先
        self.assertIn('game["replay"] is None',src)
        self.assertIn("not _line",src)
    def test_adapter_feeds_pooling(self):
        src=open(os.path.join(ROOT,"sv_ai_v2","module_4_brain.py"),encoding="utf-8").read()
        self.assertIn("def pool_items",src)
        self.assertIn("pool_items(hand_items, hand_mask)",src)
        self.assertIn("pool_items(my_items, my_mask)",src)
        self.assertIn("pool_items(opp_items, opp_mask)",src)
    def test_contract_unchanged(self):
        self.assertEqual(sm.BUFFER_SCHEMA,2)
        self.assertEqual(sm._ACTION_SIZE,246)
if __name__=="__main__":
    unittest.main()
