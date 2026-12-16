import os,sys,types,unittest
import numpy as np
for n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(n,types.ModuleType(n))
p=types.ModuleType("pydantic");p.BaseModel=object;p.Field=lambda *a,**k:None
sys.modules.setdefault("pydantic",p)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"sv_ai_v2"))
import shared_model as sm
class T(unittest.TestCase):
    def test_distill_rate(self):
        self.assertAlmostEqual(sm.teacher_distill_rate(0),0.20)
        self.assertAlmostEqual(sm.teacher_distill_rate(50000),0.125)
        self.assertAlmostEqual(sm.teacher_distill_rate(999999),0.05)
        self.assertAlmostEqual(sm.teacher_distill_rate("bad"),0.20)
    def test_pi_mix_stronger(self):
        pi=np.zeros(246,dtype=np.float32);pi[158]=0.8;pi[127]=0.2
        out=sm.blend_teacher_pi(pi,127)
        self.assertAlmostEqual(float(out[127]),0.8,places=5)
    def test_wiring_general(self):
        src=open(os.path.join(ROOT,"sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        self.assertIn("_general_query",src);self.assertIn("teacher_disagreements",src)
        self.assertIn("action != END_TURN_ACTION",src)
    def test_contract(self):
        self.assertEqual(sm.BUFFER_SCHEMA,2);self.assertEqual(sm._ACTION_SIZE,246)
if __name__=="__main__":unittest.main()
