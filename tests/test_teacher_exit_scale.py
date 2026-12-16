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
    def test_exit_scale_bounds(self):
        self.assertEqual(sm.teacher_exit_scale(40,100),1.0)   # 分歧40%全權
        self.assertEqual(sm.teacher_exit_scale(90,100),1.0)
        self.assertEqual(sm.teacher_exit_scale(10,100),0.0)   # 分歧10%退場
        self.assertEqual(sm.teacher_exit_scale(0,100),0.0)
        self.assertAlmostEqual(sm.teacher_exit_scale(25,100),0.5)
    def test_exit_scale_insufficient_evidence(self):
        self.assertEqual(sm.teacher_exit_scale(0,49),1.0)     # 樣本不足不退場
        self.assertEqual(sm.teacher_exit_scale(0,0),1.0)
        self.assertEqual(sm.teacher_exit_scale("bad",100),1.0)
        self.assertEqual(sm.teacher_exit_scale(200,100),1.0)  # 不可能值不捏造
        self.assertEqual(sm.teacher_exit_scale(float("nan"),100),1.0)
    def test_distill_rate_scaled(self):
        self.assertAlmostEqual(sm.teacher_distill_rate(0),0.05)          # 預設不變
        self.assertAlmostEqual(sm.teacher_distill_rate(999999),0.0)     # 步數下限不變
        self.assertAlmostEqual(sm.teacher_distill_rate(999999,0.0),0.0)  # 追上後退場至0
        self.assertAlmostEqual(sm.teacher_distill_rate(0,0.5),0.025)
        self.assertAlmostEqual(sm.teacher_distill_rate(0,"bad"),0.05)   # 壞權重回全權
    def test_pi_mix_scaled_and_agree_damped(self):
        self.assertAlmostEqual(sm.teacher_pi_mix(),0.75)
        self.assertAlmostEqual(sm.teacher_pi_mix(0.0),0.0)
        self.assertAlmostEqual(sm.teacher_pi_mix(0.5),0.375)
        self.assertAlmostEqual(sm.teacher_pi_mix(1.0,agree=True),0.375)  # 一致減半防自我確認
        pi=np.zeros(246,dtype=np.float32);pi[158]=0.8;pi[127]=0.2
        out=sm.blend_teacher_pi(pi,127,mix=sm.teacher_pi_mix(0.0))
        self.assertAlmostEqual(float(out[127]),0.2,places=5)             # 退場後不動pi
    def test_search_priority_over_teacher(self):
        src=open(os.path.join(ROOT,"sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        # 搜尋專家同一步已套用時老師不得覆蓋執行作/pi；斬殺線亦優先
        self.assertIn("and not _line and not _search_applied",src)
        self.assertIn("teacher_general_disagreements",src)
        self.assertIn("teacher_exit_scale",src)
    def test_contract(self):
        self.assertEqual(sm.BUFFER_SCHEMA,2);self.assertEqual(sm._ACTION_SIZE,246)
if __name__=="__main__":unittest.main()
