"""Step134 hydrogen建議。python tests/test_step134.py"""
import os,sys,types,unittest,tempfile
import numpy as np
for n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(n,types.ModuleType(n))
p=types.ModuleType("pydantic");p.BaseModel=object;p.Field=lambda *a,**k:None
sys.modules.setdefault("pydantic",p)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"sv_ai_v2"))
import shared_model as sm, reward_system as rs
class T(unittest.TestCase):
    def test_lr_threshold_replay(self):
        self.assertEqual(sm.SANDBOX_LR,3e-4)
        self.assertEqual(sm.planned_train_steps(512),8)
        self.assertEqual(sm.planned_train_steps(100000),sm.SANDBOX_MAX_TRAIN_STEPS*2)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d,"data"))
            samples=[((np.zeros(32),np.zeros((9,24)),np.zeros((5,24)),np.zeros((5,24))),np.eye(160)[0],0.0) for _ in range(10)]
            self.assertTrue(sm.append_training_samples(samples,base_dir=d)["ok"])
            info=sm.train_on_sandbox_buffer(base_dir=d)
            self.assertTrue(info["accumulating"]); self.assertIn("512",info["error"])
            print("[diag] accumulating",info["new_samples"],info["lr"])
    def test_guard_anneal(self):
        self.assertEqual(sm.guard_strength(0),1.0); self.assertEqual(sm.guard_strength(10000),sm.GUARD_MIN)  # 線KY255下限
        self.assertAlmostEqual(sm.guard_strength(6000),0.625)
        mask=np.zeros(160);mask[0]=1;mask[158]=1
        logits=np.zeros(160);logits[158]=10
        self.assertEqual(sm.choose_model_action(logits,mask,guard=1.0),0)
        self.assertEqual(sm.choose_model_action(logits,mask,guard=0.0),158)  # 解除
        self.assertLessEqual(float(sm.training_pi(logits,mask,guard=1.0)[158]),0.051)
        self.assertGreater(float(sm.training_pi(logits,mask,guard=0.0)[158]),0.4)
        # 空過懲罰保留
        self.assertEqual(rs.PASS_PENALTY,0.02)  # Step135
    def test_shaping_decay_potential(self):
        self.assertEqual(rs.shaping_scale(0),1.0); self.assertAlmostEqual(rs.shaping_scale(50000),0.1)  # Step135
        early=rs.state_shaping([20,10],[20,0],0,total_steps=0)
        late=rs.state_shaping([20,10],[20,0],0,total_steps=50000)
        self.assertGreater(early,late); self.assertAlmostEqual(late/early,0.1,places=5)
        self.assertAlmostEqual(rs.potential_shaping(0.1,0.2),0.99*0.2-0.1)
        print(f"[diag] shaping early={early:.4f} late={late:.4f}")
    def test_metrics_wiring(self):
        src=open(os.path.join(ROOT,"sv_ai_v2","ladder_sandbox.py"),encoding="utf-8").read()
        for k in ("entropy","費用利用率","平均結束回合","對規則AI勝率"): self.assertIn(k,src)
        src2=open(os.path.join(ROOT,"sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        self.assertIn("AdamW",src2); self.assertIn("clip_grad_norm_",src2)
if __name__=="__main__": unittest.main(verbosity=2)
