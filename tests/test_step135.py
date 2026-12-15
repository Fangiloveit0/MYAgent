"""Step135 hydrogen三次諮詢採納。python tests/test_step135.py"""
import os,sys,types,unittest,random
import numpy as np
for n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(n,types.ModuleType(n))
p=types.ModuleType("pydantic");p.BaseModel=object;p.Field=lambda *a,**k:None
sys.modules.setdefault("pydantic",p)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"sv_ai_v2"))
import shared_model as sm, reward_system as rs, curriculum as cu
class T(unittest.TestCase):
    def test_awr_weights(self):
        w,ess=sm.awr_weights([1.0,0.5,0.0,-0.5,-1.0])
        self.assertTrue(all(w[i]>w[i+1] for i in range(4)))  # 高adv權重大
        self.assertLessEqual(float(w.max()),sm.AWR_W_MAX)
        self.assertTrue(0<ess<=1)
        w2,_=sm.awr_weights([0.0]*10); self.assertTrue(np.allclose(w2,1.0))
        self.assertAlmostEqual(sm.entropy_coef(0),0.015)
        self.assertAlmostEqual(sm.entropy_coef(10000),0.005)
        print(f"[diag] awr w={np.round(w,3)} ess={ess:.3f}")
    def test_explore_sampling_guard(self):
        mask=np.zeros(160);mask[0]=1;mask[1]=1;mask[158]=1
        logits=np.zeros(160);logits[158]=10;logits[0]=1
        rng=random.Random(7)
        acts=[sm.sample_model_action(logits,mask,guard=1.0,rng=rng,explore=1.0) for _ in range(200)]
        self.assertNotIn(158,acts)  # 探索不空過
        self.assertEqual(sm.explore_rate(0),0.15);self.assertEqual(sm.explore_rate(5000),0.10);self.assertEqual(sm.explore_rate(20000),0.05)
        # explore=0 等同 argmax 遮罩
        self.assertEqual(sm.sample_model_action(logits,mask,guard=1.0,explore=0),0)
    def test_pfsp_and_curriculum(self):
        e=([{"origin":"user_imported","cr":1500,"winrate":0.5}]
           +[{"origin":"representative","cr":1500,"winrate":0.5}]*14
           +[{"origin":"evolved_variant","cr":1800,"winrate":0.3}]*10)
        w=cu.pfsp_deck_weights(e)
        self.assertAlmostEqual(sum(w),1.0,places=6)
        self.assertGreaterEqual(w[0],0.15)          # 匯入保底
        self.assertGreaterEqual(sum(w[1:15]),0.35)  # 主流保底
        self.assertGreater(w[15],w[1])              # 高CR低勝率變體>主流單套
        self.assertEqual(cu.pfsp_deck_weights([]),[])
        self.assertEqual(cu.sandbox_curriculum_phase(0)["phase"],"P1")
        self.assertEqual(cu.sandbox_curriculum_phase(5000)["control_cap"],0.20)
        self.assertEqual(cu.sandbox_curriculum_phase(20000)["phase"],"P3")
        plan=cu.validation_match_plan([f"m{i}" for i in range(14)])
        self.assertEqual(len(plan),140)
        self.assertEqual(plan,cu.validation_match_plan([f"m{i}" for i in range(14)]))  # 固定種子重現
        print(f"[diag] pfsp imported={w[0]:.3f} meta={sum(w[1:15]):.3f} variant={w[15]:.3f}")
    def test_health_and_reward(self):
        ok=sm.training_health({"entropy":0.6,"pp_utilization":0.9,"pass_with_play_rate":0.01,"avg_end_turn":8.5},value_ev=0.5)
        self.assertTrue(ok["ok"])
        bad=sm.training_health({"entropy":0.1,"pp_utilization":0.4,"pass_with_play_rate":0.2,"avg_end_turn":15},value_ev=0.05)
        self.assertFalse(bad["ok"]);self.assertEqual(len(bad["alerts"]),5)
        self.assertTrue(sm.training_health({})["ok"])  # 無資料不捏造警戒
        self.assertEqual(rs.PASS_PENALTY,0.02)
        self.assertAlmostEqual(rs.shaping_scale(50000),0.1)
        # 加權抽樣偏向高權重
        rng=random.Random(3); hits=sum(0 in sm.weighted_sample_indices([100,1,1,1],1,rng=rng) for _ in range(100))
        self.assertGreater(hits,80)
    def test_wiring(self):
        src=open(os.path.join(ROOT,"sv_ai_v2","shared_model.py"),encoding="utf-8").read()
        for k in ("awr_weights","huber_loss","entropy_coef","sample_model_action","loss 非有限值"):self.assertIn(k,src)
        lad=open(os.path.join(ROOT,"sv_ai_v2","ladder_sandbox.py"),encoding="utf-8").read()
        for k in ("pfsp_deck_weights","training_health","監控警戒","weighted_sample_indices","AWR-ESS"):self.assertIn(k,lad)
if __name__=="__main__":unittest.main(verbosity=2)
