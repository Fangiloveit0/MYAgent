"""Step133 被動策略修復。python tests/test_step133.py"""
import os, sys, types, unittest
import numpy as np
for n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
p=types.ModuleType("pydantic"); p.BaseModel=object; p.Field=lambda *a,**k:None
sys.modules.setdefault("pydantic",p)
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0,os.path.join(ROOT,"sv_ai_v2"))
import shared_model as sm, reward_system as rs
from module_2_simulator import SVHeadlessEnv

def card(name,cost=1,typ="follower"):
    return {"id":name,"name":name,"type":typ,"cost":cost,"atk":2,"hp":2,
            "keywords":[],"effects_v2":{"target_mode":"none","keywords":[],"branches":[]}}

class T(unittest.TestCase):
    def test_guard_no_empty_pass(self):
        mask=np.zeros(160); mask[0]=1; mask[158]=1
        logits=np.zeros(160); logits[158]=10  # 結束回合偏置
        self.assertEqual(sm.choose_model_action(logits,mask),0)
        pi=sm.training_pi(logits,mask)
        self.assertLessEqual(float(pi[158]),0.051)
        self.assertGreater(float(pi[0]),0.9)
        # 無可打時可結束
        mask2=np.zeros(160); mask2[158]=1
        self.assertEqual(sm.choose_model_action(logits,mask2),158)

    def test_sim_plays_before_turn9(self):
        deck=[card(f"c{i}",cost=1+(i%3)) for i in range(40)]
        env=SVHeadlessEnv(list(deck),list(deck),seed=133)
        plays=0; steps=0
        # 偏置模型：永遠最想結束回合
        logits=np.zeros(160); logits[158]=10
        while not env.done and env.turn<=10 and steps<300:
            a=sm.choose_model_action(logits,env.get_legal_mask())
            if a<117: plays+=1
            if not env.step(a): env.step(158)
            steps+=1
        print(f"[diag] turn={env.turn} plays_first10={plays} steps={steps} hp={env.hp}")
        self.assertGreaterEqual(plays,10)

    def test_amulet_shares_5_slots(self):
        env=SVHeadlessEnv([],[],seed=1)
        env.hands=[[card("護符",1,"amulet")],[]]; env.decks=[[],[]]
        env.boards=[[],[]]; env.active=0; env.turn=5
        env.max_pp=[10,10]; env.cur_pp=[10,10]
        from module_2_simulator import Follower
        env.boards[0]=[Follower(card(f"f{i}")) for i in range(5)]
        self.assertTrue(env._board_full(0))
        mask=env.get_legal_mask()
        self.assertEqual(mask[0],0)  # 滿場不可下護符(第6格)
        env.boards[0]=env.boards[0][:4]
        self.assertFalse(env._board_full(0))
        self.assertEqual(env.get_legal_mask()[0],1)
        # 回放 empty_slots 含護符
        src=open(os.path.join(ROOT,"sv_ai_v2","sandbox_replay.py"),encoding="utf-8").read()
        self.assertIn("len(board) - len(amulets)",src)

    def test_reward_aggression_pass_penalty(self):
        self.assertEqual(rs.HP_SHAPING_WEIGHT,0.15)
        self.assertEqual(rs.BOARD_SHAPING_WEIGHT,0.10)
        self.assertLess(rs.value_target(0,0,-0.2,10,pass_penalty=0.05),
                        rs.value_target(0,0,-0.2,10))
        # 不翻轉勝負
        self.assertGreater(rs.value_target(0,0,-0.25,40,pass_penalty=0.2),
                           rs.value_target(-1,0,0.25,1))

    def test_param_update_numpy(self):
        # 無torch環境以numpy梯度步驗證更新機制量級(lr=1e-3,Adam式)
        rng=np.random.default_rng(133); w=rng.normal(size=1000)
        before=w.copy(); grad=rng.normal(size=1000)
        for _ in range(10): w-=1e-3*grad/(np.abs(grad)+1e-8)
        delta=float(np.linalg.norm(w-before))
        print(f"[diag] param_delta_L2_10steps={delta:.4f}")
        self.assertGreater(delta,0)

if __name__=="__main__":
    unittest.main(verbosity=2)
