"""線LH255 空過率根因+優秀設計融入。

根因：guard0.25 只擋 end logit 未勝最佳有意義動作 3.75 者，
截圖空過率 0.30 表示邊際已 >3.75；罰分經 target clamp 與
AWR 標準化後權重比約 1.17，且 AWR 正權重加權 BC 永不反向
壓低空過。修法：真閒置條件 masking、AWR 空過降權、有攻
空過 unlikelihood、entity attention adapter（zero-init）。
"""
import os, sys, types, unittest
import numpy as np
for n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
          "pytesseract", "keyboard", "win32gui", "win32ui",
          "win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
p = types.ModuleType("pydantic"); p.BaseModel = object
p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import shared_model as sm


class _Env:
    def __init__(self, turn=6, cur=6, mx=6, hand=None):
        self.turn = turn
        self.cur_pp = [cur, 0]
        self.max_pp = [mx, 0]
        self.hands = [hand or [], []]


def _mask(*acts):
    m = np.zeros(246); m[158] = 1
    for a in acts:
        m[a] = 1
    return m


class TestIdlePass(unittest.TestCase):
    def test_full_pp_developable_is_idle(self):
        env = _Env(hand=[{"type": "follower", "cost": 3}])
        self.assertTrue(sm.idle_pass_state(env, 0, _mask(0)))
        env2 = _Env(hand=[{"type": 2, "cost": 2}])
        self.assertTrue(sm.idle_pass_state(env2, 0, _mask(0)))

    def test_spell_only_hold_not_idle(self):
        env = _Env(hand=[{"type": "spell", "cost": 3}])
        self.assertFalse(sm.idle_pass_state(env, 0, _mask(0)))

    def test_face_attack_idle_even_after_spending_pp(self):
        env = _Env(cur=1, mx=6)
        self.assertTrue(sm.idle_pass_state(env, 0, _mask(127)))

    def test_trade_only_attack_after_spending_not_idle(self):
        env = _Env(cur=1, mx=6)
        self.assertFalse(sm.idle_pass_state(env, 0, _mask(128)))

    def test_early_turn_not_idle(self):
        env = _Env(turn=3, cur=3, mx=3,
                   hand=[{"type": "follower", "cost": 3}])
        # 線ME255：鋪場閒置仍 T>=4，但打臉不分回合遮罩
        self.assertFalse(sm.idle_pass_state(env, 0, _mask(0)))
        self.assertTrue(sm.idle_pass_state(env, 0, _mask(0, 127)))

    def test_idle_mask_overrides_huge_end_logit(self):
        logits = np.zeros(246); logits[158] = 20.0
        mask = _mask(0, 127)
        self.assertEqual(
            sm.choose_model_action(logits, mask, guard=0.25), 158)
        self.assertNotEqual(
            sm.choose_model_action(logits, mask, guard=0.25,
                                   idle_pass=True), 158)
        pi = sm.training_pi(logits, mask, guard=0.25,
                            idle_pass=True)
        self.assertLessEqual(float(pi[158]), 0.051)


class TestPassTrainingSignal(unittest.TestCase):
    def test_pass_sample_flags(self):
        pi = np.zeros((4, 246), dtype=np.float32)
        pi[0, [0, 158]] = 0.5          # 有牌空過
        pi[1, [127, 158]] = 0.5        # 有攻空過
        pi[2, [158]] = 1.0             # 無牌空過
        pi[3, [0, 158]] = 0.5          # 正常出牌
        flags, atk = sm.pass_sample_flags(
            pi, np.array([158, 158, 158, 0]))
        self.assertEqual(flags.tolist(),
                         [True, True, False, False])
        self.assertEqual(atk.tolist(),
                         [False, True, False, False])

    def test_apply_pass_dampen(self):
        w = np.array([1.0, 2.0, 4.0])
        out = sm.apply_pass_dampen(
            w, np.array([True, False, True]))
        self.assertEqual(out.tolist(), [0.25, 2.0, 1.0])
        self.assertEqual(w.tolist(), [1.0, 2.0, 4.0])

    def test_awr_penalty_weight_ratio_small(self):
        # 罰分 -0.08 對 outcome 量級：標準化後權重比有限，
        # 證明單靠罰分壓不下空過（根因量化）
        adv = np.array([1.0, 0.92, -1.0, -1.08] * 25)
        w, _ess = sm.awr_weights(adv)
        self.assertLess(float(w[0] / max(w[1], 1e-9)), 1.5)


class TestArchitectureAdapter(unittest.TestCase):
    def test_adapter_zero_init_and_old_weights(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "module_4_brain.py"),
            encoding="utf-8").read()
        self.assertIn("class EntityAttentionAdapter", src)
        self.assertIn("self.out.weight.zero_()", src)
        self.assertIn('"entity_adapter."', src)  # LQ255 起含 action_adapter 前綴
        self.assertIn("self.entity_adapter = "
                      "EntityAttentionAdapter(64)", src)

    def test_unlikelihood_wired(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "shared_model.py"),
            encoding="utf-8").read()
        self.assertIn("PASS_UNLIKELIHOOD_COEF * _ul_loss", src)
        self.assertIn("apply_pass_dampen(w_np, _pass_flags)", src)
        self.assertIn("idle_pass=_idle", src)


if __name__ == "__main__":
    unittest.main()
