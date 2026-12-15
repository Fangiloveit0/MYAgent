# -*- coding: utf-8 -*-
"""線KG255：和局懲罰須進沙盒訓練樣本。

根因：finish_game 只收 winner in (0,1) 樣本，真和局
（回合上限同血 winner=-1）樣本全丟，-1 和局懲罰
從未進沙盒訓練，模型學不到拖和代價。步數上限截斷局
（env.done=False）仍排除，避免無勝負 target 污染。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa
import ladder_cr as lc  # noqa
import reward_system as rs  # noqa


def _run(deck_len=60, max_steps=None):
    # 線LH255：真閒置 masking 會逼從者鋪場/攻擊不再和局；
    # 改法術卡（留解不擋）保留雙方空過拖和的測試意圖。
    cards = {f"1{i:04d}": {"name": str(i), "cost": 1,
                           "class_id": 1, "type": 4,
                           "atk": 3, "hp": 3}
             for i in range(60)}
    db = types.SimpleNamespace(
        cards=cards,
        card_to_feature_vector=lambda c: np.zeros(24, np.float32))
    deck = [f"1{i % 60:04d}" for i in range(deck_len)]

    def end_turn(states):
        logits = np.zeros((len(states), 246))
        logits[:, 158] = 10
        return logits, np.zeros(len(states))

    kw = {} if max_steps is None else {"max_steps": max_steps}
    return sm.play_model_games_batched(
        [{"deck_ids_a": deck, "deck_ids_b": deck,
          "a_is_first": True, "seed": 1}],
        cards, db, end_turn, collect_training=True,
        explore=0, **kw)


class TestKG255(unittest.TestCase):
    def setUp(self):
        self._guard = sm.guard_strength
        sm.guard_strength = lambda *a, **k: 0.0

    def tearDown(self):
        sm.guard_strength = self._guard

    def test_true_draw_samples_carry_penalty(self):
        # 雙方空過至回合上限同血和局：樣本須入訓練且
        # target 為負（和局 -1 + 拖延效率扣分）
        out = _run(deck_len=80)  # 線KI255 上限60，牌庫須>64才拖到和局
        self.assertEqual(out["results"][0][0], 0)
        self.assertGreater(len(out["samples"]), 0)
        targets = [s[2] for s in out["samples"]]
        self.assertTrue(all(t < 0 for t in targets), targets[:5])
        self.assertLessEqual(max(targets), rs.DRAW_REWARD + 0.25)

    def test_truncated_game_samples_excluded(self):
        # 步數上限截斷（未終局）仍不入訓練
        out = _run(deck_len=60, max_steps=5)
        self.assertEqual(out["results"][0][0], 0)
        self.assertEqual(len(out["samples"]), 0)

    def test_draw_penalty_values(self):
        self.assertEqual(rs.outcome_reward(-1, 0), -1.0)
        self.assertEqual(rs.outcome_reward(-1, 1), -1.0)
        new_a, new_b, _ = lc.update_cr(1500, 1500, 0.5)
        self.assertLess(new_a, 1500)
        self.assertLess(new_b, 1500)


if __name__ == "__main__":
    unittest.main()
