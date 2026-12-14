# -*- coding: utf-8 -*-
"""Step83：驗證恆 50% 修正 + 訓練加速。

覆蓋：驗證拆分/退化守衛、EarlyStopper 平手不重置、
溫度採樣 policy、平行 worker 預設（main/setup_all/
start_train）、val_games 預設 40。
執行：python3 tests/test_step83.py（在 step83/ 目錄下）
"""
import os
import random
import sys
import types
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
for _name in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

import anti_overfit as ao  # noqa: E402


def _records(results, first_flags=None):
    rows = []
    for i, result in enumerate(results):
        rows.append({
            "result": result,
            "current_is_first": (i % 2 == 0) if first_flags is None
            else first_flags[i],
            "steps": 60, "turn": 9, "hp_diff": 4 if result == 1 else -4,
        })
    return rows


class ValidationSummaryTest(unittest.TestCase):
    def test_all_draws_degenerate(self):
        summary = ao.summarize_validation(_records([-1] * 20))
        self.assertEqual(summary["winrate"], 0.5)
        self.assertEqual(summary["draws"], 20)
        self.assertTrue(summary["degenerate"])
        self.assertIn("驗證退化", ao.format_validation_detail(summary))

    def test_seat_sweep_degenerate(self):
        # 目前先手全勝、後手全敗 -> 50% 但座位決定
        results = [1 if i % 2 == 0 else 0 for i in range(20)]
        summary = ao.summarize_validation(_records(results))
        self.assertEqual(summary["winrate"], 0.5)
        self.assertEqual(summary["first_wins"], 10)
        self.assertEqual(summary["second_wins"], 0)
        self.assertEqual(summary["seat_first_win_rate"], 1.0)
        self.assertTrue(summary["degenerate"])

    def test_normal_validation_not_degenerate(self):
        results = [1, 1, 0, 1, 1, 0, 1, -1, 1, 0,
                   1, 1, 0, 1, 1, 1, 0, 1, -1, 1]
        summary = ao.summarize_validation(_records(results))
        self.assertFalse(summary["degenerate"])
        self.assertGreater(summary["winrate"], 0.5)
        text = ao.format_validation_detail(summary)
        self.assertIn("勝", text)
        self.assertIn("先手", text)

    def test_empty_records_no_fabrication(self):
        summary = ao.summarize_validation([])
        self.assertEqual(summary["games"], 0)
        self.assertIsNone(summary["winrate"])
        self.assertEqual(ao.format_validation_detail(summary), "")

    def test_val_games_default_40(self):
        self.assertEqual(ao.DEFAULT_VAL_GAMES, 40)


class EarlyStopperPlateauTest(unittest.TestCase):
    def test_tie_does_not_reset_bad_count(self):
        stopper = ao.EarlyStopper(patience=3, min_delta=0.02)
        stopper.update(125, 0.50)
        stopper.update(250, 0.45)  # 回落 bad=1
        self.assertEqual(stopper.bad_count, 1)
        stopper.update(375, 0.50)  # 平手：舊版重置 bad
        self.assertEqual(stopper.bad_count, 1)
        self.assertEqual(stopper.plateau_count, 2)
        self.assertEqual(stopper.best_episode, 125)

    def test_improvement_resets_plateau(self):
        stopper = ao.EarlyStopper(patience=3, min_delta=0.02)
        stopper.update(125, 0.50)
        stopper.update(250, 0.50)
        decision = stopper.update(375, 0.55)
        self.assertTrue(decision["is_best"])
        self.assertEqual(stopper.plateau_count, 0)
        self.assertEqual(stopper.best_episode, 375)


class SampledPolicyTest(unittest.TestCase):
    def test_sampled_policy_legal_and_reproducible(self):
        # train_eval 依賴 simulator/config，stub 環境可 import
        import train_eval

        class FakeEnv:
            def get_legal_mask(self):
                mask = np.zeros(160, dtype=np.float32)
                mask[[0, 127, 158]] = 1.0
                return mask

            def encode_structured_state(self, db):
                return (np.zeros(32), np.zeros((9, 24)),
                        np.zeros((5, 24)), np.zeros((5, 24)))

        def evaluator(states):
            logits = np.zeros((1, 160), dtype=np.float32)
            logits[0, 158] = 2.0  # 貪婪永遠結束回合
            return logits, np.zeros(1, dtype=np.float32)

        greedy = train_eval.make_greedy_policy(evaluator, None)
        self.assertEqual(greedy(FakeEnv(), 0), 158)
        sampled = train_eval.make_sampled_policy(
            evaluator, None, temperature=0.7,
            rng=random.Random(7))
        actions = [sampled(FakeEnv(), 0) for _ in range(50)]
        self.assertTrue(all(a in (0, 127, 158) for a in actions))
        # 採樣打破 argmax 飽和：不全是結束回合
        self.assertTrue(any(a != 158 for a in actions))
        sampled2 = train_eval.make_sampled_policy(
            evaluator, None, temperature=0.7,
            rng=random.Random(7))
        self.assertEqual(
            actions, [sampled2(FakeEnv(), 0) for _ in range(50)])


class ParallelDefaultTest(unittest.TestCase):
    def test_bats_use_parallel_workers(self):
        for name in ("setup_all.bat", "start_train.bat"):
            with open(os.path.join(SRC, name),
                      encoding="utf-8", errors="ignore") as f:
                content = f.read()
            self.assertIn("--workers -1", content, name)

    def test_main_train_default_parallel(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            content = f.read()
        # 一般/針對性/overnight 三路徑未指定皆 -1
        self.assertGreaterEqual(content.count("else -1"), 3)
        self.assertIn("Step83", content)

    def test_brain_validation_wiring(self):
        with open(os.path.join(SRC, "module_4_brain.py"),
                  encoding="utf-8") as f:
            content = f.read()
        self.assertIn("make_sampled_policy", content)
        self.assertIn("summarize_validation", content)
        self.assertIn("訓練診斷", content)
        self.assertIn("_training_diagnostics", content)
        # 配對同 seed 換座
        self.assertIn("pair_seed", content)


class SlotAwarePolicyTest(unittest.TestCase):
    def test_policy_head_slot_aware(self):
        with open(os.path.join(SRC, "module_4_brain.py"),
                  encoding="utf-8") as f:
            content = f.read()
        # 舊版置換不變 policy head 已移除
        self.assertNotIn(
            "self.policy_head = nn.Linear(hidden_dim, ACTION_SIZE)",
            content)
        self.assertIn("def encode_items", content)
        self.assertIn('torch.einsum("bhd,btd->bht"', content)
        self.assertIn('torch.einsum(\n            "bad,btd->bat"',
                      content)
        # 輸出仍 117+5+5+30+3=160
        self.assertIn("reshape(-1, 117)", content)
        self.assertIn("reshape(-1, 30)", content)

    def test_partial_weight_load(self):
        with open(os.path.join(SRC, "module_4_brain.py"),
                  encoding="utf-8") as f:
            content = f.read()
        self.assertIn("strict=False", content)
        self.assertIn("部分載入", content)


class ReplayFreshnessTest(unittest.TestCase):
    def test_pool_shrunk_and_updates_raised(self):
        with open(os.path.join(SRC, "module_4_brain.py"),
                  encoding="utf-8") as f:
            content = f.read()
        self.assertIn("REPLAY_BUFFER_CAP = 8000", content)
        self.assertIn("TRAJ_STEPS_PER_UPDATE = 8", content)
        self.assertIn("MAX_UPDATES_PER_EPISODE = 16", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
