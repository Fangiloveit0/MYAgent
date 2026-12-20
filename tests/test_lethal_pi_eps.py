# -*- coding: utf-8 -*-
"""錯斬第一刀：斬殺 pi eps 平滑旋鈕 SV_LETHAL_PI_EPS。

一熱 pi 使 loss 支撐集（pi>0∪{act}）在做對時成單點、
CE 梯度恆零；eps=0.1 平滑後支撐集=合法集，做對也有
梯度。預設 0=A 臂逐字不變。
"""
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))

import parallel_arms as pa  # noqa: E402
import shared_model as sm  # noqa: E402

_SIZE = 246


def _mask(legal):
    m = np.zeros(_SIZE, dtype=np.float64)
    m[list(legal)] = 1.0
    return m


def _ce_and_grad(pi, act, logits):
    """比照 loss：支撐集 pi>0∪{act} 上遮罩 logp 的 CE
    與其對 logits 的解析梯度（p-pi，支撐外 0）。"""
    support = (pi > 0) | (np.arange(len(pi)) == act)
    z = np.where(support, logits, -np.inf)
    z = z - z[support].max()
    p = np.where(support, np.exp(z), 0.0)
    p = p / p.sum()
    logp = np.where(support, np.log(np.maximum(p, 1e-30)), 0.0)
    ce = -float((pi.astype(np.float64) * logp).sum())
    grad = np.where(support, p - pi.astype(np.float64), 0.0)
    return ce, grad


class LethalPiEpsTest(unittest.TestCase):
    def test_default_01_and_knob_rollback(self):
        # Step355 eps 併主線預設 0.1，evo 升首選。
        self.assertEqual(sm.LETHAL_PI_EPS, 0.1)
        self.assertEqual(pa.KNOB_OPTIONS[4][0], "search_evo_x6")
        key, label, env = pa.KNOB_OPTIONS[5]
        self.assertEqual(key, "lethal_pi_eps_0")
        self.assertIn("回退", label)
        self.assertEqual(env, {"SV_LETHAL_PI_EPS": "0"})

    def test_eps0_bitwise_one_hot(self):
        legal = [3, 17, 42, 158, 200]
        pi = sm.lethal_pi(_mask(legal), 42, eps=0.0)
        old = np.zeros(_SIZE, dtype=np.float32)
        old[42] = 1.0
        self.assertEqual(pi.dtype, np.float32)
        self.assertTrue(np.array_equal(pi, old))

    def test_support_is_legal_set_and_sums_to_one(self):
        legal = [3, 17, 42, 158, 200, 245]
        pi = sm.lethal_pi(_mask(legal), 42, eps=0.1)
        self.assertEqual(
            sorted(np.flatnonzero(pi > 0).tolist()), legal)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)
        self.assertAlmostEqual(
            float(pi[42]), 0.9 + 0.1 / len(legal), places=6)
        for a in legal:
            if a != 42:
                self.assertAlmostEqual(
                    float(pi[a]), 0.1 / len(legal), places=6)

    def test_first_outside_mask_still_supported(self):
        # 浪費融合遮罩後斬殺覆蓋：首招不在合法集
        legal = [3, 17, 158]
        pi = sm.lethal_pi(_mask(legal), 99, eps=0.1)
        self.assertEqual(
            sorted(np.flatnonzero(pi > 0).tolist()),
            sorted(legal + [99]))
        self.assertAlmostEqual(float(pi[99]), 0.9, places=6)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)

    def test_empty_mask_and_bad_eps_fallback(self):
        pi = sm.lethal_pi(_mask([]), 7, eps=0.1)
        self.assertEqual(float(pi[7]), 1.0)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)
        # 壞值回退預設 0.1（Step355 併主線）；-1 夾 0。
        for bad in ("x", float("nan"), float("inf")):
            pi = sm.lethal_pi(_mask([1, 2, 3]), 2, eps=bad)
            self.assertAlmostEqual(float(pi[2]), 0.9 + 0.1 / 3,
                                   places=6, msg=bad)
        pi = sm.lethal_pi(_mask([1, 2, 3]), 2, eps=-1.0)
        self.assertEqual(float(pi[2]), 1.0)
        pi = sm.lethal_pi(_mask([1, 2, 3]), 2, eps=2.0)
        self.assertAlmostEqual(float(pi[2]), 0.5 + 0.5 / 3,
                               places=6)

    def test_float16_storage_keeps_support(self):
        # buffer 以 float16 存 pi：eps/n 不得下溢成 0
        legal = list(range(0, 246, 4))  # 62 個合法動作
        pi = sm.lethal_pi(_mask(legal), 8, eps=0.1)
        stored = pi.astype(np.float16).astype(np.float32)
        self.assertEqual(
            sorted(np.flatnonzero(stored > 0).tolist()), legal)
        self.assertAlmostEqual(float(stored.sum()), 1.0,
                               places=2)

    def test_correct_lethal_ce_positive_only_with_eps(self):
        legal = [3, 17, 42, 158, 200]
        rng = np.random.default_rng(0)
        logits = rng.normal(size=_SIZE)
        # 做對（act=首招）：eps=0 支撐單點 CE/梯度恆零
        pi0 = sm.lethal_pi(_mask(legal), 42, eps=0.0)
        ce0, grad0 = _ce_and_grad(pi0, 42, logits)
        self.assertEqual(ce0, 0.0)
        self.assertEqual(float(np.abs(grad0).max()), 0.0)
        # eps=0.1：CE>0 且梯度非零（壓低非斬殺動作）
        pi1 = sm.lethal_pi(_mask(legal), 42, eps=0.1)
        ce1, grad1 = _ce_and_grad(pi1, 42, logits)
        self.assertGreater(ce1, 0.0)
        self.assertGreater(float(np.abs(grad1).max()), 0.0)
        self.assertGreater(grad1[17], -0.1 / len(legal))

    def test_monitor_prints_eps_dose(self):
        out = sm.format_search_distill_monitor(
            {"lethal_pi_eps": 0.1})
        self.assertIn("eps=0.1", out)


if __name__ == "__main__":
    unittest.main()
