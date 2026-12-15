# -*- coding: utf-8 -*-
"""線AR254：apply_leaf 純 Python softmax 等價守衛。

合法子集小，numpy 小陣列多重分派開銷大；改純 Python 後
先驗須與原 numpy 語意逐項相同（有限/+Inf/NaN/-Inf/
全非有限/Dirichlet 根節點）。
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import test_step18  # noqa 安裝 torch 等 stub
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
from bench import synthetic_db, synthetic_env, _StubBelief
from module_4_brain import _DeterminizedTree

NAN, INF = float("nan"), float("inf")


def _priors(logits_by_action, **tree_kw):
    db = synthetic_db()
    env = synthetic_env(db)
    belief = _StubBelief(db)
    tree = _DeterminizedTree(
        env, db, belief.sample_hidden_pool(), sims=1, **tree_kw)
    state = tree.request_leaf()
    assert state is not None
    legal = [int(a) for a in tree._pending[3]]
    logits = np.zeros(246, dtype=np.float64)
    items = (logits_by_action(legal)
             if callable(logits_by_action)
             else logits_by_action)
    for a, v in items.items():
        logits[a] = v
    tree.apply_leaf(logits, 0.25)
    return legal, {a: c.prior
                   for a, c in tree.root.children.items()}


class TestApplyLeafSoftmax(unittest.TestCase):
    def test_finite_matches_numpy_softmax(self):
        legal, priors = _priors({})
        # 全零 logits：均勻
        for a in legal:
            self.assertAlmostEqual(priors[a], 1.0 / len(legal))
        legal, priors = _priors(lambda legal: {legal[0]: 2.0, legal[1]: 1.0})
        vals = np.array([2.0, 1.0] + [0.0] * (len(legal) - 2))
        expected = np.exp(vals - vals.max())
        expected /= expected.sum()
        for a, e in zip(legal, expected):
            self.assertAlmostEqual(priors[a], float(e), places=12)
        self.assertAlmostEqual(sum(priors.values()), 1.0)

    def test_pos_inf_shares_mass(self):
        legal, priors = _priors(
            lambda legal: {legal[0]: INF, legal[1]: INF,
                           legal[2]: 5.0})
        self.assertAlmostEqual(priors[legal[0]], 0.5)
        self.assertAlmostEqual(priors[legal[1]], 0.5)
        self.assertEqual(priors[legal[2]], 0.0)

    def test_nan_neg_inf_zero_mass(self):
        legal, priors = _priors(
            lambda legal: {legal[0]: NAN, legal[1]: -INF,
                           legal[2]: 0.0})
        self.assertEqual(priors[legal[0]], 0.0)
        self.assertEqual(priors[legal[1]], 0.0)
        self.assertGreater(priors[legal[2]], 0.0)
        self.assertAlmostEqual(sum(priors.values()), 1.0)

    def test_all_nonfinite_uniform(self):
        legal, priors = _priors(
            {a: NAN for a in range(246)})
        for a in legal:
            self.assertAlmostEqual(priors[a], 1.0 / len(legal))

    def test_dirichlet_root_still_normalized(self):
        legal, priors = _priors(
            {}, dirichlet_alpha=0.3, dirichlet_epsilon=0.25,
            rng=np.random.RandomState(7))
        self.assertEqual(set(priors), set(legal))
        self.assertAlmostEqual(sum(priors.values()), 1.0)
        self.assertTrue(all(math.isfinite(p) and p >= 0
                            for p in priors.values()))

    def test_bad_logits_still_raise(self):
        db = synthetic_db()
        env = synthetic_env(db)
        belief = _StubBelief(db)
        tree = _DeterminizedTree(
            env, db, belief.sample_hidden_pool(), sims=1)
        tree.request_leaf()
        with self.assertRaises(ValueError):
            tree.apply_leaf(np.zeros(3), 0.0)


if __name__ == "__main__":
    unittest.main()
