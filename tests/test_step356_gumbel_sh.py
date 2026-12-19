"""Step356 Gumbel SH root 分配測試。"""
import os
import random
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import test_step41 as base  # noqa: E402,F401 stubs
import alphazero_search as az  # noqa: E402
import parallel_arms  # noqa: E402
import shared_model  # noqa: E402


class _Env:
    def __init__(self, depth=0):
        self.active = 0
        self.done = False
        self.winner = None
        self.depth = depth
        self.hands = [[], []]
        self.decks = [[], []]
        self.rng = random.Random(1)
        self.max_pp = [5, 5]
        self.graveyard_cards = [[], []]
        self.boards = [[], []]

    def clone(self):
        other = _Env(self.depth)
        other.active = self.active
        other.done = self.done
        other.winner = self.winner
        return other

    def get_legal_mask(self):
        mask = np.zeros(246)
        mask[:20] = 1
        return mask

    def encode_structured_state(self, db):
        return (np.array([self.depth], dtype=np.float32),)

    def step(self, act, skip_validation=False):
        self.depth += 1
        self.active = 1 - self.active
        if self.depth >= 4:
            self.done = True
            self.winner = 0
        return True


def _evaluator(states):
    logits = np.zeros((len(states), 246))
    logits[:, :20] = np.linspace(2.0, -2.0, 20)
    return logits, np.zeros(len(states))


class TestGumbelSH(unittest.TestCase):
    def test_quotas_production(self):
        self.assertEqual(az.sh_phase_quotas(24, 8), [1, 2, 3])
        self.assertEqual(az.sh_phase_quotas(24, 16)[0], 1)
        self.assertEqual(az.sh_phase_quotas(4, 8), [])

    def test_knob_default_off_bad_value_off(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(az.gumbel_sh_enabled())
        with mock.patch.dict(os.environ, {"SV_GUMBEL_SH": "x"}):
            self.assertFalse(az.gumbel_sh_enabled())
        with mock.patch.dict(os.environ, {"SV_GUMBEL_SH": "1"}):
            self.assertTrue(az.gumbel_sh_enabled())

    def test_sh_allocation_and_shared_candidates(self):
        with mock.patch.dict(os.environ, {"SV_GUMBEL_SH": "1"}):
            pi, _v, info = az.search_policy(
                _Env(), None, _evaluator, sims=24, trees=2,
                rng=random.Random(7))
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertEqual(info["sh_enabled"], 1)
        self.assertEqual(info["sh_m"], 8)
        self.assertEqual(info["sh_overlap"], 8)
        self.assertEqual(info["root_legal"], 20)
        self.assertLessEqual(info["root_distinct"], 8)
        self.assertEqual(info["root_max_n"], 7)
        self.assertIn("pi_entropy", info)
        self.assertIn("pi_argmax_visits", info)

    def test_off_instruments_present(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _pi, _v, info = az.search_policy(
                _Env(), None, _evaluator, sims=24, trees=2,
                rng=random.Random(7))
        self.assertEqual(info["sh_enabled"], 0)
        self.assertEqual(info["root_legal"], 20)
        self.assertGreater(info["root_distinct"], 0)

    def test_b_first_choice_and_monitor(self):
        key, _label, env = parallel_arms.KNOB_OPTIONS[0]
        self.assertEqual(key, "gumbel_sh")
        self.assertEqual(env, {"SV_GUMBEL_SH": "1"})
        text = shared_model.format_search_distill_monitor({
            "search_sh_enabled": 1, "search_sh_m": 8,
            "search_sh_overlap": 8, "search_root_distinct": 8,
            "search_root_max_n": 7, "search_evo_mult": 1.0,
            "lethal_pi_eps": 0.1})
        self.assertIn("sh=1", text)
        self.assertIn("重疊8", text)
        self.assertIn("maxN7", text)
        self.assertIn("eps=0.1", text)
        self.assertIn("evo_mult=1.0", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
