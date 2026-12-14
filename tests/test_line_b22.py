# -*- coding: utf-8 -*-
"""線B22 自我對局二輪：步數上限/非法 step/壞輸入/驗證（探測重現）。"""
import math, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
import calibration as cal  # noqa
import parallel_training as pt  # noqa


def _src(name):
    return open(os.path.join(os.path.dirname(__file__), "..",
                "sv_ai_v2", name), encoding="utf-8").read()


class _Env:
    def __init__(self, mask=None):
        self.done = False; self.winner = None; self.active = 0
        self._mask = mask or [0] * 246
    def encode_structured_state(self, db=None):
        return None
    def get_legal_mask(self):
        return self._mask
    def step(self, a):
        return False


class TestB22(unittest.TestCase):
    def test_parallel_bad_inputs(self):
        self.assertEqual(pt.resolve_worker_count(float("inf")), 1)
        self.assertEqual(pt.plan_episode_rounds(float("nan"), 2), [])
        self.assertEqual(pt.plan_episode_rounds(5, float("inf")),
                         [[1], [2], [3], [4], [5]])
        self.assertEqual(pt.episodes_per_second(float("inf"), 1), 0.0)
        self.assertIn("workers=1", pt.format_throughput(1, 1, float("nan")))
        r = pt.measure_throughput(lambda n: n, float("inf"))
        self.assertEqual(r["episodes"], 0)

    def test_validate_negative_pi_nan_state(self):
        state = (np.zeros(32), np.zeros((9, 24)),
                 np.zeros((5, 24)), np.zeros((5, 24)))
        pi = np.zeros(246); pi[0] = 2; pi[1] = -1
        self.assertTrue(pt.validate_episode_result(
            {"episode": 1, "winner": 0, "steps": 1,
             "samples": [(state, pi, 0.5)]}))
        bad_state = (np.full(32, np.nan),) + state[1:]
        pi2 = np.zeros(246); pi2[0] = 1
        self.assertTrue(pt.validate_episode_result(
            {"episode": 1, "winner": 0, "steps": 1,
             "samples": [(bad_state, pi2, 0.5)]}))
        self.assertEqual(pt.validate_episode_result(
            {"episode": 1, "winner": 0, "steps": 1,
             "samples": [(state, pi2, 0.5)]}), [])

    def test_collect_caps_and_truncated_static(self):
        # 蒐集迴圈需 torch/env 才能實跑，靜態守門上限與截斷排除
        for name in ("parallel_training.py", "module_4_brain.py"):
            src = _src(name)
            self.assertIn("truncated", src, name)
            self.assertIn("env.step(158)", src, name)
        self.assertEqual(pt.MAX_SELF_PLAY_STEPS, 600)
        self.assertIn("MAX_SELF_PLAY_STEPS", _src("parallel_training.py"))
        self.assertIn("len(traj) < 600", _src("module_4_brain.py"))

    def test_calibration_bad_inputs(self):
        ev = lambda s: ([[0] * 246], [0])  # noqa: E731
        for kw in (dict(sample_every=float("nan")),
                   dict(max_steps=float("inf")),
                   dict(sample_every="x"), dict(max_steps=-1)):
            self.assertEqual(cal.collect_from_game(_Env(), ev, **kw), [])
        self.assertEqual(cal.collect_self_play_samples(
            [[1]], ev, games=float("nan")), [])
        self.assertEqual(cal.collect_self_play_samples(
            [[1]], ev, games="x"), [])

    def test_greedy_nan_logits(self):
        mask = [0] * 246; mask[3] = 1; mask[158] = 1
        logits = [0.0] * 246
        logits[3] = float("nan"); logits[158] = -5.0
        self.assertEqual(cal._greedy_action(_Env(mask), logits), 158)
        logits[3] = 2.0
        self.assertEqual(cal._greedy_action(_Env(mask), logits), 3)


if __name__ == "__main__":
    unittest.main()
