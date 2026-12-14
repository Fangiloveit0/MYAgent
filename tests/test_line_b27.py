# -*- coding: utf-8 -*-
"""線B27 自我對局三輪：配對/採樣/蒐集壞輸入與上限（探測重現）。"""
import contextlib, math, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
if "torch" not in sys.modules:
    _t = types.ModuleType("torch"); _nn = types.ModuleType("torch.nn")
    class _M:
        def __call__(self, *a, **k): raise NotImplementedError
        def to(self, d): return self
        def eval(self): return self
        def parameters(self): return []
    class _L:
        def __init__(self, *a, **k): pass
        def __call__(self, x): return x
    _nn.Module = _M; _nn.Sequential = _L; _nn.Linear = _L
    _nn.LayerNorm = _L; _nn.GELU = _L; _nn.Tanh = _L
    _f = types.ModuleType("torch.nn.functional")
    _f.gelu = lambda x: x; _f.softmax = lambda x, dim=-1: x
    _f.log_softmax = lambda x, dim=-1: x
    _f.mse_loss = lambda a, b: 0.0
    _nn.functional = _f; _t.nn = _nn; _t.Tensor = object
    _t.device = lambda n: n
    _t.cuda = types.SimpleNamespace(is_available=lambda: False)
    _t.no_grad = contextlib.nullcontext
    _t.from_numpy = lambda a: a
    _t.tensor = lambda a, device=None: a
    _t.optim = types.SimpleNamespace(AdamW=lambda *a, **k:
        types.SimpleNamespace(zero_grad=lambda: None, step=lambda: None))
    _t.load = lambda *a, **k: {}; _t.save = lambda *a, **k: None
    sys.modules.setdefault("torch", _t)
    sys.modules.setdefault("torch.nn", _nn)
    sys.modules.setdefault("torch.nn.functional", _f)
_qw = types.ModuleType("PyQt6.QtWidgets")
_qw.QApplication = object; _qw.QWidget = object
_q = types.ModuleType("PyQt6"); _q.QtWidgets = _qw
sys.modules.setdefault("PyQt6", _q)
sys.modules.setdefault("PyQt6.QtWidgets", _qw)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
import calibration as cal  # noqa
import curriculum as cur  # noqa
import parallel_training as pt  # noqa
from module_4_brain import (  # noqa
    apply_dirichlet_noise, gradient_updates_for_episode,
    lr_for_episode, sample_action_from_pi, temperature_for_step)


class _Env:
    def __init__(self, active=0):
        self.done = False; self.winner = None; self.active = active
    def encode_structured_state(self, db=None):
        return None
    def get_legal_mask(self):
        return [0] * 246
    def step(self, a):
        self.done = True; self.winner = 0; return True


class TestB27(unittest.TestCase):
    def test_curriculum_bad_inputs(self):
        # 原 uniform_pair_indices(nan, 3) 回 (nan, nan)，
        # 蒐集 decks[nan] 崩潰；summary inf/nan int() 崩潰。
        for ep in (float("nan"), float("inf"), "x", None, True, -5):
            i, j = cur.uniform_pair_indices(ep, 14)
            self.assertTrue(0 <= i < 14 and 0 <= j < 14 and i != j, ep)
        self.assertEqual(cur.uniform_pair_indices(1, float("nan")), (0, 0))
        i, j = cur.weighted_pair_indices(float("nan"), 14,
                                         user_index=float("nan"))
        self.assertTrue(0 <= i < 14 and 0 <= j < 14)
        i, j = cur.curriculum_pair_indices(
            float("inf"), float("nan"), 14, base_episode="x")
        self.assertTrue(0 <= i < 14 and 0 <= j < 14)
        s = cur.curriculum_summary(float("inf"), float("nan"))
        self.assertEqual(s["episodes"], 0)
        s = cur.curriculum_summary(100, 14, user_index=99)
        self.assertIsNone(s["user_pair_fraction"])
        self.assertEqual(cur.curriculum_front_episodes("x", 0.6), 0)
        self.assertEqual(cur.pfsp_deck_weights("abc"), [])
        w = cur.pfsp_deck_weights(
            [{"origin": "representative"}, "x", None,
             {"cr": True, "winrate": True}])
        self.assertEqual(len(w), 4)
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertEqual(cur.validation_match_plan("abcd"), [])
        plan = cur.validation_match_plan(["a", "b"], seeds=(float("nan"),))
        self.assertTrue(plan and all(
            isinstance(x["seed"], int) for x in plan))

    def test_brain_sampling_caps(self):
        # 原 explicit=1e9 每 episode 無界更新整輪卡死
        self.assertEqual(gradient_updates_for_episode(10, 10 ** 9), 64)
        self.assertEqual(gradient_updates_for_episode(80, True),
                         gradient_updates_for_episode(80, None))
        self.assertEqual(gradient_updates_for_episode(80, 0), 0)
        self.assertEqual(sample_action_from_pi(["a", "b"]), 158)
        self.assertEqual(sample_action_from_pi([]), 158)
        self.assertEqual(sample_action_from_pi(
            [0.0, 1.0], 1.0,
            rng=types.SimpleNamespace(
                choice=lambda *a, **k: (_ for _ in ()).throw(
                    ValueError("bad rng")))), 1)
        out = apply_dirichlet_noise([float("nan"), -1.0], 0.3, 0.25,
                                    rng=np.random.RandomState(1))
        self.assertTrue(np.isfinite(out).all())
        self.assertAlmostEqual(float(out.sum()), 1.0, places=6)
        self.assertEqual(apply_dirichlet_noise(["a"]).size, 0)
        self.assertGreater(temperature_for_step(0, tau_init=-5), 0)
        self.assertTrue(math.isfinite(
            lr_for_episode(1e-3, float("nan"), float("inf"))))
        self.assertTrue(math.isfinite(lr_for_episode(1e-3, "x", "y")))

    def test_calibration_collect_guards(self):
        ev = lambda s: ([[0] * 246], [0])  # noqa: E731
        for pol in (lambda e, p: float("nan"), lambda e, p: None,
                    lambda e, p: "x", lambda e, p: True):
            self.assertEqual(
                cal.collect_from_game(_Env(), ev, policy=pol),
                [(0.0, 1)])
        for bad_ev in (lambda s: ([], []), lambda s: None,
                       lambda s: 1 / 0):
            self.assertEqual(cal.collect_from_game(_Env(), bad_ev), [])
        self.assertEqual(cal.collect_from_game(_Env(active=7), ev), [])
        self.assertEqual(cal._safe_pos_int(10 ** 30, 600, cap=10000),
                         10000)
        self.assertEqual(cal._safe_pos_int(True, 600), 600)
        # decks 字串/壞 seed/壞 progress/壞 factory 不整批崩潰
        self.assertEqual(cal.collect_self_play_samples(
            "abcd", ev, games=2), [])
        samples = cal.collect_self_play_samples(
            [[1], [2]], ev, games=2, seed=["x"],
            env_factory=lambda d0, d1: _Env(),
            progress_fn=lambda *a: 1 / 0)
        self.assertEqual(len(samples), 2)
        self.assertEqual(cal.collect_self_play_samples(
            [[1], [2]], ev, games=2,
            env_factory=lambda d0, d1: 1 / 0), [])

    def test_parallel_validate_and_task_guards(self):
        state = (np.zeros(32), np.zeros((9, 24)),
                 np.zeros((5, 24)), np.zeros((5, 24)))
        pi = np.zeros(246); pi[0] = 1
        good = {"episode": 1, "winner": 0, "steps": 1,
                "samples": [(state, pi, 0.5)]}
        self.assertEqual(pt.validate_episode_result(good), [])
        # 原字串 state/pi 使驗證本身崩潰，主程序無法降級重蒐集
        bad_state = (["x"] * 32,) + state[1:]
        self.assertTrue(pt.validate_episode_result(
            {**good, "samples": [(bad_state, pi, 0.5)]}))
        self.assertTrue(pt.validate_episode_result(
            {**good, "samples": [(state, ["x"] * 246, 0.5)]}))
        self.assertTrue(pt.validate_episode_result(
            {**good, "episode": "1"}))
        self.assertTrue(pt.validate_episode_result(
            {**good, "winner": True}))
        self.assertTrue(pt.validate_episode_result(
            {**good, "samples": [(state, pi, True)]}))
        self.assertEqual(
            max(len(r) for r in pt.plan_episode_rounds(100, 10 ** 9)),
            pt.MAX_WORKERS)
        self.assertNotIn("inf", pt.format_throughput(
            10, 1, 1, baseline_eps_per_sec=float("inf")))
        self.assertEqual(pt.snapshot_state_dict("x"), {})
        pt.init_worker("not-a-dict")
        self.assertEqual(pt._WORKER_CONTEXT, {})
        pt.init_worker({"decks": [[1], [2]]})
        with self.assertRaises(ValueError):
            pt.collect_episode_task(
                {"episode": 1, "i0": 99, "i1": 0, "seed": "x"})
        with self.assertRaises(ValueError):
            pt.collect_episode_task("not-a-dict")
        pt._WORKER_CONTEXT = None  # 還原全域狀態不污染其他測試


if __name__ == "__main__":
    unittest.main()
