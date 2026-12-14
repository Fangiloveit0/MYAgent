# -*- coding: utf-8 -*-
"""線B25 訓練更新三輪：計數/步數/seed/state 守衛（探測重現）。"""
import json, math, os, sys, tempfile, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import shared_model as sm  # noqa: E402


def _sample():
    pi = np.zeros(246, np.float32); pi[0] = 1
    return ((np.zeros(32, np.float32), np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32)), pi, 0.5)


def _setup(d, state):
    sm.append_training_samples([_sample()] * 16, base_dir=d)
    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    with open(os.path.join(d, "data", "sandbox_train_state.json"),
              "w", encoding="utf-8") as f:
        json.dump(state, f)


class TestB25(unittest.TestCase):
    def test_sanitize_lr_bad_default(self):
        self.assertEqual(sm.sanitize_lr(0, default=float("nan")),
                         sm.SANDBOX_LR)
        self.assertEqual(sm.sanitize_lr(0, default=-1), sm.SANDBOX_LR)
        self.assertEqual(sm.sanitize_lr(0, default=5), sm.MAX_LR)
        self.assertEqual(sm.sanitize_lr(3e-4), 3e-4)

    def test_health_non_dict_alerts_not_crash(self):
        for bad in ("x", 3, [1]):
            h = sm.training_health(bad)
            self.assertFalse(h["ok"], bad)
            self.assertTrue(h["alerts"], bad)
        self.assertTrue(sm.training_health({})["ok"])

    def test_save_train_state_guards(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                sm.save_train_state([1, 2], base_dir=d)
            sm.save_train_state({"total_steps": 7}, base_dir=d)
            self.assertEqual(sm.load_train_state(d)["total_steps"], 7)
            with self.assertRaises(TypeError):
                sm.save_train_state({"x": object()}, base_dir=d)
            # 失敗不留 tmp 殘檔、舊 state 不被破壞
            self.assertEqual(os.listdir(os.path.join(d, "data")),
                             ["sandbox_train_state.json"])
            self.assertEqual(sm.load_train_state(d)["total_steps"], 7)

    def test_negative_last_cumulative_no_threshold_bypass(self):
        with tempfile.TemporaryDirectory() as d:
            _setup(d, {"last_cumulative_added": -100000,
                       "total_steps": 0})
            info = sm.train_on_sandbox_buffer(base_dir=d)
            self.assertEqual(info["new_samples"], 16)
            self.assertTrue(info.get("accumulating"))

    def test_explicit_steps_capped_and_zero_no_train(self):
        with tempfile.TemporaryDirectory() as d:
            _setup(d, {"last_cumulative_added": 0})
            info = sm.train_on_sandbox_buffer(base_dir=d,
                                              steps=10 ** 9)
            self.assertEqual(info["planned_steps"],
                             sm.SANDBOX_MAX_TRAIN_STEPS)
            info = sm.train_on_sandbox_buffer(base_dir=d, steps=0)
            self.assertEqual(info["planned_steps"], 0)
            self.assertFalse(info["ok"])
            self.assertIn("未更新", info["error"])

    def test_seed_rng_source_normalized(self):
        src = open(os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2", "shared_model.py"),
                   encoding="utf-8").read()
        seg = src.split("def train_on_sandbox_buffer")[1]
        self.assertIn("% (2 ** 32)", seg)
        self.assertIn("min(batch_size, 1024)", seg)


if __name__ == "__main__":
    unittest.main()
