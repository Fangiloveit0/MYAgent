# -*- coding: utf-8 -*-
"""Step340 職業身分 GLOBAL 32->47（Nai 核准動契約）。"""
import os
import sys
import types
import unittest
for _n in ('cv2','httpx','imagehash','keyboard'):
    sys.modules.setdefault(_n, types.ModuleType(_n))
from unittest import mock

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))


def _deck(class_id, n=40):
    return [{"id": 1000 + i, "name": f"c{i}", "cost": 1,
             "type": 1, "atk": 1, "hp": 1,
             "class_id": class_id if i % 2 else 0,
             "keywords": [], "effects": {},
             "effects_v2": {"branches": []}}
            for i in range(n)]


class _DB:
    def card_to_feature_vector(self, c):
        import numpy as np
        return np.zeros(24, dtype=np.float32)


class ClassIdentityTest(unittest.TestCase):
    def _env(self):
        from module_2_simulator import SVHeadlessEnv
        return SVHeadlessEnv(_deck(2), _deck(5), seed=7)

    def test_global_dim_47(self):
        from config import GLOBAL_DIM
        self.assertEqual(GLOBAL_DIM, 47)

    def test_encode_off_all_zero(self):
        with mock.patch.dict(os.environ,
                             {"SV_CLASS_IDENTITY": "0"}):
            g = self._env().encode_structured_state(_DB())[0]
        self.assertEqual(g.shape, (47,))
        self.assertTrue((g[32:] == 0).all())

    def test_encode_on_one_hot(self):
        with mock.patch.dict(os.environ,
                             {"SV_CLASS_IDENTITY": "1",
                              "SV_CLASS_DROPOUT": "0"}):
            env = self._env()
            self.assertEqual(env.player_class, [2, 5])
            g = env.encode_structured_state(_DB())[0]
        self.assertEqual(g[32 + 1], 1.0)       # 自己 class2
        self.assertEqual(g[39 + 4], 1.0)       # 對手 class5
        self.assertEqual(g[32:].sum(), 2.0)

    def test_unknown_and_dropout(self):
        with mock.patch.dict(os.environ,
                             {"SV_CLASS_IDENTITY": "1",
                              "SV_CLASS_DROPOUT": "1"}):
            g = self._env().encode_structured_state(_DB())[0]
        self.assertEqual(g[46], 1.0)           # unknown
        self.assertEqual(g[39:46].sum(), 0.0)

    def test_clone_preserves_class(self):
        env = self._env()
        env.class_masked = [True, False]
        clone = env.clone()
        self.assertEqual(clone.player_class, [2, 5])
        self.assertEqual(clone.class_masked, [True, False])

    def test_knob_first_is_pi_mix_after_merge(self):
        # Step342：職業身分併主線，pi mix 升首選，職業
        # 身分保留回退對照旋鈕。
        from parallel_arms import KNOB_OPTIONS, knob_by_key
        self.assertEqual(KNOB_OPTIONS[3][0],
                         "search_evo_x6")
        self.assertEqual(
            knob_by_key("class_identity_off")["env"],
            {"SV_CLASS_IDENTITY": "0",
             "SV_CLASS_DROPOUT": "0"})

    def test_default_enabled_dropout_02(self):
        # Step342 併主線預設：未設 env identity 開、
        # dropout 0.2；明示 0 才回退。
        from config import (class_dropout_rate,
                            class_identity_enabled)
        env = {k: v for k, v in os.environ.items()
               if k not in ("SV_CLASS_IDENTITY",
                            "SV_CLASS_DROPOUT")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(class_identity_enabled())
            self.assertEqual(class_dropout_rate(), 0.2)
        with mock.patch.dict(os.environ,
                             {"SV_CLASS_IDENTITY": "0",
                              "SV_CLASS_DROPOUT": "0"}):
            self.assertFalse(class_identity_enabled())
            self.assertEqual(class_dropout_rate(), 0.0)

    def test_encode_default_on(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("SV_CLASS_IDENTITY",
                            "SV_CLASS_DROPOUT")}
        with mock.patch.dict(os.environ, env, clear=True):
            e = self._env()
            e.class_masked = [False, False]
            g = e.encode_structured_state(_DB())[0]
        self.assertEqual(g[32 + 1], 1.0)
        self.assertEqual(g[39 + 4], 1.0)

    def test_buffer_schema_bumped(self):
        import shared_model
        self.assertEqual(shared_model.BUFFER_SCHEMA, 4)  # Step357
        self.assertEqual(shared_model._STATE_SHAPES[0], (47,))

    def test_stem_zero_init_and_pad_load(self):
        try:
            import torch
        except Exception:
            self.skipTest("no torch")
        from module_4_brain import (SVAlphaNetV2,
                                    _state_dict_mismatch)
        model = SVAlphaNetV2()
        w = model.stem[0].weight
        self.assertEqual(tuple(w.shape), (256, 239))
        self.assertTrue(bool((w[:, 32:47] == 0).all()))
        # 舊權重形狀 (256,224) 應被接受墊零、其他形狀拒
        state = {k: v.clone()
                 for k, v in model.state_dict().items()}
        state["stem.0.weight"] = w[:, :224].clone()
        self.assertIsNone(_state_dict_mismatch(model, state))
        state["stem.0.weight"] = torch.zeros(256, 200)
        self.assertIsNotNone(_state_dict_mismatch(model, state))


if __name__ == "__main__":
    unittest.main()
