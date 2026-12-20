# -*- coding: utf-8 -*-
"""線KW255-A：弱套加權採樣。

背景：主流專用訓練偏科（護符主教 25-31%、咒術巫師
CR953 墊底、中速夜魔 76%）；PFSP 的 exp((CR-1500)/300)
使低 CR 弱套樣本保留權重被壓低。弱套 boost（預設 2x，
設定檔 data/sandbox_weak_deck_weight.json 可調，
weight=1 停用）乘在 PFSP 保留權重上、依決策方歸屬；
buffer schema/契約不動。
"""
import contextlib
import json
import os
import random
import sys
import tempfile
import types
import unittest

# 本環境缺 cv2/torch 等（同 test_line_c15 stub 慣例）
for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None  # noqa: E731
sys.modules.setdefault("pydantic", _p)
if "torch" not in sys.modules:
    _t = types.ModuleType("torch")
    _nn = types.ModuleType("torch.nn")

    class _M:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, d):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

    class _L:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    _nn.Module = _M
    _nn.Sequential = _L
    _nn.Linear = _L
    _nn.LayerNorm = _L
    _nn.GELU = _L
    _nn.Tanh = _L
    _f = types.ModuleType("torch.nn.functional")
    _f.gelu = lambda x: x  # noqa: E731
    _f.softmax = lambda x, dim=-1: x  # noqa: E731
    _f.log_softmax = lambda x, dim=-1: x  # noqa: E731
    _f.mse_loss = lambda a, b: 0.0  # noqa: E731
    _nn.functional = _f
    _t.nn = _nn
    _t.Tensor = object
    _t.device = lambda n: n  # noqa: E731
    _t.cuda = types.SimpleNamespace(
        is_available=lambda: False)
    _t.no_grad = contextlib.nullcontext
    _t.from_numpy = lambda a: a  # noqa: E731
    _t.tensor = lambda a, device=None: a  # noqa: E731
    _t.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    _t.load = lambda *a, **k: {}  # noqa: E731
    _t.save = lambda *a, **k: None  # noqa: E731
    sys.modules.setdefault("torch", _t)
    sys.modules.setdefault("torch.nn", _nn)
    sys.modules.setdefault("torch.nn.functional", _f)
_qw = types.ModuleType("PyQt6.QtWidgets")
_qw.QApplication = object
_qw.QWidget = object
_q = types.ModuleType("PyQt6")
_q.QtWidgets = _qw
sys.modules.setdefault("PyQt6", _q)
sys.modules.setdefault("PyQt6.QtWidgets", _qw)

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

import numpy as np  # noqa: E402

import curriculum as cu  # noqa: E402
import ladder_sandbox as lad  # noqa: E402
import shared_model as sm  # noqa: E402


class NormalizeConfigTest(unittest.TestCase):
    def test_defaults(self):
        cfg = cu.normalize_weak_deck_config(None)
        self.assertEqual(cfg["weight"], 2.0)
        self.assertEqual(cfg["slugs"],
                         ["amulet_havencraft",
                          "spellboost_runecraft"])
        self.assertEqual(cfg["winrate_threshold"], 0.40)
        self.assertEqual(cfg["min_games"], 30)

    def test_clamp_and_bad_values(self):
        cfg = cu.normalize_weak_deck_config(
            {"weight": 99, "winrate_threshold": 0.9,
             "min_games": -5})
        self.assertEqual(cfg["weight"],
                         cu.MAX_WEAK_DECK_WEIGHT)
        self.assertEqual(cfg["winrate_threshold"], 0.5)
        self.assertEqual(cfg["min_games"], 0)
        # weight<1 夾 1（停用，不降權）；壞型別回預設
        self.assertEqual(cu.normalize_weak_deck_config(
            {"weight": 0.5})["weight"], 1.0)
        for bad in ("2", True, float("nan"), float("inf")):
            self.assertEqual(cu.normalize_weak_deck_config(
                {"weight": bad})["weight"], 2.0)
        self.assertEqual(
            cu.normalize_weak_deck_config("x")["weight"], 2.0)

    def test_empty_slugs_is_legal(self):
        cfg = cu.normalize_weak_deck_config({"slugs": []})
        self.assertEqual(cfg["slugs"], [])
        # 非 list 回預設；list 內壞元素剔除
        self.assertEqual(len(cu.normalize_weak_deck_config(
            {"slugs": "amulet"})["slugs"]), 2)
        self.assertEqual(cu.normalize_weak_deck_config(
            {"slugs": [" amulet_havencraft ", 3, ""]})["slugs"],
            ["amulet_havencraft"])


class IsWeakDeckTest(unittest.TestCase):
    def test_designated_slugs(self):
        self.assertTrue(cu.is_weak_deck(
            {"slug": "amulet_havencraft"}))
        self.assertTrue(cu.is_weak_deck(
            {"slug": "spellboost_runecraft",
             "winrate": 0.9, "games": 100}))
        self.assertFalse(cu.is_weak_deck(
            {"slug": "midrange_abysscraft",
             "winrate": 0.76, "games": 100}))

    def test_winrate_rule(self):
        # 相對分級：勝率<50% 且局數足夠判弱（新變體不誤判）
        self.assertTrue(cu.is_weak_deck(
            {"slug": "rabbit_havencraft",
             "winrate": 0.31, "games": 30}))
        self.assertFalse(cu.is_weak_deck(
            {"slug": "rabbit_havencraft",
             "winrate": 0.31, "games": 29}))
        self.assertTrue(cu.is_weak_deck(
            {"slug": "rabbit_havencraft",
             "winrate": 0.40, "games": 100}))
        self.assertFalse(cu.is_weak_deck(
            {"slug": "rabbit_havencraft",
             "winrate": 0.50, "games": 100}))
        # 門檻 0 停用勝率判定；壞值不判弱
        self.assertFalse(cu.is_weak_deck(
            {"winrate": 0.1, "games": 100},
            {"winrate_threshold": 0}))
        for bad in ({"winrate": "0.1", "games": 100},
                    {"winrate": True, "games": 100},
                    {"winrate": float("nan"), "games": 100},
                    None, "x"):
            self.assertFalse(cu.is_weak_deck(bad))

    def test_boost(self):
        weak = {"slug": "amulet_havencraft"}
        strong = {"slug": "midrange_abysscraft",
                  "winrate": 0.76, "games": 100}
        self.assertEqual(cu.weak_deck_boost(weak), 2.0)
        self.assertEqual(cu.weak_deck_boost(strong), 1.0)
        self.assertEqual(cu.weak_deck_boost(
            weak, {"weight": 3.5}), 3.5)
        # weight=1 停用：全體 1.0，行為與舊版一致
        self.assertEqual(cu.weak_deck_boost(
            weak, {"weight": 1}), 1.0)


class ConfigFileTest(unittest.TestCase):
    def test_roundtrip_and_bad_file(self):
        with tempfile.TemporaryDirectory() as d:
            # 缺檔回預設 2x
            self.assertEqual(
                lad.load_weak_deck_config(d)["weight"], 2.0)
            saved = lad.save_weak_deck_config(
                d, {"weight": 3.0, "slugs": ["amulet_havencraft"]})
            self.assertEqual(saved["weight"], 3.0)
            loaded = lad.load_weak_deck_config(d)
            self.assertEqual(loaded["weight"], 3.0)
            self.assertEqual(loaded["slugs"],
                             ["amulet_havencraft"])
            # 損壞檔回預設不崩潰
            with open(lad.weak_deck_config_path(d), "w",
                      encoding="utf-8") as f:
                f.write("{壞掉")
            self.assertEqual(
                lad.load_weak_deck_config(d)["weight"], 2.0)
            with open(lad.weak_deck_config_path(d), "w",
                      encoding="utf-8") as f:
                json.dump({"weight": "99"}, f)
            self.assertEqual(
                lad.load_weak_deck_config(d)["weight"], 2.0)


class PerSideWeightTest(unittest.TestCase):
    def _play(self, match):
        cards = {f"1{i:04d}": {"name": f"c{i}", "cost": 1,
                                "class_id": 1, "type": 1,
                                "atk": 3, "hp": 3}
                 for i in range(60)}
        db = types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(
                24, np.float32))
        deck = [f"1{i % 60:04d}" for i in range(40)]
        match = {"deck_ids_a": deck, "deck_ids_b": deck,
                 "a_is_first": True, "seed": 7, **match}

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10  # 永遠結束回合至回合上限
            return logits, np.zeros(len(states))

        return sm.play_model_games_batched(
            [match], cards, db, evaluator, batch_size=1,
            collect_training=True)

    def test_weak_side_weighted_opponent_not(self):
        out = self._play({"sample_weight": 1.0,
                          "sample_weight_a": 2.0,
                          "sample_weight_b": 1.0,
                          "weak_a": True, "weak_b": False})
        w = out["sample_weights"]
        flags = out["sample_weak_flags"]
        self.assertEqual(len(w), len(out["samples"]))
        self.assertEqual(len(flags), len(out["samples"]))
        self.assertGreater(sum(flags), 0)
        self.assertGreater(len(flags) - sum(flags), 0)
        for wi, fi in zip(w, flags):
            self.assertEqual(wi, 2.0 if fi else 1.0)

    def test_legacy_match_weight_unchanged(self):
        # 舊呼叫端只給 sample_weight：逐方皆同、旗標全 False
        out = self._play({"sample_weight": 1.5})
        self.assertTrue(out["sample_weights"])
        self.assertTrue(all(
            wi == 1.5 for wi in out["sample_weights"]))
        self.assertFalse(any(out["sample_weak_flags"]))

    def test_bad_side_weight_falls_back(self):
        out = self._play({"sample_weight": 1.5,
                          "sample_weight_a": None,
                          "sample_weight_b": float("nan")})
        self.assertTrue(out["sample_weights"])
        self.assertTrue(all(
            wi in (1.0, 1.5) for wi in out["sample_weights"]))


class RetentionShareTest(unittest.TestCase):
    def test_weak_share_rises_with_boost(self):
        # 弱套樣本 100/1000（10%），2x 保留權重抽 200 筆
        weights = [2.0] * 100 + [1.0] * 900
        keep = sm.weighted_sample_indices(
            weights, 200, rng=random.Random(42))
        weak_kept = sum(1 for i in keep if i < 100)
        share = weak_kept / len(keep)
        print(f"[diag] 弱套存入佔比 {share:.1%}（收集 10%）")
        self.assertGreater(share, 0.12)
        self.assertLess(share, 0.26)
        # weight=1（停用）佔比回到約 10%
        keep1 = sm.weighted_sample_indices(
            [1.0] * 1000, 200, rng=random.Random(42))
        share1 = sum(1 for i in keep1 if i < 100) / len(keep1)
        self.assertLess(share1, share)


class WiringTest(unittest.TestCase):
    def test_ladder_wiring_and_contracts(self):
        src_path = os.path.join(
            os.path.dirname(__file__), "..", "sv_ai_v2",
            "ladder_sandbox.py")
        with open(src_path, encoding="utf-8") as f:
            src = f.read()
        for key in ("弱套樣本加權", "弱套樣本分布",
                    "sandbox_weak_deck_weight.json",
                    "sample_weight_a", "weak_deck_config"):
            self.assertIn(key, src)
        # 契約未動
        self.assertEqual(sm.BUFFER_SCHEMA, 4)
        from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM
        self.assertEqual(
            (ACTION_SIZE, GLOBAL_DIM, ITEM_DIM), (246, 47, 24))


if __name__ == "__main__":
    unittest.main()
