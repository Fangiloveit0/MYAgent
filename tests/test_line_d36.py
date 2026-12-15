# -*- coding: utf-8 -*-
"""線D36 模型/buffer/AWR/沙盒蒐集守衛邊界（base Step248）。

探測重現（皆原行為）：
- sandbox_opponent_entries：state/agent 非 dict 崩潰、
  deck_ids 字串 40 字假牌組、cr NaN/bool、class_id/limit
  NaN 崩潰、無 id 的 agent 第二輪補不滿 limit。
- training_health：pp_utilization=5、pass=-1、ESS=9、
  EV=9 等不可能值與字串指標皆 ok=True 假健康。
- awr_weights：advantage 1e308 量級 mean 溢位回 NaN 權重；
  字串數字元素解析捏造。
- 動作選擇：logits/mask 短於 246 或長度不符 IndexError
  崩潰整局、字串 mask UFuncTypeError、字串 logits 解析。
- buffer 樣本：act=1.9 截斷成 1（AWR 強化錯動作）、
  act/target/pi/state bool 與字串數字靜默捏造；
  metadata NaN/Inf 寫入非法 JSON 字面；
  load_training_samples 丟棄 act（B28 歸因在載入端遺失）。
- play_model_games_batched：train state total_steps
  字串/NaN 在空 matches 也崩潰；sync cr=bool 壓縮成
  1000.5 污染 CR。
"""
import json
import math
import os
import sys
import tempfile
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa


def _agent(**kw):
    d = {"id": 1, "name": "A", "archetype": "x", "slug": "s",
         "deck_ids": list(range(40)), "cr": 1600.0,
         "class_id": 1, "fingerprint": "f"}
    d.update(kw)
    return d


def _sample(act=3, target=0.5, pi=None, g=None):
    if pi is None:
        pi = np.zeros(246, np.float32)
        pi[0] = 1.0
    state = (np.zeros(32, np.float32) if g is None else g,
             np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32))
    return (state, pi, target, act)


class TestD36(unittest.TestCase):
    def test_opponent_entries_guards(self):
        self.assertEqual(sm.sandbox_opponent_entries([_agent()]), [])
        self.assertEqual(sm.sandbox_opponent_entries(
            {"agents": "x"}), [])
        entries = sm.sandbox_opponent_entries({"agents": [
            "bad", _agent(deck_ids="x" * 40, name="假牌組"),
            _agent(id=2, name="B", cr=float("nan"), class_id=2),
            _agent(id=3, name="C", cr=True, class_id=float("nan")),
            _agent(id=4, name="D", cr=1700.0, class_id=3)]})
        names = [e["name"] for e in entries]
        self.assertNotIn("沙盒/假牌組", names)
        for e in entries:
            self.assertTrue(math.isfinite(e["sandbox_cr"]), e)
            self.assertEqual(len(e["deck_ids"]), 40)
            self.assertTrue(all(isinstance(c, (int, str))
                                for c in e["deck_ids"]))
        # limit 壞值不崩潰、bool 不捏造 1
        self.assertEqual(len(sm.sandbox_opponent_entries(
            {"agents": [_agent()]}, limit=float("nan"))), 1)
        self.assertEqual(len(sm.sandbox_opponent_entries(
            {"agents": [_agent(), _agent(id=2, class_id=2)]},
            limit=True)), 2)
        # 無 id 的 agent 第二輪須補滿（原 picked_ids={None} 卡死）
        entries = sm.sandbox_opponent_entries({"agents": [
            _agent(id=None, name="A", cr=1700.0),
            _agent(id=None, name="B", cr=1600.0),
            _agent(id=None, name="C", cr=1500.0)]}, limit=3)
        self.assertEqual([e["name"] for e in entries],
                         ["沙盒/A", "沙盒/B", "沙盒/C"])

    def test_training_health_impossible_values(self):
        h = sm.training_health(
            {"entropy": 1.0, "pp_utilization": 5.0,
             "pass_with_play_rate": -1.0, "avg_end_turn": 8.0,
             "awr_ess": 9.0, "param_delta": 0.1}, value_ev=9.0)
        self.assertFalse(h["ok"], h)
        self.assertGreaterEqual(len(h["alerts"]), 4, h)
        h2 = sm.training_health(
            {"entropy": "1.0", "pp_utilization": "0.9",
             "param_delta": "0.1"}, value_ev="0.5")
        self.assertFalse(h2["ok"], h2)
        # 正常值仍健康
        self.assertTrue(sm.training_health(
            {"entropy": 1.0, "pp_utilization": 1.0,
             "pass_with_play_rate": 0.0, "avg_end_turn": 8.0,
             "awr_ess": 1.0, "param_delta": 0.1},
            value_ev=1.0)["ok"])

    def test_awr_overflow_and_fabrication(self):
        w, ess = sm.awr_weights([1e308, 1e308, -1e308])
        self.assertTrue(np.isfinite(w).all(), w)
        self.assertTrue(math.isfinite(ess), ess)
        self.assertGreater(w[0], w[2])
        w3, _ = sm.awr_weights(["1", "-1"])
        self.assertTrue(np.allclose(w3, 1.0), w3)
        # 正常路徑不變：mean=1、勝高敗低
        w4, _ = sm.awr_weights([1.0, 0.0, -1.0])
        self.assertAlmostEqual(float(w4.mean()), 1.0, places=6)
        self.assertGreater(w4[0], w4[2])

    def test_action_shape_guards(self):
        mask = np.zeros(246)
        mask[0] = 1
        mask[158] = 1
        logits = np.zeros(246)
        logits[158] = 10
        # 短/不符/字串：choose/sample 回結束回合不崩潰
        self.assertEqual(
            sm.choose_model_action(np.zeros(10), np.ones(10)), 158)
        # 長度不一：mask 缺槽視非法、logits 缺槽填極低分
        # （舊 160 維模型 + 246 mask 不全退結束回合）
        self.assertEqual(
            sm.choose_model_action(np.zeros(246), np.ones(10)), 0)
        _logits160 = np.zeros(160)
        _logits160[158] = 10
        self.assertEqual(
            sm.choose_model_action(_logits160, mask, guard=1.0), 0)
        self.assertEqual(
            sm.choose_model_action(["5"] * 246, mask), 158)
        self.assertEqual(
            sm.choose_model_action(logits, ["1"] * 246), 158)
        self.assertEqual(
            sm.sample_model_action(np.zeros(10), np.ones(10),
                                   explore=1.0), 158)
        # masked/training_pi 明示 ValueError，不捏造 pi
        with self.assertRaises(ValueError):
            sm.masked_policy_distribution(np.zeros(10), np.ones(10))
        with self.assertRaises(ValueError):
            sm.masked_policy_distribution(["1"] * 246, mask)
        with self.assertRaises(ValueError):
            sm.training_pi(np.zeros(10), np.ones(10))
        self.assertEqual(sm.meaningful_actions(["1"] * 246), [])
        # 正常路徑不變
        self.assertEqual(
            sm.choose_model_action(logits, mask, guard=1.0), 0)
        pi = sm.training_pi(logits, mask, guard=1.0)
        self.assertEqual(pi.shape, (246,))
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)

    def test_buffer_sample_type_guards_and_act(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            for bad in (_sample(act=1.9), _sample(act=True),
                        _sample(act="5"), _sample(target=True),
                        _sample(target="0.5"),
                        _sample(pi=[True] + [False] * 245),
                        _sample(g=["0.1"] * 32),
                        _sample(g=[True] * 32)):
                info = sm.append_training_samples([bad], path=p)
                self.assertFalse(info["ok"], (bad[2:], info))
            self.assertFalse(os.path.exists(p))
            # metadata NaN/Inf 捨棄不寫非法 JSON，樣本照存
            info = sm.append_training_samples(
                [_sample(act=7)], path=p,
                metadata={"x": float("nan"), "y": float("inf"),
                          "ok": 1})
            self.assertTrue(info["ok"], info)
            _arrays, meta = sm.load_buffer_arrays(path=p)
            self.assertNotIn("x", meta)
            self.assertNotIn("y", meta)
            self.assertEqual(meta["ok"], 1)
            # load_training_samples 保留實際動作 act
            loaded, _info = sm.load_training_samples(path=p)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0][3], 7)

    def test_collect_state_and_sync_cr_guards(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "data"))
            state_p = os.path.join(
                d, "data", "sandbox_train_state.json")
            for bad in ("abc", float("nan"), float("inf"), True,
                        -5):
                with open(state_p, "w", encoding="utf-8") as f:
                    json.dump({"total_steps": bad}, f)
                out = sm.play_model_games_batched(
                    [], {}, {}, lambda s: None, base_dir=d)
                self.assertEqual(out["results"], [])
            # sync：cr=bool 不壓縮成 1000.5，回退 1500
            from ladder_sandbox import state_path
            st = {"version": 1, "cr_scale_version": 4,
                  "agents": [_agent(cr=True)],
                  "shared_model": {"fingerprint": "old"}}
            with open(state_path(d), "w", encoding="utf-8") as f:
                json.dump(st, f)
            info = sm.sync_sandbox_after_training(
                base_dir=d, force=True)
            self.assertTrue(info["ok"], info)
            with open(state_path(d), encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["agents"][0]["cr"], 1500.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
