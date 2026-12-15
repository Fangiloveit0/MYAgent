# -*- coding: utf-8 -*-
"""線B28 沙盒回饋訓練路徑：AWR 實際執行動作歸因。

探測重現：guard=1、多合法動作時 training_pi 結束回合封頂
0.05 仍為 argmax，實際執行的是有意義動作，舊 AWR 以
argmax(pi) 強化未執行的空過。修：樣本/buffer 存 act。
"""
import json, os, sys, tempfile, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa


def _sample(pi, act=None, target=0.5):
    base = ((np.zeros(32, np.float32),
             np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32)), pi, target)
    return base if act is None else base + (act,)


class TestB28(unittest.TestCase):
    def test_pi_argmax_end_but_act_preserved(self):
        mask = np.zeros(246); mask[:40] = 1; mask[158] = 1
        logits = np.zeros(246); logits[158] = 10
        pi = sm.training_pi(logits, mask, guard=1.0)
        # 前提：argmax(pi)=結束回合，實際執行 != 158
        self.assertEqual(int(np.argmax(pi)), 158)
        executed = sm.choose_model_action(logits, mask, guard=1.0)
        self.assertNotEqual(executed, 158)
        with tempfile.TemporaryDirectory() as d:
            info = sm.append_training_samples(
                [_sample(pi, act=executed)], base_dir=d)
            self.assertTrue(info["ok"], info)
            arrays, _m = sm.load_buffer_arrays(base_dir=d)
            self.assertEqual(int(arrays["act"][0]), executed)

    def test_old_buffer_without_act_synthesizes_argmax(self):
        pi = np.zeros(246, np.float32); pi[7] = 1.0
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            sm.append_training_samples([_sample(pi, act=3)], path=p)
            arrays, _m = sm.load_buffer_arrays(path=p)
            old = {k: v for k, v in arrays.items() if k != "act"}
            np.savez(p, meta=np.asarray(json.dumps(
                {"schema": sm.BUFFER_SCHEMA,
                 "cumulative_added": 1})), **old)
            loaded, _m2 = sm.load_buffer_arrays(path=p)
            self.assertEqual(int(loaded["act"][0]), 7)
            # append 新樣本後舊 act 保留、新 act 為實際動作
            sm.append_training_samples([_sample(pi, act=3)], path=p)
            loaded2, _m3 = sm.load_buffer_arrays(path=p)
            self.assertEqual([int(x) for x in loaded2["act"]],
                             [7, 3])

    def test_reserved_action_rejected(self):
        pi = np.zeros(246, np.float32); pi[0] = 1.0
        pi_r = np.zeros(246, np.float32); pi_r[159] = 1.0
        with tempfile.TemporaryDirectory() as d:
            bad_act = sm.append_training_samples(
                [_sample(pi, act=159)], base_dir=d)
            self.assertFalse(bad_act["ok"])
            bad_pi = sm.append_training_samples(
                [_sample(pi_r)], base_dir=d)
            self.assertFalse(bad_pi["ok"])
            bad_range = sm.append_training_samples(
                [_sample(pi, act=246)], base_dir=d)
            self.assertFalse(bad_range["ok"])

    def test_train_and_collect_use_executed_action(self):
        src = open(os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2", "shared_model.py"),
                   encoding="utf-8").read()
        train = src.split("def train_on_sandbox_buffer")[1]
        self.assertIn('arrays["act"][idx]', train)
        self.assertNotIn("act = pi.argmax", train)
        # 收集端 traj 帶 action、非法改記強制結束回合
        # 線LD255：traj 末欄擴充進攻獎勵，action 仍入樣本
        self.assertIn("int(action), 0.0))", src)
        self.assertIn("_last[:5] + (", src)
        self.assertIn("END_TURN_ACTION, _agg_val)", src)
        # 權重已寫入後 state 失敗改警示不假報未更新
        self.assertIn('"warning": _state_warn', train)


if __name__ == "__main__":
    unittest.main()
