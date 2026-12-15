# -*- coding: utf-8 -*-
"""線BQ255：optimizer state 載入 dtype/形狀/超參守衛。

torch load_state_dict 對 state tensor 形狀不符照單全收
（廣播污染動量）、dtype 自動 cast、lr 型別損壞 step 才崩；
空 dict 原被 truthiness 靜默跳過卻回 episode 假續訓。
本環境無 torch，以 numpy stub 模擬 tensor shape/dtype 與
torch 的照單全收行為，驗 load_checkpoint 事前拒載且
模型/optimizer 皆不被部分載入污染。
"""
import copy, math, os, tempfile, types, unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = open(os.path.join(ROOT, "sv_ai_v2", "module_4_brain.py"),
           encoding="utf-8").read()


def _load_funcs(ckpt):
    seg = SRC[SRC.index("def _state_dict_mismatch"):
              SRC.index("def format_train_progress")]
    seg += SRC[SRC.index("def checkpoint_path"):
               SRC.index("def prev_weights_path")]
    torch = types.SimpleNamespace(
        load=lambda *a, **k: ckpt,
        save=lambda payload, path: open(path, "wb").write(b"x"))
    ns = {"os": os, "copy": copy, "math": math, "torch": torch,
          "MODEL_WEIGHTS_PATH": "unused.pt",
          "_strict_float": lambda v: float(v) if isinstance(
              v, (int, float)) and not isinstance(v, bool) else None}
    exec(seg, ns)
    return ns


class _Model:
    def __init__(self):
        self._state = {"w": np.zeros(4, dtype=np.float32)}
    def state_dict(self):
        return {k: v.copy() for k, v in self._state.items()}
    def load_state_dict(self, state):
        self._state = {k: v.copy() for k, v in state.items()}


class _Opt:
    """模擬 torch AdamW：param_groups 帶真參數、load 照單全收。"""
    def __init__(self):
        self.param_groups = [{
            "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
            "weight_decay": 1e-4, "amsgrad": False,
            "params": [np.zeros(4, dtype=np.float32),
                       np.zeros((2, 3), dtype=np.float32)]}]
        self.loaded = None
    def state_dict(self):
        return {"state": {}, "param_groups": []}
    def load_state_dict(self, state):
        self.loaded = state


def _good_opt():
    return {
        "state": {
            0: {"step": np.array(3.0),
                "exp_avg": np.zeros(4, np.float32),
                "exp_avg_sq": np.zeros(4, np.float32)},
            1: {"step": 3,
                "exp_avg": np.zeros((2, 3), np.float32),
                "exp_avg_sq": np.zeros((2, 3), np.float32)}},
        "param_groups": [{
            "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
            "weight_decay": 1e-4, "amsgrad": False,
            "params": [0, 1]}]}


def _run(opt_state):
    ckpt = {"model": {"w": np.ones(4, dtype=np.float32)},
            "optimizer": opt_state, "episode": 7}
    ns = _load_funcs(ckpt)
    model, opt = _Model(), _Opt()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.pt")
        open(path + ".checkpoint.pt", "wb").write(b"x")
        result = ns["load_checkpoint"](model, opt, path)
    return result, model, opt


class TestOptimizerStateGuard(unittest.TestCase):
    def test_good_state_loads(self):
        result, model, opt = _run(_good_opt())
        self.assertEqual(result, 7)
        self.assertIsNotNone(opt.loaded)
        self.assertEqual(float(model._state["w"].sum()), 4.0)

    def test_missing_state_entry_and_none_optimizer_ok(self):
        # 未 step 過的參數無 state 條目為合法；存檔無
        # optimizer（None）維持權重+episode 續訓。
        state = _good_opt()
        del state["state"][1]
        self.assertEqual(_run(state)[0], 7)
        result, model, opt = _run(None)
        self.assertEqual(result, 7)
        self.assertIsNone(opt.loaded)

    def test_bad_shape_dtype_rejected_unchanged(self):
        for mutate in (
                lambda s: s["state"][0].update(
                    exp_avg=np.zeros(1, np.float32)),
                lambda s: s["state"][1].update(
                    exp_avg=np.zeros((3, 2), np.float32)),
                lambda s: s["state"][0].update(
                    exp_avg=np.zeros(4, np.float64)),
                lambda s: s["state"][0].update(
                    exp_avg_sq=np.zeros(4, np.int64)),
                lambda s: s["state"][0].update(exp_avg=[0.0] * 4)):
            state = _good_opt()
            mutate(state)
            result, model, opt = _run(state)
            self.assertEqual(result, 0)
            self.assertIsNone(opt.loaded)
            self.assertEqual(float(model._state["w"].sum()), 0.0)

    def test_bad_structure_and_hyperparams_rejected(self):
        cases = []
        cases.append({})
        cases.append({"state": {}, "param_groups": []})
        state = _good_opt()
        state["state"][5] = state["state"].pop(0)
        cases.append(state)
        state = _good_opt()
        state["state"][0]["step"] = np.array([1.0, 2.0])
        cases.append(state)
        state = _good_opt()
        state["state"][0]["step"] = -1
        cases.append(state)
        for key, bad in (("lr", "x"), ("lr", float("nan")),
                         ("eps", 0), ("weight_decay", -1.0),
                         ("betas", (0.9, 1.0)),
                         ("betas", (0.9,)),
                         ("amsgrad", "yes")):
            state = _good_opt()
            state["param_groups"][0][key] = bad
            cases.append(state)
        state = _good_opt()
        state["param_groups"][0]["params"] = [0]
        cases.append(state)
        for state in cases:
            result, model, opt = _run(state)
            self.assertEqual(result, 0, state)
            self.assertIsNone(opt.loaded)
            self.assertEqual(float(model._state["w"].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
