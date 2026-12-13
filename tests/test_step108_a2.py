"""Step108A 測試（2）：確定性對局序列與搜尋等價。

覆蓋 Step108A 改動的整體等價性：同一種子、同一貪婪策略的
完整對局，其每步觀測（encode_structured_state）、合法動作
（get_legal_mask）、終局結果（winner/turn）在改動後仍確定
一致；clone 後分叉的同一動作序列觀測一致；單一決定化樹
（run_single_determinized_tree）在 stub evaluator 下的 pi
與 root value 兩次執行完全相同。這些路徑涵蓋 clone /
legal mask / encode / step / execute_compiled_branches，
即 Step108A 全部五項改動的熱路徑。
契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、hand (9,16)、board (5,16)。
執行：python3 tests/test_step108_a2.py（本環境無 torch/cv2，
以 stub import，同既有測試模式）；完整訓練 episodes/sec
需實機 torch 環境量測。
"""
import contextlib
import os
import random
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash",
                 "rapidocr_onnxruntime", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["cv2"].cvtColor = lambda img, code: img
    # Step 107 A 組：不可寫成 Client = object——全 discover 執行時
    # 此行會直接覆寫 test_step1.py 已安裝的共用 stub，後面
    # test_step32_gemini 的 crawl_via_playwright 呼叫
    # httpx.Client(timeout=15.0) 會 TypeError: object() takes
    # no arguments。改用接受 kwargs、可作 context manager 的替身。
    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **k):
            return None

    sys.modules["httpx"].Client = _Client
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace()
    qt_gui = types.ModuleType("PyQt6.QtGui")
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    if "torch" in sys.modules:
        return
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None,
            param_groups=[{"lr": 0.001}]))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional


_install_stubs()

from bench import (bench_train_stub, make_stub_evaluator,  # noqa: E402
                   synthetic_cards, synthetic_db)
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from module_4_brain import run_single_determinized_tree  # noqa: E402


def _deck():
    cards = synthetic_cards()
    return [cards[i % len(cards)] for i in range(40)]


def _greedy_first_legal(env):
    """確定性策略：最小索引合法動作（結束回合 158 恆合法）。"""
    legal = np.flatnonzero(env.get_legal_mask())
    return int(legal[0]) if len(legal) else 158


def _record_trajectory(seed, max_steps=400):
    """同一種子完整對局：每步記錄觀測／mask／狀態與終局。"""
    db = synthetic_db()
    deck = _deck()
    env = SVHeadlessEnv(list(deck), list(deck), seed=seed)
    records = []
    steps = 0
    while not env.done and steps < max_steps:
        state = env.encode_structured_state(db)
        mask = env.get_legal_mask()
        records.append((
            tuple(a.tobytes() for a in state),
            mask.tobytes(), env.active,
            tuple(env.hp), env.turn))
        action = _greedy_first_legal(env)
        ok = env.step(action)
        records.append(("step_ok", ok, action))
        steps += 1
    return records, env.winner, env.turn, env.done


class TestDeterministicGame(unittest.TestCase):
    def test_same_seed_same_trajectory(self):
        rec1, w1, t1, done1 = _record_trajectory(seed=123)
        rec2, w2, t2, done2 = _record_trajectory(seed=123)
        self.assertTrue(done1)
        self.assertEqual(rec1, rec2)
        self.assertEqual((w1, t1), (w2, t2))
        self.assertIn(w1, (0, 1, -1))
        self.assertGreater(len(rec1), 10)

    def test_different_seed_usually_differs(self):
        #  sanity：種子確實影響對局（非恆定軌跡的假陽性）。
        rec1, w1, t1, _ = _record_trajectory(seed=123)
        rec2, w2, t2, _ = _record_trajectory(seed=777)
        self.assertNotEqual((rec1, w1, t1), (rec2, w2, t2))

    def test_clone_midgame_same_sequence(self):
        db = synthetic_db()
        deck = _deck()
        env = SVHeadlessEnv(list(deck), list(deck), seed=42)
        for _ in range(20):
            if env.done:
                break
            env.step(_greedy_first_legal(env))
        clone = env.clone()
        for _ in range(30):
            if env.done or clone.done:
                break
            s1 = env.encode_structured_state(db)
            s2 = clone.encode_structured_state(db)
            self.assertEqual(
                tuple(a.tobytes() for a in s1),
                tuple(a.tobytes() for a in s2))
            self.assertEqual(env.get_legal_mask().tobytes(),
                             clone.get_legal_mask().tobytes())
            action = _greedy_first_legal(env)
            self.assertEqual(env.step(action), clone.step(action))
        self.assertEqual((env.winner, env.turn),
                         (clone.winner, clone.turn))


class TestSingleTreeDeterminism(unittest.TestCase):
    def test_pi_identical_across_runs(self):
        db = synthetic_db()
        deck = _deck()
        evaluator = make_stub_evaluator()
        results = []
        for _ in range(2):
            env = SVHeadlessEnv(list(deck), list(deck), seed=55)
            random.seed(999)
            hidden_pool = (env.hands[1 - env.active]
                           + env.decks[1 - env.active])
            pi, value = run_single_determinized_tree(
                env, None, db, "cpu", hidden_pool, sims=8,
                evaluator=evaluator)
            results.append((pi, value))
        (pi1, v1), (pi2, v2) = results
        self.assertTrue(np.array_equal(pi1, pi2))
        self.assertEqual(v1, v2)

    def test_pi_legal_only_and_sums_to_one(self):
        db = synthetic_db()
        deck = _deck()
        env = SVHeadlessEnv(list(deck), list(deck), seed=55)
        random.seed(999)
        hidden_pool = (env.hands[1 - env.active]
                       + env.decks[1 - env.active])
        pi, _ = run_single_determinized_tree(
            env, None, db, "cpu", hidden_pool, sims=8,
            evaluator=make_stub_evaluator())
        mask = env.get_legal_mask()
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertTrue(np.all(pi[mask <= 0] == 0.0))


class TestBenchTrainStubSmoke(unittest.TestCase):
    def test_bench_train_stub_runs(self):
        result = bench_train_stub(episodes=1, sims=4, seed=28)
        self.assertEqual(result["episodes"], 1)
        self.assertGreater(result["avg_steps"], 0)
        self.assertGreater(result["episodes_per_sec"], 0.0)
        self.assertFalse(result["includes_nn"])


if __name__ == "__main__":
    unittest.main()
