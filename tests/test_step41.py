"""Step41A 測試：演算法優化（module_4_brain）。

覆蓋：Dirichlet 根節點噪聲（訓練專用、live 預設關、僅根
節點）、溫度退火採樣（pi 目標不變）、FPU reduction
（含 Step37 視角：結束回合到達節點父 Q 取負）、梯度裁剪、
每 episode 多次梯度更新次數、train_offline_v2 參數
plumbing 預設值、平行/循序樹在噪聲開啟時仍等價。
執行：python3 tests/test_step41.py（在 step41/ 目錄下）
"""
import contextlib
import inspect
import os
import random
import sys
import types
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        mod = types.ModuleType(name)
        if name == "keyboard":
            mod.is_pressed = lambda key: False
        sys.modules.setdefault(name, mod)
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0))
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    rapid = types.ModuleType("rapidocr_onnxruntime")
    rapid.RapidOCR = object
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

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
    functional.softmax = lambda x, dim=-1: x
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
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

import module_4_brain as brain_mod  # noqa: E402
from bench import synthetic_db  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_4_brain import (  # noqa: E402
    DIRICHLET_ALPHA, DIRICHLET_EPSILON, FPU_REDUCTION,
    GRAD_CLIP_NORM, MCTSNode, TAU_FINAL, TAU_INIT, TEMP_MOVES,
    _DeterminizedTree, apply_dirichlet_noise, clip_gradients,
    gradient_updates_for_episode, run_parallel_determinized_trees,
    run_single_determinized_tree, sample_action_from_pi,
    temperature_for_step, train_offline_v2, unvisited_q)


def _card(cid, cost=2, atk=3, hp=3):
    return {"id": cid, "name": f"卡{cid}", "class_id": 5,
            "cost": cost, "atk": atk, "hp": hp,
            "type": "follower", "target": "none",
            "keywords": [], "effects": {}}


def _deck():
    return [_card(f"c{i}", cost=1 + i % 4) for i in range(40)]


def _behind_env():
    random.seed(3)
    env = SVHeadlessEnv(_deck(), _deck())
    env.turn, env.active = 6, 0
    env.hp = [6, 20]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.boards[0] = []
    env.boards[1] = [Follower(_card("b1", atk=5, hp=5)),
                     Follower(_card("b2", atk=4, hp=4))]
    env.hands[0] = [_card("h1", cost=3, atk=4, hp=4),
                    _card("h2", cost=2, atk=2, hp=2)]
    return env


def _advantage_evaluator(states):
    logits = np.zeros((len(states), 160), dtype=np.float32)
    values = []
    for g, hm, mb, ob in states:
        values.append(np.tanh((g[1] - g[2]) * 2.0
                              + (mb.sum() - ob.sum()) * 0.05
                              + hm.sum() * 0.01))
    return logits, np.array(values, dtype=np.float32)


def _manual_tree(env, **kwargs):
    return _DeterminizedTree(
        env, synthetic_db(),
        env.hands[1 - env.active] + env.decks[1 - env.active],
        sims=10, **kwargs)


def _node(prior, visits=0, value_sum=0.0):
    node = MCTSNode(prior)
    node.visits = visits
    node.value_sum = value_sum
    return node


class TestDirichletNoise(unittest.TestCase):
    def test_mixing_sum_and_bounds(self):
        priors = np.array([0.7, 0.2, 0.1])
        out = apply_dirichlet_noise(
            priors, alpha=0.3, epsilon=0.25,
            rng=np.random.RandomState(1))
        self.assertAlmostEqual(float(out.sum()), 1.0, places=9)
        # 每分量至少保留 (1-eps) 的原先驗質量
        self.assertTrue(np.all(out >= 0.75 * priors - 1e-12))
        self.assertFalse(np.allclose(out, priors))

    def test_seeded_reproducible_and_pure_noise(self):
        priors = np.array([0.5, 0.5])
        a = apply_dirichlet_noise(priors, 0.3, 1.0,
                                  rng=np.random.RandomState(7))
        b = apply_dirichlet_noise(priors, 0.3, 1.0,
                                  rng=np.random.RandomState(7))
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(float(a.sum()), 1.0, places=9)

    def test_disabled_returns_copy_without_consuming_rng(self):
        priors = np.array([0.3, 0.7])
        for alpha, eps in ((0.0, 0.25), (0.3, 0.0), (0.3, -1.0)):
            rng = np.random.RandomState(42)
            out = apply_dirichlet_noise(priors, alpha, eps, rng=rng)
            np.testing.assert_array_equal(out, priors)
            # rng 未被消耗：下一個抽樣與全新同種子相同
            self.assertEqual(
                rng.rand(), np.random.RandomState(42).rand())
        out = apply_dirichlet_noise(priors, 0.0, 0.0)
        out[0] = 9.0
        self.assertEqual(priors[0], 0.3)  # 複本，不污染輸入

    def test_root_only_and_live_default_off(self):
        env = _behind_env()
        # live 預設（不傳噪聲參數）：根先驗 = 均勻 softmax
        tree = _manual_tree(env)
        self.assertIsNotNone(tree.request_leaf())
        tree.apply_leaf(np.zeros(160, dtype=np.float32), 0.0)
        priors = [c.prior for c in tree.root.children.values()]
        self.assertTrue(all(abs(p - priors[0]) < 1e-12
                            for p in priors))
        # 訓練開啟：根先驗被噪聲打散、總和維持 1
        tree = _manual_tree(env, dirichlet_alpha=0.3,
                            dirichlet_epsilon=0.25,
                            rng=np.random.RandomState(5))
        self.assertIsNotNone(tree.request_leaf())
        tree.apply_leaf(np.zeros(160, dtype=np.float32), 0.0)
        priors = np.array([c.prior
                           for c in tree.root.children.values()])
        self.assertAlmostEqual(float(priors.sum()), 1.0, places=6)
        self.assertGreater(float(priors.max() - priors.min()), 0.01)
        # 非根節點展開不加噪聲：均勻 logits -> 均勻先驗
        self.assertIsNotNone(tree.request_leaf())
        sim, node, path, legal = tree._pending
        self.assertIsNot(node, tree.root)
        tree.apply_leaf(np.zeros(160, dtype=np.float32), 0.0)
        child_priors = [c.prior for c in node.children.values()]
        self.assertTrue(child_priors)
        self.assertTrue(all(abs(p - child_priors[0]) < 1e-12
                            for p in child_priors))


class TestTemperature(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(temperature_for_step(0), TAU_INIT)
        self.assertEqual(
            temperature_for_step(TEMP_MOVES - 1), TAU_INIT)
        self.assertAlmostEqual(
            temperature_for_step(TEMP_MOVES), TAU_INIT, places=9)
        taus = [temperature_for_step(s) for s in range(30, 61)]
        self.assertTrue(all(a >= b for a, b in zip(taus, taus[1:])))
        # 衰減中點為幾何平均 sqrt(1.0*0.1)
        self.assertAlmostEqual(temperature_for_step(45),
                               np.sqrt(0.1), places=6)
        self.assertEqual(temperature_for_step(60), TAU_FINAL)
        self.assertEqual(temperature_for_step(500), TAU_FINAL)

    def test_schedule_edge_cases(self):
        self.assertEqual(
            temperature_for_step(31, temp_moves=30, decay_moves=0),
            TAU_FINAL)
        self.assertEqual(
            temperature_for_step(100, tau_final=0.0), 0.0)
        self.assertGreater(
            temperature_for_step(45, tau_final=0.0), 0.0)

    def test_sampling_tau1_matches_pi(self):
        pi = np.array([0.5, 0.3, 0.2])
        rng = np.random.RandomState(11)
        draws = [sample_action_from_pi(pi, 1.0, rng=rng)
                 for _ in range(4000)]
        freq = np.bincount(draws, minlength=3) / 4000
        np.testing.assert_allclose(freq, pi, atol=0.03)

    def test_sampling_low_tau_near_argmax_and_pi_unchanged(self):
        pi = np.array([0.5, 0.3, 0.2])
        before = pi.copy()
        rng = np.random.RandomState(11)
        draws = [sample_action_from_pi(pi, TAU_FINAL, rng=rng)
                 for _ in range(1000)]
        self.assertGreater(draws.count(0) / 1000, 0.98)
        np.testing.assert_array_equal(pi, before)  # 目標不變
        self.assertEqual(sample_action_from_pi(pi, 0.0), 0)
        self.assertEqual(sample_action_from_pi(pi, -1.0), 0)
        self.assertEqual(
            sample_action_from_pi(np.zeros(160), 1.0), 0)


class TestFpu(unittest.TestCase):
    def test_unvisited_q_pure(self):
        self.assertAlmostEqual(unvisited_q(0.5, 0.2), 0.3)
        self.assertAlmostEqual(unvisited_q(-0.5, 0.0), -0.5)
        self.assertEqual(unvisited_q(-0.95, 0.2), -1.0)  # 夾下限
        self.assertEqual(unvisited_q(0.5), 0.5 - FPU_REDUCTION)

    def test_losing_position_unvisited_not_overattractive(self):
        # 父 Q=-0.9：已訪問結束回合 Q=-0.9 vs 未訪問出牌。
        # FPU=clip(-1.1)=-1 -> 選已訪問；舊版未訪問 Q=0
        # （以 reduction=-0.9 重現）-> 誤選未訪問。
        for reduction, expect_end in ((FPU_REDUCTION, True),
                                      (-0.9, False)):
            tree = _manual_tree(_behind_env(),
                                fpu_reduction=reduction)
            tree.root.visits, tree.root.value_sum = 10, -9.0
            end = _node(0.01, visits=10, value_sum=-9.0)
            play = _node(0.01)
            tree.root.children = {158: end, 0: play}
            self.assertIsNotNone(tree.request_leaf())
            chosen = tree._pending[2][-1][0]
            self.assertIs(chosen, end if expect_end else play)

    def test_winning_position_unvisited_still_explored(self):
        # 父 Q=+0.9：FPU=0.7，未訪問靠探索項勝出；
        # 舊版未訪問 Q=0（reduction=0.9 重現）則不探索。
        for reduction, expect_play in ((FPU_REDUCTION, True),
                                       (0.9, False)):
            tree = _manual_tree(_behind_env(),
                                fpu_reduction=reduction)
            tree.root.visits, tree.root.value_sum = 10, 9.0
            end = _node(0.054, visits=10, value_sum=9.0)
            play = _node(0.054)
            tree.root.children = {158: end, 0: play}
            self.assertIsNotNone(tree.request_leaf())
            chosen = tree._pending[2][-1][0]
            self.assertIs(chosen, play if expect_play else end)

    def test_fpu_parent_q_perspective_after_end_turn(self):
        # Step37 視角：mid 由玩家0結束回合到達，mid.q=+0.9
        # 為玩家0視角；玩家1行動時父 Q 應為 -0.9，
        # FPU=clip(-1.1)=-1 -> 選已訪問結束回合（Q=-0.9，
        # 玩家1視角）。若未取負，FPU=+0.7 將誤選未訪問。
        tree = _manual_tree(_behind_env())
        tree.root.visits, tree.root.value_sum = 10, 9.0
        mid = _node(1.0, visits=10, value_sum=9.0)
        end = _node(0.01, visits=10, value_sum=-9.0)
        play = _node(0.01)
        mid.children = {158: end, 0: play}
        tree.root.children = {158: mid}
        self.assertIsNotNone(tree.request_leaf())
        sim, node, path, legal = tree._pending
        self.assertIs(path[-1][0], end)
        self.assertEqual(sim.active, 0)  # 兩次結束回合回到玩家0

    def test_step37_behind_position_still_holds(self):
        # FPU 預設啟用下，落後局面 pi 不偏好結束回合、
        # root value 為負（Step37A 回歸）。
        env = _behind_env()
        tree = _DeterminizedTree(
            env, synthetic_db(),
            env.hands[1] + env.decks[1], sims=160)
        while not tree.done:
            state = tree.request_leaf()
            if state is None:
                break
            logits, values = _advantage_evaluator([state])
            tree.apply_leaf(logits[0], float(values[0]))
        pi, root_val = tree.result()
        self.assertLess(root_val, 0.0)
        meaningful = [pi[a] for a in range(160)
                      if a != 158 and pi[a] > 0]
        self.assertLess(float(pi[158]), max(meaningful))


class TestGradClipAndUpdates(unittest.TestCase):
    def test_clip_gradients_injected_and_disabled(self):
        calls = []

        def fake_clip(params, max_norm):
            calls.append((list(params), max_norm))
            return 2.5

        model = types.SimpleNamespace(
            parameters=lambda: ["p1", "p2"])
        self.assertEqual(
            clip_gradients(model, 1.0, clip_fn=fake_clip), 2.5)
        self.assertEqual(calls, [(["p1", "p2"], 1.0)])
        for disabled in (0, -1.0, None):
            self.assertIsNone(clip_gradients(
                model, disabled, clip_fn=fake_clip))
        self.assertEqual(len(calls), 1)  # 停用時不呼叫
        # stub torch 無 nn.utils：預設路徑回 None 不崩潰
        self.assertIsNone(clip_gradients(model, GRAD_CLIP_NORM))

    def test_gradient_updates_auto_and_explicit(self):
        self.assertEqual(gradient_updates_for_episode(0), 1)
        self.assertEqual(gradient_updates_for_episode(15), 1)
        self.assertEqual(gradient_updates_for_episode(32), 4)  # Step83 每8步1次
        self.assertEqual(gradient_updates_for_episode(80), 10)
        self.assertEqual(gradient_updates_for_episode(128), 16)
        self.assertEqual(gradient_updates_for_episode(1000), 16)
        self.assertEqual(gradient_updates_for_episode(80, 3), 3)
        self.assertEqual(gradient_updates_for_episode(80, 0), 0)
        self.assertEqual(gradient_updates_for_episode(80, -2), 0)


class TestPlumbingDefaults(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(
            (DIRICHLET_ALPHA, DIRICHLET_EPSILON), (0.3, 0.25))
        self.assertEqual(FPU_REDUCTION, 0.2)
        self.assertEqual(GRAD_CLIP_NORM, 1.0)
        self.assertEqual((TEMP_MOVES, TAU_INIT, TAU_FINAL),
                         (30, 1.0, 0.1))

    def test_train_defaults_training_only_noise(self):
        params = inspect.signature(train_offline_v2).parameters
        self.assertEqual(params["dirichlet_alpha"].default, 0.3)
        self.assertEqual(params["dirichlet_epsilon"].default, 0.25)
        self.assertEqual(params["fpu_reduction"].default, 0.2)
        self.assertEqual(params["grad_clip_norm"].default, 1.0)
        self.assertIsNone(params["updates_per_episode"].default)
        self.assertEqual(params["temp_moves"].default, 30)
        self.assertEqual(params["tau_init"].default, 1.0)
        self.assertEqual(params["tau_final"].default, 0.1)

    def test_live_paths_noise_off_by_default(self):
        for fn in (run_single_determinized_tree,
                   run_parallel_determinized_trees,
                   _DeterminizedTree.__init__):
            params = inspect.signature(fn).parameters
            self.assertEqual(params["dirichlet_alpha"].default, 0.0)
            self.assertEqual(
                params["dirichlet_epsilon"].default, 0.0)
            self.assertEqual(params["fpu_reduction"].default, 0.2)

    def test_train_loop_wiring(self):
        src = inspect.getsource(train_offline_v2)
        self.assertIn("dirichlet_alpha=dirichlet_alpha", src)
        self.assertIn("dirichlet_epsilon=dirichlet_epsilon", src)
        self.assertIn("sample_action_from_pi(pi, tau)", src)
        self.assertIn("temperature_for_step(", src)
        self.assertIn("gradient_updates_for_episode(", src)
        self.assertIn("clip_gradients(model, grad_clip_norm)", src)
        # 裁剪在 backward 後、step 前
        self.assertLess(src.index("loss.backward()"),
                        src.index("clip_gradients("))
        self.assertLess(src.index("clip_gradients("),
                        src.index("optimizer.step()"))

    def test_parallel_matches_sequential_with_noise(self):
        env = _behind_env()
        pool = env.hands[1] + env.decks[1]
        kwargs = dict(sims=15, evaluator=_advantage_evaluator,
                      dirichlet_alpha=0.3, dirichlet_epsilon=0.25)
        random.seed(42)
        rng = np.random.RandomState(7)
        sequential = [
            run_single_determinized_tree(
                env, None, synthetic_db(), "cpu", list(pool),
                rng=rng, **kwargs)
            for _ in range(2)]
        random.seed(42)
        parallel = run_parallel_determinized_trees(
            env, None, synthetic_db(), "cpu",
            [list(pool), list(pool)],
            rng=np.random.RandomState(7), **kwargs)
        for (pi_s, v_s), (pi_p, v_p) in zip(sequential, parallel):
            np.testing.assert_allclose(pi_s, pi_p, atol=1e-6)
            self.assertAlmostEqual(v_s, v_p, places=6)


class TargetedPairingTest(unittest.TestCase):
    def test_rotation_main_fixed_alternating_sides(self):
        f = brain_mod.targeted_pair_indices
        self.assertEqual(f(1, 3), (0, 1, 0, True))
        self.assertEqual(f(2, 3), (1, 0, 0, False))
        self.assertEqual(f(3, 3), (0, 2, 1, True))
        self.assertEqual(f(4, 3), (2, 0, 1, False))
        self.assertEqual(f(5, 3), (0, 3, 2, True))
        self.assertEqual(f(7, 3), (0, 1, 0, True))  # 輪完回第一位
        with self.assertRaises(ValueError):
            f(1, 0)

    def test_train_signature_targeted_params(self):
        params = inspect.signature(
            brain_mod.train_offline_v2).parameters
        for name in ("targeted", "targeted_main_deck_ids",
                     "targeted_main_name", "progress_callback"):
            self.assertIn(name, params)
        self.assertFalse(params["targeted"].default)


if __name__ == "__main__":
    unittest.main(verbosity=2)
