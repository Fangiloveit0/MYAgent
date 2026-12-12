"""Step37A 測試：訓練評估新 vs 隨機 0勝30敗根因修正。

根因：MCTS _DeterminizedTree.request_leaf 的 path 記錄到達
節點後的 sim.active，結束回合後 active 翻轉，使 end-turn
子節點 Q 成為對手視角、父節點卻直接取最大——落後時 end Q
為正（對手領先）被誤判最佳，訓練 pi 教模型落後就跳過回合，
貪婪評估對隨機一旦落後永遠 pass，0勝30敗。修正為 path
記錄 mover（採取動作的玩家），節點 Q 恆為父玩家視角。

另覆蓋 evaluate_policies 勝負方向（強策略勝、pass 策略
0 勝）與 Step37A 診斷欄位 a_actions/a_end_turns/a_illegal。
執行：python3 tests/test_step37a.py（在 step37/ 目錄下）
"""
import contextlib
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

from bench import synthetic_db  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_4_brain import _DeterminizedTree  # noqa: E402
from train_eval import (  # noqa: E402
    evaluate_policies, make_random_policy, merge_eval_results)


def _card(cid, cost=2, atk=3, hp=3):
    return {"id": cid, "name": f"卡{cid}", "class_id": 5,
            "cost": cost, "atk": atk, "hp": hp,
            "type": "follower", "target": "none",
            "keywords": [], "effects": {}}


def _deck():
    return [_card(f"c{i}", cost=1 + i % 4) for i in range(40)]


def _advantage_evaluator(states):
    """均勻 logits；value = active 視角優勢（血差+場面）。"""
    logits = np.zeros((len(states), 160), dtype=np.float32)
    values = []
    for g, hm, mb, ob in states:
        values.append(np.tanh((g[1] - g[2]) * 2.0
                              + (mb.sum() - ob.sum()) * 0.05
                              + hm.sum() * 0.01))
    return logits, np.array(values, dtype=np.float32)


def _run_tree(env, sims=160):
    tree = _DeterminizedTree(
        env, synthetic_db(),
        env.hands[1 - env.active] + env.decks[1 - env.active],
        sims=sims)
    while not tree.done:
        state = tree.request_leaf()
        if state is None:
            break
        logits, values = _advantage_evaluator([state])
        tree.apply_leaf(logits[0], float(values[0]))
    return tree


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


def _ahead_env():
    random.seed(3)
    env = SVHeadlessEnv(_deck(), _deck())
    env.turn, env.active = 6, 0
    env.hp = [20, 8]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.boards[0] = [Follower(_card("a1", atk=4, hp=4)),
                     Follower(_card("a2", atk=3, hp=3))]
    for f in env.boards[0]:
        f.can_attack = True
        f.can_face = True
    env.boards[1] = []
    env.hands[0] = [_card("h1", cost=3, atk=4, hp=4)]
    return env


class TestMctsEndTurnPerspective(unittest.TestCase):
    def test_behind_position_end_turn_not_preferred(self):
        # 舊版：pi158=0.97、end Q=+0.986、root_val=+0.93（反轉）
        tree = _run_tree(_behind_env())
        pi, root_val = tree.result()
        stats = tree.root_action_stats()
        self.assertLess(root_val, 0.0)
        self.assertLess(stats[158][1], 0.0)  # end Q 為自己視角
        meaningful = [pi[a] for a in range(160)
                      if a != 158 and pi[a] > 0]
        self.assertLess(float(pi[158]), max(meaningful))

    def test_ahead_position_root_value_positive(self):
        tree = _run_tree(_ahead_env())
        pi, root_val = tree.result()
        self.assertGreater(root_val, 0.5)
        meaningful = [pi[a] for a in range(160)
                      if a != 158 and pi[a] > 0]
        self.assertLess(float(pi[158]), max(meaningful))

    def test_lethal_attack_q_is_plus_one(self):
        env = _ahead_env()
        env.hp = [20, 3]  # 4 攻從者打臉即斬殺（action 127）
        tree = _run_tree(env)
        stats = tree.root_action_stats()
        self.assertIn(127, stats)
        self.assertGreater(stats[127][1], 0.9)


def _strong_policy(env, player):
    mask = env.get_legal_mask()
    legal = [i for i in range(160) if mask[i] > 0]
    face = [a for a in legal if 127 <= a <= 156 and (a - 127) % 6 == 0]
    if face:
        return face[0]
    plays = [a for a in legal if a < 117]
    if plays:
        return plays[0]
    attacks = [a for a in legal if 127 <= a <= 156]
    return attacks[0] if attacks else 158


class TestEvaluatePoliciesDirection(unittest.TestCase):
    def test_strong_beats_random_and_pass_loses_all(self):
        deck = _deck()
        strong = evaluate_policies(
            [deck], _strong_policy,
            make_random_policy(random.Random(1)), games=20, seed=7)
        self.assertGreater(strong["wins"], strong["losses"])
        self.assertEqual(strong["a_illegal"], 0)
        self.assertLess(strong["a_end_turns"], strong["a_actions"])

        passed = evaluate_policies(
            [deck], lambda e, p: 158,
            make_random_policy(random.Random(1)), games=10, seed=7)
        self.assertEqual(passed["wins"], 0)
        self.assertEqual(passed["a_end_turns"], passed["a_actions"])
        self.assertGreater(passed["a_actions"], 0)

    def test_illegal_policy_counted(self):
        res = evaluate_policies(
            [_deck()], lambda e, p: 999,
            make_random_policy(random.Random(1)), games=2, seed=1,
            max_steps=50)
        self.assertGreater(res["a_illegal"], 0)

    def test_merge_sums_diagnostics(self):
        merged = merge_eval_results(
            {"wins": 1, "losses": 1, "draws": 0, "a_actions": 10,
             "a_end_turns": 3, "a_illegal": 1},
            {"wins": 2, "losses": 0, "draws": 0, "a_actions": 5,
             "a_end_turns": 2, "a_illegal": 0})
        self.assertEqual(
            (merged["a_actions"], merged["a_end_turns"],
             merged["a_illegal"]), (15, 5, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
