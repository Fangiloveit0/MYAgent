"""Step 26C 測試：訓練課程（curriculum）與評估門檻校準。

涵蓋：課程前段均勻/後段使用者牌組 x3 加權的精確佔比、
對手覆蓋與先後手平衡、參數正規化與停用/無使用者牌組
退回均勻、--resume 進度語意（本次 episodes 分段、前段
索引連續）、評估配對與課程後段一致且加跑延續排程、
兩階段檢定新門檻（30 局 45% -> 累計 120 局 43%）與
二項分布操作特性數字（誤殺/攔截/期望局數）、
run_train_evaluation 串接課程配對與記錄、CLI 參數。
執行：python3 tests/test_step26c.py（在 step26/ 目錄下）
stub 模式同 test_step21b。
"""
import contextlib
import os
import sys
import tempfile
import threading
import types
import unittest
from collections import Counter

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.cvtColor = lambda img, code: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        def __init__(self, bits):
            self.bits = tuple(bits)

        def __sub__(self, other):
            return sum(a != b for a, b in zip(self.bits, other.bits))

        def __str__(self):
            value = 0
            for b in self.bits:
                value = (value << 1) | int(b)
            return format(value, "016x")

    imagehash.phash = lambda img, hash_size=8: FakeHash([0] * 64)
    imagehash.hex_to_hash = lambda text: FakeHash([0] * 64)
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(
            WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0),
    )
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore = qt_core
    pyqt6.QtGui = qt_gui
    pyqt6.QtWidgets = qt_widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)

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

import inspect  # noqa: E402
import random  # noqa: E402
from collections import Counter  # noqa: E402

import module_4_brain as brain_mod  # noqa: E402
import train_eval as train_eval_mod  # noqa: E402
from curriculum import (  # noqa: E402
    curriculum_front_episodes, curriculum_pair_indices,
    curriculum_phase, curriculum_summary, eval_pair_indices,
    normalize_curriculum, uniform_pair_indices,
    weighted_pair_indices)
from module_4_brain import deck_pair_indices, run_train_evaluation  # noqa: E402
from train_eval import (  # noqa: E402
    REGRESSION_FINAL_GAMES, REGRESSION_FINAL_WINRATE,
    REGRESSION_STAGE1_GAMES, REGRESSION_WINRATE, evaluate_policies,
    is_regression, needs_regression_extension, regression_decision,
    regression_test_operating_characteristics)

NUM_DECKS = 14  # 使用者牌組 + 13 套主流構築


def _res(games, wins, draws=0):
    return {"games": games, "wins": wins,
            "losses": games - wins - draws, "draws": draws,
            "winrate": round((wins + 0.5 * draws) / games, 4)}


class TestCurriculumSchedule(unittest.TestCase):
    def test_front_uniform_back_weighted_proportions(self):
        # 1000 episodes：前 600 均勻、後 400 使用者 x3
        summary = curriculum_summary(1000, NUM_DECKS)
        self.assertEqual(summary["front_episodes"], 600)
        self.assertEqual(summary["back_episodes"], 400)
        # 後段槽位佔比 3/16、含使用者對局 37.5%、全程 23.6%
        self.assertAlmostEqual(
            summary["back_user_slot_fraction"], 3 / 16, places=4)
        self.assertAlmostEqual(
            summary["back_user_pair_fraction"], 0.375, places=4)
        self.assertAlmostEqual(
            summary["user_pair_fraction"], 0.236, places=3)
        # 前段均勻：每套槽位約 1/14，含使用者對局約 14.3%
        front = [curriculum_pair_indices(ep, 1000, NUM_DECKS)
                 for ep in range(1, 601)]
        slots = Counter(x for p in front for x in p)
        for i in range(NUM_DECKS):
            self.assertAlmostEqual(slots[i] / 1200, 1 / 14, delta=0.01)
        self.assertAlmostEqual(
            sum(0 in p for p in front) / 600, 2 / 14, delta=0.01)
        # 後段每套主流槽位 1/16（精確，400 局為完整週期倍數）
        back = [curriculum_pair_indices(ep, 1000, NUM_DECKS)
                for ep in range(601, 1001)]
        slots = Counter(x for p in back for x in p)
        self.assertEqual(slots[0], 150)
        for i in range(1, NUM_DECKS):
            self.assertEqual(slots[i], 50)

    def test_back_opponent_coverage_and_first_balance(self):
        back = [weighted_pair_indices(t, NUM_DECKS)
                for t in range(400)]
        self.assertTrue(all(a != b for a, b in back))
        user_pairs = [p for p in back if 0 in p]
        opponents = Counter(b if a == 0 else a for a, b in user_pairs)
        # 對手覆蓋全部 13 套主流且分布接近均勻
        self.assertEqual(set(opponents), set(range(1, NUM_DECKS)))
        self.assertLessEqual(
            max(opponents.values()) - min(opponents.values()), 2)
        # 使用者牌組先手約半數
        self.assertEqual(sum(a == 0 for a, _ in user_pairs),
                         len(user_pairs) // 2)

    def test_phase_boundary_and_split(self):
        self.assertEqual(curriculum_front_episodes(1000, 0.6), 600)
        self.assertEqual(curriculum_phase(600, 1000), "front")
        self.assertEqual(curriculum_phase(601, 1000), "back")
        self.assertEqual(curriculum_phase(1, 1000, split=0.0), "back")
        self.assertEqual(
            curriculum_phase(1000, 1000, split=1.0), "front")
        self.assertEqual(
            curriculum_phase(999, 1000, enabled=False), "front")
        # split=0 全程加權、split=1 全程均勻
        self.assertAlmostEqual(
            curriculum_summary(400, NUM_DECKS, split=0.0)
            ["back_user_pair_fraction"], 0.375, places=4)
        self.assertEqual(
            curriculum_summary(400, NUM_DECKS, split=1.0)
            ["back_episodes"], 0)

    def test_weight_parameter(self):
        # 權重 x5：槽位佔比 5/18；x1 等同均勻輪替
        pairs = [weighted_pair_indices(t, NUM_DECKS, weight=5.0)
                 for t in range(900)]
        slots = Counter(x for p in pairs for x in p)
        self.assertAlmostEqual(slots[0] / 1800, 5 / 18, delta=0.01)
        self.assertTrue(all(a != b for a, b in pairs))
        for t in range(50):
            self.assertEqual(
                weighted_pair_indices(t, NUM_DECKS, weight=1.0),
                uniform_pair_indices(t + 1, NUM_DECKS))
        # 超大權重夾至槽位佔比 <=50%，不出現自打
        pairs = [weighted_pair_indices(t, NUM_DECKS, weight=99.0)
                 for t in range(200)]
        self.assertTrue(all(a != b for a, b in pairs))
        slots = Counter(x for p in pairs for x in p)
        self.assertLessEqual(slots[0] / 400, 0.5)

    def test_disabled_and_no_user_deck_fall_back_uniform(self):
        for ep in (1, 500, 999):
            self.assertEqual(
                curriculum_pair_indices(ep, 1000, NUM_DECKS,
                                        enabled=False),
                deck_pair_indices(ep, NUM_DECKS))
            self.assertEqual(
                curriculum_pair_indices(ep, 1000, NUM_DECKS,
                                        user_index=None),
                deck_pair_indices(ep, NUM_DECKS))
        # deck_pair_indices 相容介面 = uniform_pair_indices
        for ep in range(1, 100):
            self.assertEqual(deck_pair_indices(ep, 8),
                             uniform_pair_indices(ep, 8))

    def test_normalize_clamps_invalid(self):
        self.assertEqual(normalize_curriculum(),
                         {"enabled": True, "split": 0.6,
                          "user_deck_weight": 3.0})
        cfg = normalize_curriculum(False, split=2.0, weight=0.5)
        self.assertEqual(cfg, {"enabled": False, "split": 1.0,
                               "user_deck_weight": 1.0})
        cfg = normalize_curriculum(True, split=float("nan"),
                                   weight=float("inf"))
        self.assertEqual(cfg["split"], 0.6)
        self.assertEqual(cfg["user_deck_weight"], 3.0)
        cfg = normalize_curriculum(True, split="bad", weight=None)
        self.assertEqual(cfg["split"], 0.6)

    def test_resume_semantics(self):
        # --resume：進度以本次 episodes 分段（每次重跑課程），
        # 前段輪替索引以累計 episode 連續不重演
        start = 500  # checkpoint 已完成
        front_pair = curriculum_pair_indices(
            1, 1000, NUM_DECKS, base_episode=start + 1)
        self.assertEqual(front_pair,
                         uniform_pair_indices(start + 1, NUM_DECKS))
        # 後段序號自後段起點計，與是否續訓無關
        back_pair = curriculum_pair_indices(
            601, 1000, NUM_DECKS, base_episode=start + 601)
        self.assertEqual(back_pair,
                         weighted_pair_indices(0, NUM_DECKS))
        # train_offline_v2 簽名：課程預設啟用、eval 預設 30
        params = inspect.signature(
            brain_mod.train_offline_v2).parameters
        self.assertTrue(params["curriculum"].default)
        self.assertEqual(params["curriculum_split"].default, 0.6)
        self.assertEqual(params["user_deck_weight"].default, 3.0)
        self.assertEqual(params["eval_games"].default, 30)
        self.assertIn("resume", params)


class TestEvalPairingConsistentWithCurriculum(unittest.TestCase):
    def test_eval_schedule_is_back_phase_schedule(self):
        for g in range(120):
            self.assertEqual(
                eval_pair_indices(g, NUM_DECKS),
                weighted_pair_indices(g, NUM_DECKS))
        pairs = [eval_pair_indices(g, NUM_DECKS) for g in range(120)]
        # 120 局含使用者牌組約 37%、對手覆蓋全部主流
        user_pairs = [p for p in pairs if 0 in p]
        self.assertAlmostEqual(len(user_pairs) / 120, 0.375,
                               delta=0.02)
        self.assertEqual(
            {b if a == 0 else a for a, b in user_pairs},
            set(range(1, NUM_DECKS)))
        # 停用/無使用者/權重1 -> None（沿用舊版輪替）
        self.assertIsNone(eval_pair_indices(0, NUM_DECKS,
                                            enabled=False))
        self.assertIsNone(eval_pair_indices(0, NUM_DECKS,
                                            user_index=None))
        self.assertIsNone(eval_pair_indices(0, NUM_DECKS, weight=1.0))

    def test_evaluate_policies_uses_curriculum_pairs(self):
        # 以假 env 記錄配對：decks 以可辨識物件代替，
        # policy 立即結束回合，max_steps 截斷記和局
        seen = []
        orig_env = train_eval_mod.SVHeadlessEnv

        class FakeEnv:
            def __init__(self, deck_first, deck_second):
                seen.append((deck_first[0], deck_second[0]))
                self.done = True
                self.winner = 0
                self.active = 0

            def get_legal_mask(self):
                return [1] * 160

            def step(self, action):
                return True

        decks = [[i] for i in range(NUM_DECKS)]
        train_eval_mod.SVHeadlessEnv = FakeEnv
        try:
            res = evaluate_policies(
                decks, lambda e, p: 158, lambda e, p: 158,
                games=30, seed=1, user_deck_index=0)
            # pair_offset 延續排程（加跑不重演第一階段配對）
            evaluate_policies(
                decks, lambda e, p: 158, lambda e, p: 158,
                games=90, seed=2, user_deck_index=0, pair_offset=30)
        finally:
            train_eval_mod.SVHeadlessEnv = orig_env
        self.assertEqual(res["games"], 30)
        # 還原 (policy_a 牌組, policy_b 牌組)：a 先手時
        # (first, second)=(a, b)，a 後手時交換
        restored = []
        for g, (first, second) in enumerate(seen):
            restored.append((first, second) if g % 2 == 0
                            else (second, first))
        # 注意第二段 g 自 0 計先後手，與排程序號 30+g 同奇偶
        expected = [eval_pair_indices(g, NUM_DECKS)
                    for g in range(120)]
        self.assertEqual(restored, expected)

    def test_evaluate_policies_legacy_rotation_without_user(self):
        seen = []
        orig_env = train_eval_mod.SVHeadlessEnv

        class FakeEnv:
            def __init__(self, deck_first, deck_second):
                seen.append((deck_first[0], deck_second[0]))
                self.done = True
                self.winner = 0
                self.active = 0

            def step(self, action):
                return True

        decks = [[i] for i in range(4)]
        train_eval_mod.SVHeadlessEnv = FakeEnv
        try:
            evaluate_policies(decks, lambda e, p: 158,
                              lambda e, p: 158, games=4, seed=1)
        finally:
            train_eval_mod.SVHeadlessEnv = orig_env
        # 舊版：a 牌組 g%4、b 牌組 (g+1)%4，先後手交替
        self.assertEqual(seen, [(0, 1), (2, 1), (2, 3), (0, 3)])


class TestRegressionCalibration(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(REGRESSION_STAGE1_GAMES, 30)
        self.assertEqual(REGRESSION_WINRATE, 0.45)
        self.assertEqual(REGRESSION_FINAL_GAMES, 120)
        self.assertEqual(REGRESSION_FINAL_WINRATE, 0.43)

    def test_decision_boundaries(self):
        # 第一階段 30 局：14 勝（46.7%）通過、13 勝（43.3%）加跑
        self.assertEqual(regression_decision(_res(30, 14)), "pass")
        self.assertEqual(regression_decision(_res(30, 13)), "extend")
        self.assertTrue(needs_regression_extension(_res(30, 13)))
        self.assertFalse(is_regression(_res(30, 13)))
        # 累計 120 局：51 勝（42.5%）判退步、52 勝（43.3%）通過
        self.assertEqual(
            regression_decision(_res(120, 51)), "regression")
        self.assertTrue(is_regression(_res(120, 51)))
        self.assertEqual(regression_decision(_res(120, 52)), "pass")
        self.assertFalse(needs_regression_extension(_res(120, 51)))
        self.assertEqual(regression_decision(None), "unknown")

    def test_operating_characteristics_numbers(self):
        # 與 train_eval 檔頭表一致（精確二項，容差 0.2pp）
        cases = [
            # p, 判退步%, 期望局數
            (0.55, 0.3, 42.2), (0.50, 4.2, 56.3),
            (0.45, 23.8, 75.2), (0.40, 59.4, 94.3),
            (0.35, 85.5, 108.6), (0.30, 95.9, 116.4),
        ]
        for p, reg_pct, exp_games in cases:
            oc = regression_test_operating_characteristics(p)
            self.assertAlmostEqual(
                oc["regression_prob"] * 100, reg_pct, delta=0.2,
                msg=f"p={p}")
            self.assertAlmostEqual(
                oc["expected_games"], exp_games, delta=0.2,
                msg=f"p={p}")

    def test_new_scheme_beats_old_on_catch_rate(self):
        # 舊制 20 局 45% -> 100 局 42%（同函式重算對照）
        for p in (0.40, 0.35, 0.30):
            old = regression_test_operating_characteristics(
                p, stage1_games=20, final_games=100,
                final_winrate=0.42)
            new = regression_test_operating_characteristics(p)
            self.assertGreater(new["regression_prob"],
                               old["regression_prob"] + 0.07)
        # 誤殺（p=0.5）仍控制在 5% 內，舊制約 2.8%
        old = regression_test_operating_characteristics(
            0.5, stage1_games=20, final_games=100,
            final_winrate=0.42)
        new = regression_test_operating_characteristics(0.5)
        self.assertAlmostEqual(old["regression_prob"], 0.028,
                               delta=0.002)
        self.assertLess(new["regression_prob"], 0.05)
        # 攔截率單調：p 越低越容易判退步
        probs = [regression_test_operating_characteristics(p)
                 ["regression_prob"]
                 for p in (0.55, 0.5, 0.45, 0.4, 0.35, 0.3)]
        self.assertEqual(probs, sorted(probs))


class _FakeModel:
    def __init__(self, state=None):
        self._state = state or {"w": "new"}

    def eval(self):
        return self

    def to(self, device):
        return self

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state):
        self._state = dict(state)


class TestRunTrainEvaluationCurriculum(unittest.TestCase):
    def test_extension_offset_and_record(self):
        calls = []
        results = [_res(30, 13), None, _res(30, 25)]

        def fake_eval(decks, pa, pb, games=30, seed=None, **kw):
            calls.append((games, kw))
            if len(calls) == 2:
                return _res(games, 40)  # 總 53/120 通過
            return results[len(calls) - 1]

        orig = (train_eval_mod.evaluate_policies,
                train_eval_mod.append_train_eval,
                brain_mod.SVAlphaNetV2,
                brain_mod.make_torch_evaluator)
        train_eval_mod.evaluate_policies = fake_eval
        train_eval_mod.append_train_eval = lambda record: None
        brain_mod.SVAlphaNetV2 = lambda: _FakeModel({"w": "old"})
        brain_mod.make_torch_evaluator = \
            lambda model, device: (lambda states: (None, None))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                weights = os.path.join(tmp, "model.pt")
                with open(weights, "w") as f:
                    f.write("new-weights")
                curr = curriculum_summary(1000, NUM_DECKS)
                record = run_train_evaluation(
                    db=None, decks=[[]] * NUM_DECKS,
                    model=_FakeModel(), device="cpu",
                    old_state={"w": "old"}, seed=7,
                    weights_path=weights, user_deck_index=0,
                    curriculum=curr)
        finally:
            (train_eval_mod.evaluate_policies,
             train_eval_mod.append_train_eval,
             brain_mod.SVAlphaNetV2,
             brain_mod.make_torch_evaluator) = orig
        # 第一階段 30 -> 加跑 90 至累計 120 -> vs_random 30
        self.assertEqual([c[0] for c in calls], [30, 90, 30])
        # 課程配對參數傳入每段評估；加跑 pair_offset=30 延續
        for _, kw in calls:
            self.assertEqual(kw["user_deck_index"], 0)
            self.assertTrue(kw["curriculum_enabled"])
            self.assertEqual(kw["user_deck_weight"], 3.0)
        self.assertEqual(calls[1][1]["pair_offset"], 30)
        self.assertEqual(record["vs_old"]["games"], 120)
        self.assertEqual(record["regression_decision"], "pass")
        self.assertEqual(record["curriculum"]["front_episodes"], 600)
        self.assertEqual(record["user_deck_index"], 0)
        self.assertEqual(record["eval_games"], 30)


class TestCliArgs(unittest.TestCase):
    def test_main_train_args(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"--curriculum"', src)
        self.assertIn("BooleanOptionalAction", src)
        self.assertIn('"--curriculum-split"', src)
        self.assertIn('"--user-deck-weight"', src)
        self.assertIn('"--eval-games", type=int, default=30', src)
        self.assertIn("curriculum=args.curriculum", src)
        self.assertIn("user_deck_weight=args.user_deck_weight", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
