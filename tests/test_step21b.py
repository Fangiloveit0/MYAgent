"""Step 21 整合測試（Gemini 補審修正 B1-B3/S1-S5/A1/C1）。

執行：python3 tests/test_step21b.py（在 step21/ 目錄下，可獨立跑）
涵蓋：B2 兩階段退步檢定、S4 誤退出寬限、S1 adapt_sims 步數
門檻、S3+B1 退步還原優先、B3 雙增益、A1 mulligan 上限、
S2 bench stub 不寫設定/p95、C1 belief 逐職業 prior 正規化、
S5 get_top_prediction_label 持鎖。Linux 無 torch/PyQt6 等，
以 stub 模組替代（同 test_step18.py 模式）。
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

import bench as bench_mod  # noqa: E402
import module_4_brain as brain_mod  # noqa: E402
import train_eval as train_eval_mod  # noqa: E402
from bench import bench_recommendation, run_bench  # noqa: E402
from ismcts_config import adapt_sims  # noqa: E402
from module_1_database import stat_match_bonus  # noqa: E402
from module_3_belief_tracker import OpponentBeliefTracker  # noqa: E402
from module_4_brain import (  # noqa: E402
    handle_regression_weights, run_train_evaluation)
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, MatchPhase, match_resume_continuous)
from mulligan import advise_mulligan  # noqa: E402
from train_eval import (  # noqa: E402
    is_regression, merge_eval_results, needs_regression_extension,
    regression_decision)


def _res(games, wins, draws=0):
    losses = games - wins - draws
    return {"games": games, "wins": wins, "losses": losses,
            "draws": draws,
            "winrate": round((wins + 0.5 * draws) / games, 4)}


class TestB2TwoStageRegression(unittest.TestCase):
    def test_stage1_pass_at_45(self):
        self.assertEqual(regression_decision(_res(20, 9)), "pass")
        self.assertFalse(needs_regression_extension(_res(20, 9)))
        self.assertFalse(is_regression(_res(20, 9)))

    def test_stage1_below_45_extends_not_regression(self):
        # 20 局 40%：待加跑，不判退步
        self.assertEqual(regression_decision(_res(20, 8)), "extend")
        self.assertTrue(needs_regression_extension(_res(20, 8)))
        self.assertFalse(is_regression(_res(20, 8)))

    def test_final_below_43_is_regression(self):
        # Step 26C 校準：累計 120 局 <=51 勝（42.5% <43%）判退步
        self.assertTrue(is_regression(_res(120, 51)))
        self.assertEqual(regression_decision(_res(120, 51)),
                         "regression")
        self.assertFalse(needs_regression_extension(_res(120, 51)))
        # 100 局尚未達累計局數：待加跑，不判退步
        self.assertEqual(regression_decision(_res(100, 41)), "extend")

    def test_final_at_or_above_43_passes(self):
        # 累計 120 局 52 勝（43.3%）：雖低於第一階段門檻 45%，不判退步
        self.assertFalse(is_regression(_res(120, 52)))
        self.assertFalse(is_regression(_res(120, 54)))
        self.assertEqual(regression_decision(_res(120, 54)), "pass")

    def test_unknown_and_merge(self):
        self.assertEqual(regression_decision(None), "unknown")
        self.assertFalse(is_regression(None))
        self.assertFalse(needs_regression_extension(None))
        merged = merge_eval_results(_res(20, 8), _res(80, 33, draws=2))
        self.assertEqual(merged["games"], 100)
        self.assertEqual(merged["wins"], 41)
        self.assertEqual(merged["draws"], 2)
        self.assertAlmostEqual(merged["winrate"], 0.42)
        self.assertEqual(merge_eval_results(None, None)["games"], 0)
        self.assertIsNone(merge_eval_results()["winrate"])


class _FakeModel:
    def __init__(self, state=None, events=None, load_raises=False):
        self._state = state or {"w": "new"}
        self.events = events if events is not None else []
        self.load_raises = load_raises

    def eval(self):
        return self

    def to(self, device):
        return self

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state):
        self.events.append(("load", dict(state)))
        if self.load_raises:
            raise RuntimeError("load boom")
        self._state = dict(state)


class TestB2RunTrainEvaluationExtension(unittest.TestCase):
    """run_train_evaluation 串接加跑（無 torch，假模型/evaluator）。"""

    def _run(self, extra_wins):
        calls = []
        # Step 26C：加跑局數依實際請求（累計 120-20=100）
        results = [_res(20, 8), None, _res(20, 15)]

        def fake_eval(decks, pa, pb, games=20, seed=None, **kw):
            calls.append(games)
            if len(calls) == 2:
                return _res(games, extra_wins)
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
                with open(weights + ".prev.pt", "w") as f:
                    f.write("old-weights")
                with open(weights + ".checkpoint.pt", "w") as f:
                    f.write("ckpt")
                model = _FakeModel({"w": "new"})
                record = run_train_evaluation(
                    db=None, decks=[[]], model=model, device="cpu",
                    old_state={"w": "old"}, eval_games=20, seed=7,
                    weights_path=weights)
                with open(weights) as f:
                    weights_content = f.read()
                ckpt_exists = os.path.exists(
                    weights + ".checkpoint.pt")
            return calls, record, model, weights_content, ckpt_exists
        finally:
            (train_eval_mod.evaluate_policies,
             train_eval_mod.append_train_eval,
             brain_mod.SVAlphaNetV2,
             brain_mod.make_torch_evaluator) = orig

    def test_extends_to_120_and_regression_restores(self):
        # Step 26C：第一階段 8/20=40% 加跑 100 局勝 33
        # -> 總 41/120<43% 退步
        calls, record, model, content, ckpt = self._run(extra_wins=33)
        self.assertEqual(calls, [20, 100, 20])  # vs_old, 加跑, vs_random
        self.assertEqual(record["vs_old"]["games"], 120)
        self.assertEqual(record["vs_old_stage1"]["games"], 20)
        self.assertTrue(record["regression"])
        self.assertEqual(record["regression_decision"], "regression")
        # S3+B1: 正式權重檔與記憶體模型皆還原舊權重
        self.assertEqual(content, "old-weights")
        self.assertEqual(model._state, {"w": "old"})
        self.assertTrue(record["restored_file"])
        self.assertTrue(record["restored_model"])
        self.assertFalse(ckpt)

    def test_extends_to_120_and_passes_keeps_new(self):
        # Step 26C：加跑 100 局勝 45 -> 總 53/120>=43%：通過，不還原
        calls, record, model, content, ckpt = self._run(extra_wins=45)
        self.assertEqual(calls, [20, 100, 20])
        self.assertFalse(record["regression"])
        self.assertEqual(record["regression_decision"], "pass")
        self.assertEqual(content, "new-weights")
        self.assertEqual(model._state, {"w": "new"})
        self.assertTrue(ckpt)


class TestS3B1RegressionRestorePriority(unittest.TestCase):
    def _setup_files(self, tmp, backup=True, ckpt=True):
        weights = os.path.join(tmp, "model.pt")
        with open(weights, "w") as f:
            f.write("new-weights")
        if backup:
            with open(weights + ".prev.pt", "w") as f:
                f.write("old-weights")
        if ckpt:
            with open(weights + ".checkpoint.pt", "w") as f:
                f.write("ckpt")
        return weights

    def test_candidate_failure_does_not_skip_restore(self):
        events = []

        def save_fn(state, path):
            events.append(("save", path))
            if path.endswith(".candidate.pt"):
                raise OSError("disk full")

        with tempfile.TemporaryDirectory() as tmp:
            weights = self._setup_files(tmp)
            model = _FakeModel({"w": "new"}, events=events)
            out = handle_regression_weights(
                model, old_state={"w": "old"}, weights_path=weights,
                save_fn=save_fn)
            with open(weights) as f:
                self.assertEqual(f.read(), "old-weights")
            self.assertFalse(os.path.exists(
                weights + ".checkpoint.pt"))
        self.assertTrue(out["restored_file"])
        self.assertTrue(out["restored_model"])
        self.assertIsNone(out["candidate"])
        self.assertTrue(out["errors"])
        self.assertEqual(model._state, {"w": "old"})
        # 還原（load）發生在 candidate 存檔嘗試之前
        kinds = [e[0] for e in events]
        self.assertLess(kinds.index("load"), kinds.index("save"))

    def test_candidate_gets_new_state_not_old(self):
        saved = {}

        def save_fn(state, path):
            saved[path] = dict(state)

        with tempfile.TemporaryDirectory() as tmp:
            weights = self._setup_files(tmp)
            model = _FakeModel({"w": "new"})
            out = handle_regression_weights(
                model, old_state={"w": "old"}, weights_path=weights,
                save_fn=save_fn)
        self.assertEqual(saved[out["candidate"]], {"w": "new"})
        self.assertEqual(model._state, {"w": "old"})

    def test_missing_backup_writes_old_state(self):
        saved = {}

        def save_fn(state, path):
            saved[path] = dict(state)

        with tempfile.TemporaryDirectory() as tmp:
            weights = self._setup_files(tmp, backup=False)
            model = _FakeModel({"w": "new"})
            out = handle_regression_weights(
                model, old_state={"w": "old"}, weights_path=weights,
                save_fn=save_fn)
        self.assertTrue(out["restored_file"])
        self.assertEqual(saved[weights], {"w": "old"})

    def test_load_failure_does_not_skip_file_and_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = self._setup_files(tmp)
            model = _FakeModel({"w": "new"}, load_raises=True)
            out = handle_regression_weights(
                model, old_state={"w": "old"}, weights_path=weights,
                save_fn=lambda state, path: None)
            with open(weights) as f:
                self.assertEqual(f.read(), "old-weights")
        self.assertTrue(out["restored_file"])
        self.assertFalse(out["restored_model"])
        self.assertIsNotNone(out["candidate"])


class _FakeBelief:
    def __init__(self):
        self.reset_calls = []
        self.observed = []

    def reset_for_new_match(self, class_id="unknown"):
        self.reset_calls.append(class_id)

    def record_opponent_card(self, cid):
        self.observed.append(cid)

    def observe_opponent_board(self, ids):
        self.observed.extend(ids)
        return list(ids)


def _enter_obs(now, my_hp=15, opp_hp=18, pp=5, hand=("a", "b")):
    return {"in_match": True, "now": now, "my_hp": my_hp,
            "opp_hp": opp_hp, "my_max_pp": pp, "is_my_turn": True,
            "hand_ids": list(hand), "opp_board_ids": ["x"]}


class TestS4ResumeGrace(unittest.TestCase):
    def test_pure_helper(self):
        prev = {"my_hp": 15, "opp_hp": 18, "my_max_pp": 5}
        self.assertTrue(match_resume_continuous(
            prev, {"my_hp": 13, "opp_hp": 18, "my_max_pp": 6}, 9.9))
        self.assertFalse(match_resume_continuous(
            prev, {"my_hp": 15, "opp_hp": 18, "my_max_pp": 5}, 10.0))
        # 新局：血量跳回 20、PP 回退
        self.assertFalse(match_resume_continuous(
            prev, {"my_hp": 20, "opp_hp": 20, "my_max_pp": 1}, 3))
        # 缺欄位保守不續接
        self.assertFalse(match_resume_continuous(
            prev, {"my_hp": 15, "my_max_pp": 5}, 3))
        self.assertFalse(match_resume_continuous(None, prev, 3))

    def _started_fsm(self):
        belief = _FakeBelief()
        fsm = MatchLifecycleTracker(belief)
        fsm.update(_enter_obs(0))
        fsm.update(_enter_obs(1, hand=("b",)))  # a 離手 -> seen
        self.assertEqual(fsm.seen_self_cards, ["a"])
        return belief, fsm

    def test_resume_within_grace_keeps_belief_and_seen(self):
        belief, fsm = self._started_fsm()
        match_id, resets = fsm.match_id, len(belief.reset_calls)
        fsm.update({"in_match": False, "now": 100})
        self.assertEqual(fsm.phase, MatchPhase.IDLE)
        # 5 秒後重入，血量小降、PP 相同：續接不重置
        fsm.update(_enter_obs(105, my_hp=13, hand=("b", "c")))
        self.assertEqual(fsm.match_id, match_id)
        self.assertEqual(len(belief.reset_calls), resets)
        self.assertEqual(fsm.seen_self_cards, ["a"])

    def test_reenter_after_grace_resets(self):
        belief, fsm = self._started_fsm()
        match_id = fsm.match_id
        fsm.update({"in_match": False, "now": 100})
        fsm.update(_enter_obs(111))  # 11 秒 > 寬限
        self.assertEqual(fsm.match_id, match_id + 1)
        self.assertEqual(fsm.seen_self_cards, [])

    def test_repeated_exit_ticks_do_not_extend_grace(self):
        belief, fsm = self._started_fsm()
        match_id = fsm.match_id
        fsm.update({"in_match": False, "now": 100})
        fsm.update({"in_match": False, "now": 109})
        fsm.update(_enter_obs(111))  # 距首次退出 11 秒
        self.assertEqual(fsm.match_id, match_id + 1)

    def test_discontinuous_reenter_resets_within_grace(self):
        belief, fsm = self._started_fsm()
        match_id = fsm.match_id
        fsm.update({"in_match": False, "now": 100})
        # 寬限內但血量/PP 是新局數值：重置
        fsm.update(_enter_obs(103, my_hp=20, opp_hp=20, pp=1,
                              hand=("c", "d")))
        self.assertEqual(fsm.match_id, match_id + 1)
        self.assertEqual(fsm.seen_self_cards, [])


class TestS1AdaptSimsSteps(unittest.TestCase):
    def test_up_requires_at_least_4_steps(self):
        self.assertEqual(adapt_sims(20, 300, 1000, planned_steps=1), 20)
        self.assertEqual(adapt_sims(20, 300, 1000, planned_steps=3), 20)
        self.assertGreater(
            adapt_sims(20, 300, 1000, planned_steps=4), 20)
        self.assertGreater(
            adapt_sims(20, 300, 1000, planned_steps=7), 20)
        # 步數未知不上調
        self.assertEqual(adapt_sims(20, 300, 1000), 20)

    def test_down_is_immediate_regardless_of_steps(self):
        self.assertLess(adapt_sims(20, 2000, 1000, planned_steps=1), 20)
        self.assertLess(adapt_sims(20, 2000, 1000), 20)
        self.assertEqual(adapt_sims(20, 800, 1000, planned_steps=7), 20)


class TestB3StatMatchBonus(unittest.TestCase):
    def setUp(self):
        self.card = {"id": "c", "cost": 2, "atk": 2, "hp": 3}

    def test_double_buff(self):
        self.assertEqual(stat_match_bonus(self.card, 4, 5), -1.0)
        self.assertEqual(stat_match_bonus(self.card, 3, 4), -1.0)

    def test_low_atk_high_hp_neutral(self):
        self.assertEqual(stat_match_bonus(self.card, 1, 5), 0.0)
        self.assertEqual(stat_match_bonus(self.card, 0, 4), 0.0)

    def test_existing_branches_unchanged(self):
        self.assertEqual(stat_match_bonus(self.card, 2, 3), -6.0)
        self.assertEqual(stat_match_bonus(self.card, 2, 1), -3.0)
        self.assertEqual(stat_match_bonus(self.card, 5, 3), -2.0)
        self.assertEqual(stat_match_bonus(self.card, 5, 2), -1.5)
        self.assertEqual(stat_match_bonus(self.card, 1, 1), 4.0)
        self.assertEqual(stat_match_bonus(self.card, None, None), 0.0)


def _mcard(cid, cost, **kw):
    card = {"id": cid, "name": f"卡{cid}", "class_id": 5,
            "cost": cost, "atk": cost, "hp": cost,
            "type": "follower", "target": "none",
            "keywords": [], "effects": {}}
    card.update(kw)
    return card


def _mdeck(specs, filler_low=0, filler_cost=5):
    """specs=[(cid,cost,count)]；補 filler 至 40 張。"""
    deck = []
    for cid, cost, count in specs:
        deck.extend(_mcard(cid, cost) for _ in range(count))
    i = 0
    while len(deck) < 40:
        cost = 2 if i < filler_low else filler_cost
        deck.append(_mcard(f"filler{i}", cost))
        i += 1
    return deck


class TestA1MulliganCaps(unittest.TestCase):
    def test_kept_low_cap_3(self):
        hand = [_mcard("a", 1), _mcard("b", 2), _mcard("c", 2),
                _mcard("d", 2)]
        deck = _mdeck([("a", 1, 3), ("b", 2, 3), ("c", 2, 3),
                       ("d", 2, 3), ("e", 7, 3)])
        advice = advise_mulligan(hand, deck, is_second=False)
        self.assertEqual(sorted(advice["keep"]), [0, 1, 2])
        self.assertIn(3, advice["replace"])

    def test_three_cost_cap_2(self):
        # 高曲線牌組（低費占比 0）3 費視同低費，但至多保留 2 張
        hand = [_mcard("a", 3), _mcard("b", 3), _mcard("c", 3),
                _mcard("d", 3)]
        deck = _mdeck([("a", 3, 3), ("b", 3, 3), ("c", 3, 3),
                       ("d", 3, 3), ("e", 7, 3)], filler_cost=6)
        advice = advise_mulligan(hand, deck, is_second=False)
        self.assertEqual(sorted(advice["keep"]), [0, 1])

    def test_engine_counts_toward_kept_key(self):
        # 低費引擎保留後計 kept_key，稀有核心不再額外保留
        hand = [_mcard("a", 1),
                _mcard("eng", 2, effects={"draw": 1}),
                _mcard("rare", 4), _mcard("f", 6)]
        deck = _mdeck([("a", 1, 3), ("eng", 2, 3), ("rare", 4, 1),
                       ("f", 6, 3), ("g", 7, 3)], filler_low=9)
        advice = advise_mulligan(hand, deck, is_second=False)
        self.assertEqual(sorted(advice["keep"]), [0, 1])
        self.assertIn(2, advice["replace"])

    def test_second_engine_not_kept(self):
        hand = [_mcard("a", 1), _mcard("b", 2),
                _mcard("e1", 4, effects={"draw": 2}),
                _mcard("e2", 5, effects={"ramp": 1})]
        deck = _mdeck([("a", 1, 3), ("b", 2, 3), ("e1", 4, 3),
                       ("e2", 5, 3), ("f", 7, 3)], filler_low=9)
        # Step 28B: 後攻亦 4 張，is_second 明確傳入
        advice = advise_mulligan(hand, deck, is_second=True)
        self.assertEqual(sorted(advice["keep"]), [0, 1, 2])
        self.assertIn(3, advice["replace"])

    def test_duplicate_three_not_rescued(self):
        # kept_low<2 也不救回重複 3 費
        hand = [_mcard("x", 3), _mcard("x", 3),
                _mcard("a", 7), _mcard("b", 8)]
        deck = _mdeck([("x", 3, 3), ("a", 7, 3), ("b", 8, 3)],
                      filler_low=12)
        advice = advise_mulligan(hand, deck)
        self.assertEqual(advice["keep"], [0])
        self.assertIn(1, advice["replace"])

    def test_duplicate_three_engine_not_rescued(self):
        hand = [_mcard("e", 3, effects={"draw": 1}),
                _mcard("e", 3, effects={"draw": 1}),
                _mcard("a", 7), _mcard("b", 8)]
        deck = _mdeck([("e", 3, 3), ("a", 7, 3), ("b", 8, 3)],
                      filler_low=12)
        advice = advise_mulligan(hand, deck)
        self.assertEqual(advice["keep"], [0])

    def test_engine_priority_within_low_cap(self):
        # 同費用引擎先佔低費名額，普通 2 費被上限擠掉
        hand = [_mcard("a", 2), _mcard("b", 2), _mcard("c", 2),
                _mcard("eng", 2, effects={"draw": 1})]
        deck = _mdeck([("a", 2, 3), ("b", 2, 3), ("c", 2, 3),
                       ("eng", 2, 3), ("d", 7, 3)])
        advice = advise_mulligan(hand, deck, is_second=False)
        self.assertEqual(sorted(advice["keep"]), [0, 1, 3])
        self.assertIn(2, advice["replace"])


class TestS2BenchStubAndP95(unittest.TestCase):
    def test_recommendation_uses_p95(self):
        real = {"median_ms": 100.0, "p95_ms": 2000.0}
        rec = bench_recommendation(real, {"p95_ms": 50.0}, 20, 1000)
        self.assertEqual(rec["source"], "bench-real")
        self.assertEqual(rec["measured_ms"], 2000.0)
        # 以 p95=2000 推薦約 9；若用中位數 100 會上調至 30
        self.assertEqual(rec["recommended_sims"], 9)
        self.assertTrue(rec["write_allowed"])

    def test_stub_recommendation_not_writable(self):
        rec = bench_recommendation(
            None, {"median_ms": 100.0, "p95_ms": 2000.0}, 20, 1000)
        self.assertEqual(rec["source"], "bench-stub")
        self.assertEqual(rec["measured_ms"], 2000.0)
        self.assertFalse(rec["write_allowed"])

    def test_run_bench_stub_does_not_write_config(self):
        orig = bench_mod.bench_real_model
        bench_mod.bench_real_model = lambda iters=5, sims=20: None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "ismcts_config.json")
                result = run_bench(iters=1, sims=20, write_config=True,
                                   config_path=path)
                self.assertFalse(os.path.exists(path))
        finally:
            bench_mod.bench_real_model = orig
        self.assertFalse(result["config_written"])
        self.assertEqual(result["source"], "bench-stub")
        self.assertIn("recommended_sims", result)


def _belief(all_archetypes, active="unknown"):
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = types.SimpleNamespace(
        cards={}, deck_cards=lambda class_id=None: [])
    belief.all_archetypes = all_archetypes
    belief.active_class_id = active
    belief.exposed_cards = Counter()
    belief.known_hand_tokens = []
    belief._prev_board_counter = Counter()
    belief._lock = threading.RLock()
    return belief


def _arch(name, prior):
    # arch 無 class_id 欄位（同 sanitize_archetypes 產出）
    return {"name": name, "prior": prior, "deck_ids": ["x"] * 40}


class TestC1BeliefPerClassPrior(unittest.TestCase):
    def test_unknown_classes_equal_weight(self):
        # 職業1 單構築 prior .9；職業2 兩構築各 .9（總和 1.8）。
        # 逐職業正規化後兩職業各佔 50%，非全域正規化的各 1/3。
        belief = _belief({
            "1": [_arch("A", 0.9)],
            "2": [_arch("B", 0.9), _arch("C", 0.9)],
        })
        posts = {a["name"]: p for a, p in belief.get_posteriors()}
        self.assertAlmostEqual(posts["A"], 0.5)
        self.assertAlmostEqual(posts["B"], 0.25)
        self.assertAlmostEqual(posts["C"], 0.25)

    def test_unknown_prior_sums_ignored(self):
        belief = _belief({
            "1": [_arch("A", 0.65), _arch("B", 0.35)],
            "2": [_arch("C", 0.2)],
            "3": [_arch("D", 0.5), _arch("E", 0.5), _arch("F", 0.5)],
        })
        posts = {a["name"]: p for a, p in belief.get_posteriors()}
        self.assertAlmostEqual(posts["A"] + posts["B"], 1 / 3)
        self.assertAlmostEqual(posts["C"], 1 / 3)
        self.assertAlmostEqual(
            posts["D"] + posts["E"] + posts["F"], 1 / 3)
        # 職業內依 prior 占比
        self.assertAlmostEqual(posts["A"], 0.65 / 3)

    def test_known_class_unchanged(self):
        belief = _belief({
            "1": [_arch("A", 0.65), _arch("B", 0.35)],
            "2": [_arch("C", 0.9)],
        }, active="1")
        posts = {a["name"]: p for a, p in belief.get_posteriors()}
        self.assertAlmostEqual(posts["A"], 0.65)
        self.assertAlmostEqual(posts["B"], 0.35)


class TestS5TopLabelLock(unittest.TestCase):
    def test_label_content(self):
        belief = _belief({"1": [_arch("A", 0.9)],
                          "2": [_arch("B", 0.9), _arch("C", 0.9)]})
        label = belief.get_top_prediction_label()
        self.assertIn("A", label)
        self.assertIn("prior 50.0%", label)

    def test_label_blocks_on_lock(self):
        belief = _belief({"1": [_arch("A", 1.0)]})
        result = []
        belief._lock.acquire()
        try:
            worker = threading.Thread(
                target=lambda: result.append(
                    belief.get_top_prediction_label()))
            worker.start()
            worker.join(timeout=0.3)
            self.assertTrue(worker.is_alive(),
                            "label 未持鎖，應被鎖阻塞")
        finally:
            belief._lock.release()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertIn("A", result[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
