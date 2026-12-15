"""Step55 測試：正反方零和獎勵 + 防過擬合。

覆蓋：勝+1/敗-1/和0、血量/場面 shaping、回合效率、
雙方對稱、和局終局、獎勵統計、weight decay/dropout、
驗證保留集/早停、對手多樣性、過擬合指標、UI/CLI 明示。
執行：python3 tests/test_step55.py（在 step55/ 目錄下）
"""
import contextlib
import inspect
import io
import os
import random
import sys
import types
import unittest
from unittest import mock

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

    def _adamw(*a, **k):
        return types.SimpleNamespace(
            param_groups=[{"lr": k.get("lr", 1e-3)}],
            zero_grad=lambda: None, step=lambda: None,
            state_dict=lambda: {})

    torch.optim = types.SimpleNamespace(AdamW=_adamw)
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    # 刻意不提供 __version__/set_num_threads：模擬 stub torch，
    # torch_parallel_ready 應判定不可平行並降級。
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

import module_4_brain as brain_mod  # noqa: E402
import parallel_training as pt  # noqa: E402
import league_training as league  # noqa: E402
import targeted_training as tt  # noqa: E402
import reward_system as rs  # noqa: E402
import anti_overfit as ao  # noqa: E402
from bench import synthetic_db  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _deck(db):
    cards = list(db.cards.values())
    return [cards[i % len(cards)] for i in range(40)]


def _uniform_evaluator(states):
    return (np.zeros((len(states), 160), dtype=np.float32),
            np.zeros((len(states),), dtype=np.float32))





class RewardSystemTest(unittest.TestCase):
    def test_outcome_win_loss_draw(self):
        self.assertEqual(rs.outcome_reward(0, 0), 1.0)
        self.assertEqual(rs.outcome_reward(0, 1), -1.0)
        self.assertEqual(rs.outcome_reward(1, 1), 1.0)
        self.assertEqual(rs.outcome_reward(-1, 0), -1.0)
        self.assertEqual(rs.outcome_reward(-1, 1), -1.0)
        self.assertEqual(rs.outcome_reward(None, 0), -1.0)

    def test_shaping_symmetric_and_capped(self):
        for hp, boards in (((20, 5), (10, 0)), ((3, 20), (0, 30)),
                           ((20, 20), (0, 0)), ((99, -50), (999, 0))):
            self.assertAlmostEqual(
                rs.state_shaping(hp, boards, 0),
                -rs.state_shaping(hp, boards, 1))
            self.assertLessEqual(
                abs(rs.state_shaping(hp, boards, 0)), 0.25)
        self.assertGreater(rs.hp_shaping((20, 0), 0), 0)
        self.assertLess(rs.hp_shaping((20, 0), 1), 0)
        self.assertAlmostEqual(rs.hp_shaping((20, 0), 0), 0.15)

    def test_turn_efficiency_fast_win_slow_loss(self):
        fast = rs.turn_efficiency(0, 0, 5)
        slow = rs.turn_efficiency(0, 0, 15)
        self.assertGreater(fast, slow)
        self.assertGreater(slow, 0)
        self.assertAlmostEqual(fast, -rs.turn_efficiency(0, 1, 5))
        self.assertLess(rs.turn_efficiency(0, 1, 5),
                        rs.turn_efficiency(0, 1, 15))
        self.assertLess(rs.turn_efficiency(-1, 0, 5), 0.0)
        self.assertEqual(rs.turn_efficiency(0, 0, 20), 0.0)
        self.assertLessEqual(abs(fast), 0.10)

    def test_breakdown_zero_sum_and_ordering(self):
        for winner, hp, boards, turn in (
                (0, (15, 0), (8, 0), 9), (1, (0, 12), (0, 5), 12),
                (-1, (10, 10), (3, 3), 26),
                (-1, (18, 2), (20, 0), 26)):
            both = rs.episode_rewards(winner, hp, boards, turn)
            if winner in (0, 1):  # 勝負零和；和局雙方各扣非零和
                self.assertAlmostEqual(
                    both["0"]["raw"] + both["1"]["raw"], 0.0)
            else:
                self.assertLess(both["0"]["raw"], 0)
                self.assertLess(both["1"]["raw"], 0)
        # 勝局最差 > 敗局最好 > 和局最好 > 和局最差
        # （和局 -1 等同敗局+拖延扣分，Nai 2026-12-15 定版）
        worst_win = rs.value_target(0, 0, -0.15, 25)
        best_draw = rs.value_target(-1, 0, 0.15, 25)
        worst_draw = rs.value_target(-1, 0, -0.15, 25)
        best_loss = rs.value_target(1, 0, 0.15, 25)
        self.assertGreater(worst_win, best_draw)
        self.assertLess(best_draw, best_loss)
        self.assertLess(worst_draw, best_loss)

    def test_value_target_symmetric(self):
        for winner in (0, 1):
            for shaping in (-0.15, 0.0, 0.07, 0.15):
                self.assertAlmostEqual(
                    rs.value_target(winner, 0, shaping, 10),
                    -rs.value_target(winner, 1, -shaping, 10))

    def test_reward_stats_and_format(self):
        stats = rs.empty_reward_stats()
        for winner, main_first in ((0, True), (0, False), (-1, True)):
            rs.update_reward_stats(stats, {
                "main_is_first": main_first, "turn": 10,
                "reward": rs.episode_rewards(
                    winner, (15, 0), (5, 0), 10)})
        summary = rs.reward_stats_summary(stats)
        self.assertEqual(summary["games"], 3)
        self.assertLess(summary["zero_sum_check"], 0.0)  # 含和局扣分
        self.assertEqual(summary["main"]["wins"], 1)
        self.assertEqual(summary["opponent"]["wins"], 1)
        self.assertEqual(summary["main"]["draws"], 1)
        text = rs.format_reward_summary(stats)
        self.assertIn("正方平均總獎勵", text)
        self.assertIn("反方平均總獎勵", text)
        self.assertIn("零和檢查", text)
        self.assertEqual(rs.format_reward_summary(None), "")
        # 舊結果無 reward 不捏造
        rs.update_reward_stats(stats, {"main_is_first": True})
        self.assertEqual(stats["games"], 3)


class SimulatorDrawTest(unittest.TestCase):
    def _env(self):
        db = synthetic_db()
        deck = _deck(db)
        return SVHeadlessEnv(deck, deck)

    def test_simultaneous_death_is_active_player_loss(self):
        # Step111E：雙方生命同時歸零不再判和局。官方 Q&A（阿拉加維／
        # 巴爾特紋章）：同時傷害由行動方先承受，行動方敗北。
        # 本例為手設狀態（無首次致死記錄），以後備規則行動方敗北：
        # step 開始時行動方為 player0，故 winner=1。
        # 舊名 test_simultaneous_death_is_draw 釘住錯誤的和局預期，已更正。
        env = self._env()
        env.hp = [0, 0]
        env.step(158)
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 1)

    def test_turn_cap_is_draw_not_second_player_win(self):
        env = self._env()
        env.turn = 61; env.hp = [10, 10]  # 線KI255 上限60
        env.step(158)
        self.assertTrue(env.done)
        self.assertEqual(env.winner, -1)

    def test_single_death_still_decisive(self):
        env = self._env()
        env.hp = [20, 0]
        env.step(158)
        self.assertEqual(env.winner, 0)


class AntiOverfitLogicTest(unittest.TestCase):
    def test_clamps_and_interval(self):
        self.assertEqual(ao.clamp_dropout(0.1), 0.1)
        self.assertEqual(ao.clamp_dropout(9), 0.5)
        self.assertEqual(ao.clamp_dropout("x"), 0.10)
        self.assertEqual(ao.clamp_weight_decay(1e-4), 1e-4)
        self.assertEqual(ao.clamp_weight_decay(-1), 0.0)
        self.assertEqual(ao.validation_interval(200), 25)
        self.assertEqual(ao.validation_interval(200, 10), 10)

    def test_holdout_indices(self):
        self.assertEqual(ao.holdout_opponent_indices(4), [])
        hold = ao.holdout_opponent_indices(41)
        self.assertEqual(len(hold), 8)
        self.assertEqual(len(set(hold)), 8)
        rotated = ao.holdout_opponent_indices(41, offset=200)
        self.assertNotEqual(hold, rotated)
        self.assertEqual(ao.holdout_opponent_indices(10), [0, 5])

    def test_early_stopper_patience_and_noise_band(self):
        stopper = ao.EarlyStopper(patience=3, min_delta=0.02)
        self.assertTrue(stopper.update(25, 0.60)["is_best"])
        self.assertFalse(stopper.update(50, 0.59)["should_stop"])
        self.assertEqual(stopper.bad_count, 0)  # 噪聲帶內
        stopper.update(75, 0.55)
        stopper.update(100, 0.54)
        decision = stopper.update(125, 0.53)
        self.assertTrue(decision["should_stop"])
        self.assertTrue(stopper.stopped)
        self.assertEqual(stopper.best_episode, 25)
        # 驗證失敗不計數
        stopper2 = ao.EarlyStopper(patience=1)
        stopper2.update(25, 0.5)
        self.assertFalse(stopper2.update(50, None)["should_stop"])

    def test_opponent_diversity(self):
        uniform = ao.opponent_diversity([10] * 10)
        self.assertAlmostEqual(uniform["effective_opponents"], 10.0)
        concentrated = ao.opponent_diversity([100] + [0] * 9)
        self.assertAlmostEqual(
            concentrated["effective_opponents"], 1.0)
        self.assertEqual(ao.opponent_diversity([])[
            "effective_opponents"], None)

    def test_overfit_indicators_risk(self):
        low = ao.overfit_indicators(
            0.55, {"last_winrate": 0.52, "best_winrate": 0.54},
            shaping_cap=0.20)
        self.assertEqual(low["risk"], "low")
        high = ao.overfit_indicators(
            0.90, {"last_winrate": 0.50, "best_winrate": 0.70,
                   "stopped": True})
        self.assertEqual(high["risk"], "high")
        self.assertAlmostEqual(high["generalization_gap"], 0.40)
        unknown = ao.overfit_indicators(0.5, {})
        self.assertEqual(unknown["risk"], "unknown")
        text = ao.format_anti_overfit_summary({
            "weight_decay": 0.0001, "dropout_rate": 0.1,
            "shaping_cap": 0.20, "val_games": 20,
            "holdout_opponents": ["a"] * 8,
            "validation": {"validations": 4, "best_winrate": 0.6,
                           "best_episode": 50, "last_winrate": 0.5,
                           "bad_count": 3, "patience": 3,
                           "stopped": True},
            "indicators": high,
            "diversity": ao.opponent_diversity([5] * 10)})
        self.assertIn("weight decay", text)
        self.assertIn("dropout", text)
        self.assertIn("已早停", text)
        self.assertIn("有效對手數", text)
        self.assertIn("過擬合風險指標", text)


class BrainWiringTest(unittest.TestCase):
    def test_dropout_no_state_dict_keys_change(self):
        # stub 下 ResBlock 有 dropout 屬性；真實 torch 下
        # Dropout 無參數，鍵名與舊版一致（獨立屬性設計）
        block = brain_mod.ResBlock(16, dropout_rate=0.1)
        self.assertTrue(hasattr(block, "dropout"))
        net = brain_mod.SVAlphaNetV2(dropout_rate=0.2)
        self.assertEqual(net.dropout_rate, 0.2)
        params = inspect.signature(
            brain_mod.train_offline_v2).parameters
        for name in ("weight_decay", "dropout_rate",
                     "early_stopping", "val_every", "val_games",
                     "early_stop_patience", "validation_fn"):
            self.assertIn(name, params)
        self.assertEqual(params["weight_decay"].default, 1e-4)
        self.assertEqual(params["dropout_rate"].default, 0.10)
        self.assertTrue(params["early_stopping"].default)

    def test_reward_shaping_symmetric_via_brain(self):
        db = synthetic_db()
        deck = _deck(db)
        env = SVHeadlessEnv(deck, deck)
        env.hp = [20, 5]
        self.assertAlmostEqual(
            brain_mod.reward_shaping(env, 0),
            -brain_mod.reward_shaping(env, 1))
        env.winner = 0
        both = brain_mod.episode_reward(env)
        self.assertAlmostEqual(
            both["0"]["raw"] + both["1"]["raw"], 0.0)


class TargetedFormatTest(unittest.TestCase):
    def test_format_includes_reward_and_anti_overfit(self):
        stats = rs.empty_reward_stats()
        rs.update_reward_stats(stats, {
            "main_is_first": True, "turn": 9,
            "reward": rs.episode_rewards(0, (15, 0), (5, 0), 9)})
        result = {
            "ok": True, "main_name": "主方", "episodes": 200,
            "opponent_count": 41,
            "comparison": {"before_winrate": 0.5,
                           "after_winrate": 0.55, "delta": 0.05,
                           "per_opponent": {}},
            "training_stats": {
                "winrate": 0.55, "wins": 110, "losses": 90,
                "draws": 0, "reward": stats,
                "anti_overfit": {
                    "weight_decay": 0.0001, "dropout_rate": 0.1,
                    "shaping_cap": 0.20, "val_games": 20,
                    "holdout_opponents": ["x"] * 8,
                    "validation": {"validations": 8,
                                   "best_winrate": 0.58,
                                   "best_episode": 150,
                                   "last_winrate": 0.56,
                                   "bad_count": 0, "patience": 3,
                                   "stopped": False},
                    "indicators": ao.overfit_indicators(
                        0.55, {"last_winrate": 0.56,
                               "best_winrate": 0.58}),
                    "diversity": ao.opponent_diversity([5] * 33)}},
            "warnings": []}
        text = tt.format_targeted_result(result)
        self.assertIn("獎勵統計（零和對稱", text)
        self.assertIn("正方平均總獎勵", text)
        self.assertIn("防過擬合", text)
        self.assertIn("驗證保留對手 8 套", text)
        self.assertIn("過擬合風險指標", text)

    def test_ui_and_cli_hints(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            cp = f.read()
        self.assertIn("REWARD_MECHANISM_HINT", cp)
        self.assertIn("ANTI_OVERFIT_HINT", cp)
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            main = f.read()
        for flag in ('"--weight-decay"', '"--dropout"',
                     '"--no-early-stopping"'):
            self.assertIn(flag, main)
        with open(os.path.join(SRC, "sv_ai_v2.spec"),
                  encoding="utf-8") as f:
            spec = f.read()
        self.assertIn('"reward_system"', spec)
        self.assertIn('"anti_overfit"', spec)


class EarlyStoppingIntegrationTest(unittest.TestCase):
    def test_validation_decline_stops_and_holdout_untrained(self):
        db = synthetic_db()
        deck = _deck(db)
        ids = list(db.cards)
        opponents = [(f"opp{i}", deck) for i in range(10)]
        validations = iter([0.60, 0.50, 0.49, 0.48, 0.47])

        def fake_tree(env, model, db_, device, hidden_pool, sims=32,
                      evaluator=None, fpu_reduction=None,
                      dirichlet_alpha=None, dirichlet_epsilon=None):
            pi = np.zeros(160, dtype=np.float32)
            pi[158] = 1.0
            return pi, 0.0

        stdout = io.StringIO()
        with mock.patch.object(
                brain_mod, "load_archetype_decks_named",
                return_value=(opponents, [])), \
                mock.patch.object(brain_mod, "load_user_deck",
                                  return_value=(None, [])), \
                mock.patch.object(brain_mod, "_load_weights",
                                  return_value=False), \
                mock.patch.object(
                    brain_mod, "MODEL_WEIGHTS_PATH",
                    os.path.join(ROOT, "tests",
                                 "nonexistent_step55.pt")), \
                mock.patch.object(brain_mod, "save_checkpoint",
                                  side_effect=lambda m, o, ep: None), \
                mock.patch.object(
                    brain_mod, "run_single_determinized_tree",
                    fake_tree), \
                contextlib.redirect_stdout(stdout):
            model = brain_mod.train_offline_v2(
                db, episodes=20, seed=7, eval_games=0,
                updates_per_episode=0, targeted=True,
                targeted_main_deck_ids=[ids[i % len(ids)]
                                        for i in range(40)],
                targeted_main_name="主方", val_every=2,
                early_stop_patience=3,
                validation_fn=lambda m, ep: next(validations))
        out = stdout.getvalue()
        stats = model._targeted_stats
        anti = model._anti_overfit_info
        # ep2 最佳、ep4/6/8 連續回落 -> ep8 早停，不跑滿 20
        self.assertTrue(anti["early_stopped"])
        self.assertEqual(anti["episodes_done"], 8)
        self.assertEqual(stats["episodes"], 8)
        self.assertIn("早停", out)
        self.assertIn("獎勵統計（零和對稱", out)
        self.assertIn("防過擬合", out)
        # 保留對手 2 套本輪不訓練（games=0），其餘有交手
        holdout = anti["holdout_opponents"]
        self.assertEqual(len(holdout), 2)
        for name in holdout:
            self.assertEqual(stats["per_opponent"][name]["games"], 0)
        self.assertEqual(stats["reward"]["games"], 8)
        self.assertAlmostEqual(
            stats["reward_summary"]["zero_sum_check"], 0.0, delta=0.5)
        self.assertEqual(anti["weight_decay"], 1e-4)
        self.assertEqual(anti["dropout_rate"], 0.10)
        self.assertEqual(anti["shaping_cap"], 0.35)


if __name__ == "__main__":
    unittest.main(verbosity=2)
