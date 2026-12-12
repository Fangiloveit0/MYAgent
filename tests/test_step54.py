"""Step54 測試：針對性訓練對手同步變強 + league 快照池。

覆蓋：league 分配比例/配對平衡、快照池錨點與淘汰、
歷史局凍結對手決策與樣本過濾（單程序/worker）、
最新局雙方樣本都訓練、targeted 統計分源、UI/CLI 明示。
執行：python3 tests/test_step54.py（在 step54/ 目錄下）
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
from bench import synthetic_db  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _deck(db):
    cards = list(db.cards.values())
    return [cards[i % len(cards)] for i in range(40)]


def _uniform_evaluator(states):
    return (np.zeros((len(states), 160), dtype=np.float32),
            np.zeros((len(states),), dtype=np.float32))



class LeaguePoolTest(unittest.TestCase):
    def test_half_current_balanced_per_pair(self):
        pool = league.LeaguePool(league_size=8, current_ratio=0.5)
        pool.add("初始權重", 0, {"w": np.array([1.0])})
        sources = [pool.assign(ep)["source"] for ep in range(1, 41)]
        self.assertEqual(sources.count("current"), 20)
        self.assertEqual(sources.count("league"), 20)
        # 每位對手先/後攻兩局（ep 奇偶）恰一最新一歷史
        for pair in range(20):
            self.assertEqual(
                sorted(sources[pair * 2:pair * 2 + 2]),
                ["current", "league"])
        self.assertEqual(pool.counts, {"current": 20, "league": 20})

    def test_ratio_extremes_and_clamp(self):
        self.assertTrue(all(
            league.is_current_episode(ep, 1.0) for ep in range(1, 10)))
        self.assertFalse(any(
            league.is_current_episode(ep, 0.0) for ep in range(1, 10)))
        self.assertEqual(league.clamp_current_ratio(2), 1.0)
        self.assertEqual(league.clamp_current_ratio(-1), 0.0)
        self.assertEqual(league.clamp_current_ratio("x"), 0.5)
        # ratio=0.25 長期比例精確
        hits = sum(league.is_current_episode(ep, 0.25)
                   for ep in range(1, 101))
        self.assertEqual(hits, 25)

    def test_anchor_kept_and_oldest_non_anchor_evicted(self):
        pool = league.LeaguePool(league_size=3)
        for label, ep in (("初始權重", 0), ("ep25", 25),
                          ("ep50", 50), ("ep75", 75), ("ep100", 100)):
            self.assertTrue(pool.add(label, ep, {"w": np.array([ep])}))
        self.assertEqual(pool.labels, ["初始權重", "ep75", "ep100"])
        self.assertFalse(pool.add("ep100", 100, {}))  # 重複不存
        summary = pool.summary()
        self.assertEqual(summary["pool_size"], 3)
        self.assertNotIn("state_dict", str(summary))

    def test_snapshot_is_copy_and_rotation(self):
        pool = league.LeaguePool(league_size=8, current_ratio=0.0)
        src = {"w": np.array([1.0])}
        pool.add("a", 0, src)
        pool.add("b", 10, {"w": np.array([2.0])})
        src["w"][0] = 99.0
        labels = [pool.assign(ep)["label"] for ep in range(1, 5)]
        self.assertEqual(labels, ["a", "b", "a", "b"])
        first = pool.assign(5)
        self.assertEqual(first["state_dict"]["w"].tolist(), [1.0])

    def test_disabled_or_empty_always_current(self):
        pool = league.LeaguePool(enabled=False)
        self.assertFalse(pool.add("初始權重", 0, {}))
        self.assertEqual(pool.assign(1)["source"], "current")
        empty = league.LeaguePool()
        self.assertEqual(empty.assign(1)["source"], "current")

    def test_snapshot_interval(self):
        self.assertEqual(league.snapshot_interval(200, 8), 25)
        self.assertEqual(league.snapshot_interval(200, 8, 10), 10)
        self.assertEqual(league.snapshot_interval(4, 8), 1)
        self.assertEqual(league.snapshot_interval(0, 8), 1)

    def test_format_summary_honest(self):
        text = league.format_league_summary({
            "enabled": True, "current_ratio": 0.5,
            "current_games": 100, "league_games": 100,
            "snapshots": [{"label": "初始權重"}],
            "samples_skipped_opponent": 1234})
        self.assertIn("反方同步變強", text)
        self.assertIn("50%", text)
        self.assertIn("歷史快照 100 局", text)
        self.assertIn("避免學回舊策略", text)
        self.assertEqual(league.format_league_summary(None), "")
        self.assertIn("已停用", league.format_league_summary(
            {"enabled": False}))


class LeagueStatsTest(unittest.TestCase):
    def test_update_targeted_stats_splits_sources(self):
        stats = pt.empty_targeted_stats(["oppA"], "主方")
        results = [
            {"episode": 1, "opp_name": "oppA", "main_is_first": True,
             "winner": 0, "opponent_source": "league",
             "samples_trained": 10, "samples_skipped_opponent": 9},
            {"episode": 2, "opp_name": "oppA", "main_is_first": False,
             "winner": 0, "opponent_source": "current",
             "samples_trained": 19, "samples_skipped_opponent": 0},
        ]
        for r in results:
            pt.update_targeted_stats(stats, r)
        lg = stats["league"]
        self.assertEqual((lg["league_games"], lg["league_wins"]), (1, 1))
        self.assertEqual(
            (lg["current_games"], lg["current_losses"]), (1, 1))
        self.assertEqual(lg["samples_trained"], 29)
        self.assertEqual(lg["samples_skipped_opponent"], 9)

    def test_old_stats_without_league_still_updates(self):
        stats = {"episodes": 0, "wins": 0, "losses": 0, "draws": 0,
                 "winrate": None,
                 "per_opponent": {"oppA": {
                     "games": 0, "wins": 0, "losses": 0,
                     "draws": 0, "winrate": None}}}
        pt.update_targeted_stats(stats, {
            "opp_name": "oppA", "main_is_first": True, "winner": 0})
        self.assertEqual(stats["wins"], 1)


class WorkerLeagueTest(unittest.TestCase):
    def _run_task(self, source):
        db = synthetic_db()
        deck = _deck(db)
        calls = {"main": 0, "opponent": 0}

        def main_eval(states):
            calls["main"] += 1
            return _uniform_evaluator(states)

        def opp_eval(states):
            calls["opponent"] += 1
            return _uniform_evaluator(states)

        context = {"cards": db.cards, "decks": [deck, deck],
                   "sims": 2, "dirichlet_alpha": 0.0,
                   "dirichlet_epsilon": 0.0, "fpu_reduction": 0.2,
                   "temp_moves": 30, "tau_init": 1.0, "tau_final": 0.1,
                   "evaluator": main_eval,
                   "opponent_evaluator": opp_eval}
        pt.init_worker(context)
        task = {"episode": 1, "i0": 0, "i1": 1, "opp_idx": 0,
                "opp_name": "opp", "main_is_first": True,
                "seed": 999, "state_dict": {},
                "opponent_source": source,
                "opponent_label": "初始權重",
                "opponent_state_dict": {}}
        return pt.collect_episode_task(task), calls

    def test_league_game_opponent_frozen_and_samples_filtered(self):
        result, calls = self._run_task("league")
        self.assertEqual(pt.validate_episode_result(result), [])
        self.assertGreater(calls["opponent"], 0)  # 對手用凍結快照
        self.assertGreater(calls["main"], 0)
        self.assertGreater(result["samples_skipped_opponent"], 0)
        self.assertEqual(result["samples_trained"], result["steps"])
        self.assertEqual(result["opponent_source"], "league")

    def test_current_game_both_sides_train(self):
        result, calls = self._run_task("current")
        self.assertEqual(calls["opponent"], 0)
        self.assertEqual(result["samples_skipped_opponent"], 0)
        league_result, _ = self._run_task("league")
        # 同 seed/同 evaluator 行為：最新局樣本含雙方，較歷史局多
        self.assertGreater(result["steps"], league_result["steps"])
        self.assertEqual(
            result["steps"],
            league_result["steps"]
            + league_result["samples_skipped_opponent"])


class BrainTargetedLeagueTest(unittest.TestCase):
    def _run_train(self, episodes=4, **extra):
        db = synthetic_db()
        deck = _deck(db)
        progress, checkpoints = [], []

        def fake_tree(env, model, db_, device, hidden_pool, sims=32,
                      evaluator=None, fpu_reduction=None,
                      dirichlet_alpha=None, dirichlet_epsilon=None):
            pi = np.zeros(160, dtype=np.float32)
            pi[158] = 1.0
            return pi, 0.0

        ids = list(db.cards)
        kwargs = dict(
            episodes=episodes, seed=7, eval_games=0,
            updates_per_episode=0, checkpoint_every=1,
            progress_callback=progress.append, targeted=True,
            targeted_main_deck_ids=[ids[i % len(ids)]
                                    for i in range(40)],
            targeted_main_name="主方")
        kwargs.update(extra)
        stdout = io.StringIO()
        with mock.patch.object(
                brain_mod, "load_archetype_decks_named",
                return_value=([("oppA", deck), ("oppB", deck)], [])), \
                mock.patch.object(brain_mod, "load_user_deck",
                                  return_value=(None, [])), \
                mock.patch.object(brain_mod, "load_training_decks",
                                  return_value=([], [])), \
                mock.patch.object(brain_mod, "_load_weights",
                                  return_value=False), \
                mock.patch.object(
                    brain_mod, "MODEL_WEIGHTS_PATH",
                    os.path.join(ROOT, "tests",
                                 "nonexistent_step54.pt")), \
                mock.patch.object(
                    brain_mod, "save_checkpoint",
                    side_effect=lambda m, o, ep: checkpoints.append(ep)), \
                mock.patch.object(
                    brain_mod, "run_single_determinized_tree", fake_tree), \
                contextlib.redirect_stdout(stdout):
            model = brain_mod.train_offline_v2(db, **kwargs)
        return model, stdout.getvalue()

    def test_signature_defaults(self):
        params = inspect.signature(
            brain_mod.train_offline_v2).parameters
        self.assertTrue(params["opponent_league"].default)
        self.assertEqual(params["league_size"].default, 8)
        self.assertEqual(params["league_current_ratio"].default, 0.5)

    def test_targeted_league_half_and_half(self):
        model, out = self._run_train(episodes=4)
        stats = model._targeted_stats
        lg = stats["league"]
        self.assertTrue(lg["enabled"])
        self.assertEqual(lg["current_games"], 2)
        self.assertEqual(lg["league_games"], 2)
        self.assertGreater(lg["samples_skipped_opponent"], 0)
        self.assertEqual(model._league_info["pool_size"],
                         lg["pool_size"])
        self.assertIn("反方同步變強", out)
        self.assertIn("league 歷史快照池", out)
        # 每位對手統計不受 league 影響（各 2 局）
        for name in ("oppA", "oppB"):
            self.assertEqual(stats["per_opponent"][name]["games"], 2)

    def test_snapshots_added_during_training(self):
        model, out = self._run_train(
            episodes=6, league_snapshot_every=2)
        labels = [s["label"]
                  for s in model._league_info["snapshots"]]
        self.assertEqual(labels, ["初始權重", "ep2", "ep4"])
        self.assertIn("league 快照池新增 ep2", out)

    def test_league_disabled_pure_current(self):
        model, out = self._run_train(
            episodes=4, opponent_league=False)
        lg = model._targeted_stats["league"]
        self.assertFalse(lg["enabled"])
        self.assertEqual(lg["current_games"], 4)
        self.assertEqual(lg["league_games"], 0)
        self.assertEqual(lg["samples_skipped_opponent"], 0)
        self.assertIn("league 快照池已停用", out)


class TargetedResultFormatTest(unittest.TestCase):
    def test_format_shows_mechanism_and_relative_note(self):
        result = {
            "ok": True, "main_name": "主方", "episodes": 200,
            "opponent_count": 41,
            "comparison": {"before_winrate": 0.5,
                           "after_winrate": 0.52, "delta": 0.02,
                           "per_opponent": {}},
            "training_stats": {
                "winrate": 0.5, "wins": 100, "losses": 100,
                "draws": 0,
                "league": {"enabled": True, "current_ratio": 0.5,
                           "current_games": 100, "league_games": 100,
                           "snapshots": [{"label": "初始權重"}],
                           "samples_skipped_opponent": 500}},
            "warnings": []}
        text = tt.format_targeted_result(result)
        self.assertIn("反方同步變強", text)
        self.assertIn("league 歷史快照池", text)
        self.assertIn("持平不代表沒進步", text)

    def test_run_targeted_passes_league_flag(self):
        seen = {}

        def fake_train(main_ids, main_name, episodes, cb,
                       workers=0, opponent_league=True):
            seen["opponent_league"] = opponent_league
            return {"ok": True, "winrate": 0.5, "league": {
                "enabled": opponent_league}}

        def fake_eval(main_ids, db, entries):
            return {"winrate": 0.5, "games": 2, "wins": 1,
                    "losses": 1, "draws": 0, "per_opponent": {},
                    "warnings": []}

        db = synthetic_db()
        deck_ids = [c["id"] for c in _deck(db)]
        with mock.patch.object(
                tt, "opponent_entries",
                return_value=([{"name": "oppA", "archetype": "oppA",
                                "slug": "a", "deck_ids": deck_ids,
                                "weight": 1.0}], [])):
            result = tt.run_targeted_training(
                deck_ids, main_name="主方", db=db, episodes=10,
                train_fn=fake_train, evaluate_fn=fake_eval,
                base_dir="/tmp", opponent_league=False)
        self.assertTrue(result["ok"])
        self.assertFalse(seen["opponent_league"])
        self.assertFalse(result["opponent_league"])


class UiCliWiringTest(unittest.TestCase):
    def test_ui_hint_and_cli_flag_and_spec(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            ui = f.read()
        self.assertIn("TARGETED_MECHANISM_HINT", ui)
        self.assertIn("反方會同步變強", ui)
        self.assertIn("league 歷史", ui)
        with open(os.path.join(SRC, "main.py"), encoding="utf-8") as f:
            main_src = f.read()
        self.assertIn('"--no-opponent-league"', main_src)
        self.assertIn("opponent_league=not args.no_opponent_league",
                      main_src)
        with open(os.path.join(SRC, "sv_ai_v2.spec"),
                  encoding="utf-8") as f:
            self.assertIn('"league_training"', f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
