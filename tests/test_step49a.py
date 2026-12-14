"""Step49A 測試：平行訓練（parallel_training + train workers）。

覆蓋：resolve_worker_count 夾值/自動偵測（保留 1 核、
上限 8）、episodes/sec 量測工具誠實標示、worker 樣本
格式與單程序一致（同 seed 對照）、targeted 平行彙總
統計、multiprocessing spawn smoke、失敗明示降級單程序、
train_offline_v2 workers=0/1/預設與舊路徑等價、無真實
torch 時 workers>1 降級、main --workers/freeze_support
與 spec hiddenimports。
執行：python3 tests/test_step49a.py（在 step49/ 目錄下）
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
from bench import synthetic_db  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _deck(db):
    cards = list(db.cards.values())
    return [cards[i % len(cards)] for i in range(40)]


def _uniform_evaluator(states):
    return (np.zeros((len(states), 160), dtype=np.float32),
            np.zeros((len(states),), dtype=np.float32))


class ResolveWorkerCountTest(unittest.TestCase):
    def test_single_process_values(self):
        for workers in (None, 0, 1):
            self.assertEqual(pt.resolve_worker_count(workers, 8), 1)

    def test_auto_detect_reserves_one_core(self):
        self.assertEqual(pt.resolve_worker_count(-1, 8), 7)
        self.assertEqual(pt.resolve_worker_count(-1, 4), 3)
        self.assertEqual(pt.resolve_worker_count(-1, 2), 1)
        self.assertEqual(pt.resolve_worker_count(-1, 1), 1)

    def test_upper_clamp_max_workers(self):
        self.assertEqual(pt.resolve_worker_count(-1, 64), pt.MAX_WORKERS)
        self.assertEqual(pt.resolve_worker_count(100, 64), pt.MAX_WORKERS)
        self.assertEqual(pt.resolve_worker_count(8, 16), 8)

    def test_explicit_clamped_by_cpu(self):
        self.assertEqual(pt.resolve_worker_count(4, 8), 4)
        self.assertEqual(pt.resolve_worker_count(8, 8), 7)
        self.assertEqual(pt.resolve_worker_count(2, 2), 1)

    def test_invalid_values_fall_back_single(self):
        for workers in (-2, "x", object()):
            self.assertEqual(pt.resolve_worker_count(workers, 8), 1)

    def test_detailed_flags(self):
        auto = pt.resolve_worker_count_detailed(-1, 64)
        self.assertTrue(auto["auto"])
        self.assertTrue(auto["clamped"])
        self.assertEqual(auto["effective"], pt.MAX_WORKERS)
        self.assertEqual(auto["reserved_cores"], 1)
        explicit = pt.resolve_worker_count_detailed(4, 8)
        self.assertFalse(explicit["auto"])
        self.assertFalse(explicit["clamped"])


class ThroughputTest(unittest.TestCase):
    def test_episodes_per_second(self):
        self.assertAlmostEqual(pt.episodes_per_second(100, 50.0), 2.0)
        self.assertEqual(pt.episodes_per_second(100, 0), 0.0)
        self.assertEqual(pt.episodes_per_second(0, 10), 0.0)

    def test_format_honest_speedup_only_with_baseline(self):
        plain = pt.format_throughput(100, 50.0, workers=4)
        self.assertIn("2.000 episodes/sec", plain)
        self.assertIn("workers=4", plain)
        self.assertNotIn("加速比", plain)
        with_base = pt.format_throughput(
            100, 50.0, workers=4, baseline_eps_per_sec=0.5)
        self.assertIn("量測加速比 x4.00", with_base)
        self.assertIn("非保證", with_base)

    def test_measure_throughput_fake_clock(self):
        ticks = iter([10.0, 12.5])
        result = pt.measure_throughput(
            lambda n: n, 10, workers=2, clock=lambda: next(ticks))
        self.assertEqual(result["episodes"], 10)
        self.assertAlmostEqual(result["elapsed_sec"], 2.5)
        self.assertAlmostEqual(result["episodes_per_sec"], 4.0)
        self.assertEqual(result["workers"], 2)

    def test_plan_episode_rounds(self):
        self.assertEqual(pt.plan_episode_rounds(5, 2),
                         [[1, 2], [3, 4], [5]])
        self.assertEqual(pt.plan_episode_rounds(3, 1),
                         [[1], [2], [3]])
        self.assertEqual(pt.plan_episode_rounds(0, 4), [])


class EpisodeResultFormatTest(unittest.TestCase):
    def _sample(self):
        state = (np.zeros(32, np.float32), np.zeros((9, 24), np.float32),
                 np.zeros((5, 24), np.float32),
                 np.zeros((5, 24), np.float32))
        pi = np.zeros(160, np.float32)
        pi[158] = 1.0
        return state, pi, 0.5

    def test_validate_good_and_bad(self):
        good = {"episode": 1, "winner": 0, "steps": 1,
                "samples": [self._sample()]}
        self.assertEqual(pt.validate_episode_result(good), [])
        bad_state = (np.zeros(17, np.float32),) + self._sample()[0][1:]
        bad = {"episode": 1, "winner": 0, "steps": 2,
               "samples": [(bad_state, np.zeros(10), 2.0)]}
        problems = pt.validate_episode_result(bad)
        self.assertGreaterEqual(len(problems), 3)

    def test_snapshot_state_dict_numpy_copy(self):
        class FakeTensor:
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.array([1.0, 2.0], dtype=np.float32)

        snap = pt.snapshot_state_dict(
            {"a": FakeTensor(), "b": np.array([3], dtype=np.int64)})
        self.assertEqual(snap["a"].tolist(), [1.0, 2.0])
        snap["b"][0] = 99  # 複本，不污染來源
        self.assertEqual(pt.snapshot_state_dict(
            {"b": np.array([3])})["b"].tolist(), [3])


class TargetedAggregationTest(unittest.TestCase):
    def test_out_of_order_results_same_stats(self):
        # ep1 oppA 主先勝、ep2 oppA 主後敗、ep3 oppB 主先和、
        # ep4 oppB 主後勝；完成順序打亂彙總須一致。
        results = [
            {"episode": 3, "opp_name": "oppB",
             "main_is_first": True, "winner": -1},
            {"episode": 1, "opp_name": "oppA",
             "main_is_first": True, "winner": 0},
            {"episode": 4, "opp_name": "oppB",
             "main_is_first": False, "winner": 1},
            {"episode": 2, "opp_name": "oppA",
             "main_is_first": False, "winner": 0},
        ]
        stats = pt.aggregate_targeted_stats(
            results, ["oppA", "oppB"], "主方")
        self.assertEqual(stats["episodes"], 4)
        self.assertEqual(
            (stats["wins"], stats["losses"], stats["draws"]), (2, 1, 1))
        self.assertEqual(stats["winrate"], 0.625)
        self.assertEqual(stats["per_opponent"]["oppA"]["games"], 2)
        self.assertEqual(stats["per_opponent"]["oppA"]["winrate"], 0.5)
        self.assertEqual(stats["per_opponent"]["oppB"]["winrate"], 0.75)


class WorkerTaskEquivalenceTest(unittest.TestCase):
    def test_collect_episode_task_matches_single_loop(self):
        db = synthetic_db()
        deck = _deck(db)
        context = {"cards": db.cards, "decks": [deck, deck],
                   "sims": 4, "dirichlet_alpha": 0.3,
                   "dirichlet_epsilon": 0.25, "fpu_reduction": 0.2,
                   "temp_moves": 30, "tau_init": 1.0, "tau_final": 0.1,
                   "evaluator": _uniform_evaluator}
        pt.init_worker(context)
        task = {"episode": 1, "i0": 0, "i1": 1, "opp_idx": 0,
                "opp_name": "opp", "main_is_first": True,
                "seed": 12345, "state_dict": {}}
        result = pt.collect_episode_task(task)
        self.assertEqual(pt.validate_episode_result(result), [])
        self.assertGreater(result["steps"], 0)

        # 單程序參考迴圈（與 train_offline_v2 相同語意/seed）
        random.seed(12345)
        np.random.seed(12345 % (2 ** 32))
        env = SVHeadlessEnv(deck, deck)
        traj = []
        while not env.done:
            hidden_pool = env.hands[1 - env.active] + env.decks[1 - env.active]
            pi, _ = brain_mod.run_single_determinized_tree(
                env, None, db, "cpu", hidden_pool, sims=4,
                evaluator=_uniform_evaluator, fpu_reduction=0.2,
                dirichlet_alpha=0.3, dirichlet_epsilon=0.25)
            traj.append((env.encode_structured_state(db), pi,
                         env.active,
                         brain_mod.reward_shaping(env, env.active)))
            tau = brain_mod.temperature_for_step(len(traj) - 1)
            env.step(brain_mod.sample_action_from_pi(pi, tau))
        self.assertEqual(result["winner"], env.winner)
        self.assertEqual(result["steps"], len(traj))
        for (state, pi, target), (ref_state, ref_pi, player,
                                  shaping) in zip(result["samples"], traj):
            for part, ref_part in zip(state, ref_state):
                np.testing.assert_allclose(part, ref_part)
            np.testing.assert_allclose(pi, ref_pi)
            # Step55：零和獎勵 target（勝+1/敗-1/和0 +
            # shaping + 回合效率），單程序/worker 一致
            from reward_system import value_target
            self.assertAlmostEqual(
                target, value_target(env.winner, player,
                                     shaping, env.turn))


class ParallelCollectorTest(unittest.TestCase):
    def test_spawn_smoke_real_processes(self):
        logs = []
        collector = pt.ParallelCollector(
            2, log=lambda *a, **k: logs.append(a))
        try:
            self.assertTrue(collector.probe())
            results = collector.collect(
                [{"episode": i} for i in (3, 1, 2, 4)],
                pt.parallel_smoke_task)
        finally:
            collector.close()
        self.assertEqual([r["episode"] for r in results], [1, 2, 3, 4])
        self.assertTrue(all(r["pid"] != os.getpid() for r in results))
        self.assertEqual(collector.mode, "parallel")
        self.assertIsNone(collector.fallback_reason)

    def test_unpicklable_worker_falls_back_sequential(self):
        logs = []
        collector = pt.ParallelCollector(
            2, log=lambda *a, **k: logs.append(" ".join(map(str, a))))
        try:
            results = collector.collect(
                [{"episode": 2}, {"episode": 1}],
                lambda task: {"episode": task["episode"], "ok": True})
        finally:
            collector.close()
        self.assertEqual([r["episode"] for r in results], [1, 2])
        self.assertEqual(collector.mode, "fallback_single")
        self.assertIsNotNone(collector.fallback_reason)
        self.assertTrue(any("退回單程序" in line for line in logs))

    def test_pool_creation_failure_falls_back(self):
        def broken_factory(*a):
            raise RuntimeError("spawn 不可用（測試）")

        logs = []
        collector = pt.ParallelCollector(
            4, pool_factory=broken_factory,
            log=lambda *a, **k: logs.append(" ".join(map(str, a))))
        self.assertFalse(collector.probe())
        results = collector.collect(
            [{"episode": 1}],
            pt.parallel_smoke_task,
            fallback_fn=lambda task: {"episode": 1, "ok": True})
        self.assertEqual(results, [{"episode": 1, "ok": True}])
        self.assertIn("spawn 不可用", collector.fallback_reason)

    def test_workers_one_never_creates_pool(self):
        collector = pt.ParallelCollector(
            1, pool_factory=lambda *a: (_ for _ in ()).throw(
                AssertionError("不應建立 pool")))
        results = collector.collect(
            [{"episode": 1}], lambda task: {"episode": 1})
        self.assertEqual(results, [{"episode": 1}])
        self.assertEqual(collector.mode, "single")


class TrainWorkersIntegrationTest(unittest.TestCase):
    def _run_train(self, workers_marker, targeted=False, episodes=2):
        db = synthetic_db()
        deck = _deck(db)
        progress, checkpoints, collect_calls = [], [], []

        def fake_tree(env, model, db_, device, hidden_pool, sims=32,
                      evaluator=None, fpu_reduction=None,
                      dirichlet_alpha=None, dirichlet_epsilon=None):
            collect_calls.append({
                "sims": sims, "fpu_reduction": fpu_reduction,
                "dirichlet_alpha": dirichlet_alpha,
                "dirichlet_epsilon": dirichlet_epsilon})
            pi = np.zeros(160, dtype=np.float32)
            pi[158] = 1.0  # 永遠結束回合，局勢確定性推進
            return pi, 0.0

        kwargs = dict(episodes=episodes, seed=7, eval_games=0,
                      updates_per_episode=0, checkpoint_every=1,
                      progress_callback=progress.append)
        if workers_marker != "default":
            kwargs["workers"] = workers_marker
        if targeted:
            ids = list(db.cards)
            kwargs.update(
                targeted=True,
                targeted_main_deck_ids=[ids[i % len(ids)]
                                        for i in range(40)],
                targeted_main_name="主方")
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
                                 "nonexistent_step49a.pt")), \
                mock.patch.object(
                    brain_mod, "save_checkpoint",
                    side_effect=lambda m, o, ep: checkpoints.append(ep)), \
                mock.patch.object(
                    brain_mod, "run_single_determinized_tree", fake_tree), \
                mock.patch.object(
                    pt, "torch_parallel_ready",
                    return_value=(False, "測試 stub torch")), \
                contextlib.redirect_stdout(stdout):
            model = brain_mod.train_offline_v2(db, **kwargs)
        return model, progress, checkpoints, collect_calls, stdout.getvalue()

    def test_signature_default_workers_single(self):
        params = inspect.signature(
            brain_mod.train_offline_v2).parameters
        self.assertEqual(params["workers"].default, 0)

    def test_workers_0_1_default_equivalent(self):
        runs = [self._run_train(w) for w in ("default", 0, 1)]
        summaries = [
            ([(p["episode"], p["buffer"]) for p in progress],
             checkpoints, len(calls))
            for _m, progress, checkpoints, calls, _out in runs]
        self.assertEqual(summaries[0], summaries[1])
        self.assertEqual(summaries[1], summaries[2])
        for model, _p, _c, calls, out in runs:
            self.assertEqual(model._parallel_info["mode"], "single")
            self.assertEqual(model._parallel_info["effective_workers"], 1)
            self.assertIn("episodes/sec", out)
            self.assertTrue(all(
                c["dirichlet_alpha"] == 0.3
                and c["dirichlet_epsilon"] == 0.25
                and c["fpu_reduction"] == 0.2 for c in calls))

    def test_workers_gt1_without_torch_falls_back_honestly(self):
        model, progress, _c, _calls, out = self._run_train(4)
        self.assertEqual(model._parallel_info["mode"], "fallback_single")
        self.assertIn("測試 stub torch",
                      model._parallel_info["fallback_reason"])
        self.assertIn("退回單程序", out)
        self.assertIn("不假裝平行成功", out)
        self.assertEqual([p["episode"] for p in progress], [1, 2])

    def test_targeted_workers_fallback_stats_correct(self):
        model, _p, _c, _calls, _out = self._run_train(
            4, targeted=True, episodes=4)
        stats = model._targeted_stats
        self.assertEqual(stats["episodes"], 4)
        # fake 搜尋永遠結束回合 -> 回合上限和局（Step55：
        # 超時不再判後攻勝，正反方對稱）；每位對手 2 和。
        for name in ("oppA", "oppB"):
            entry = stats["per_opponent"][name]
            self.assertEqual(entry["games"], 2)
            self.assertEqual((entry["wins"], entry["losses"],
                              entry["draws"]), (0, 0, 2))
            self.assertEqual(entry["winrate"], 0.5)
        self.assertEqual(stats["winrate"], 0.5)


class MainAndSpecWiringTest(unittest.TestCase):
    def test_main_workers_and_freeze_support(self):
        with open(os.path.join(SRC, "main.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("multiprocessing.freeze_support()", src)
        self.assertIn('"--workers"', src)
        self.assertIn("workers=_train_workers", src)
        self.assertIn("train_fn=_targeted_train_fn", src)
        # compile 預設 6 不因 train workers 語意改變
        self.assertIn("6 if args.workers in (None, -1)", src)

    def test_spec_hiddenimports_parallel_training(self):
        with open(os.path.join(SRC, "sv_ai_v2.spec"),
                  encoding="utf-8") as f:
            self.assertIn('"parallel_training"', f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
