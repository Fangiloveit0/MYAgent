"""沙盒提早停止診斷修復測試（2026-12-17）。

合成實跑：假時鐘驗證 deadline 輪內生效、連續失敗上限
停止、traceback 落 log 檔、monotonic 預設時鐘。
"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _stub_modules():
    # run_sandbox/run_round 內部 import 的相依模組 stub，
    # 只驗停止邏輯，不碰真模型/卡池。
    sm = types.ModuleType("shared_model")
    sm.parse_policy_mode = lambda m: m or "model"
    sm.load_shared_evaluator = lambda *a, **k: {"ok": False}
    sm.model_batch_size_for_workers = lambda w, batch_size=None: 44
    sm.weights_fingerprint = lambda *a, **k: None
    sys.modules.setdefault("shared_model", sm)
    mr = types.ModuleType("model_registry")
    mr.load_sandbox_selected_model = lambda base_dir=None: None
    mr.prepare_sandbox_training_weights = (
        lambda path, base_dir=None: {"pre_backup": None})
    sys.modules.setdefault("model_registry", mr)
    ev = types.ModuleType("evolution")
    ev.load_meta_pool = lambda db: ([], [])
    ev._resolve_policy = lambda db, policy=None, evaluator=None: None
    ev.deck_rotation_violations = lambda *a, **k: []
    ev.crossover_decks = lambda a, b, rng=None: list(a)
    ev.mutate_deck = lambda d, db=None, rng=None: list(d)
    sys.modules.setdefault("evolution", ev)
    cur = types.ModuleType("curriculum")
    cur.pfsp_deck_weights = lambda agents: [1.0] * len(agents)
    cur.normalize_weak_deck_config = lambda c: {
        "weight": 2.0, "slugs": [], "winrate_threshold": 0.4,
        "min_games": 30}
    cur.is_weak_deck = lambda a, c: False
    cur.sandbox_curriculum_phase = lambda steps: {
        "phase": "P3", "explore": 0.05}
    sys.modules.setdefault("curriculum", cur)
    sr = types.ModuleType("sandbox_replay")
    sr.replay_summary = lambda r: {}
    sr.append_replays = lambda *a, **k: None
    sr.replay_path = lambda base_dir=None: ""
    sr.archive_replays = lambda base_dir=None: None
    sys.modules.setdefault("sandbox_replay", sr)
    io = types.ModuleType("io_utils")
    def append_text_capped(path, text, max_lines=2000,
                           max_bytes=1000000):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    io.append_text_capped = append_text_capped
    io.prune_archives = lambda path: None
    sys.modules.setdefault("io_utils", io)
    pt = types.ModuleType("parallel_training")
    pt.resolve_worker_count_detailed = lambda w: {
        "requested": w, "effective": 1, "reason": "stub"}
    pt.limit_worker_threads = lambda *a, **k: None
    sys.modules.setdefault("parallel_training", pt)


_stub_modules()
import ladder_sandbox as ls  # noqa: E402
from test_step59 import make_db_and_pool, strong_play  # noqa: E402


class TestEarlyStopFix(unittest.TestCase):
    def test_deadline_stops_mid_round(self):
        # 假時鐘每局前進 600 秒，時長上限 0.5 小時：
        # deadline 應在輪內生效（半輪保存），不是打完整輪。
        db, pool = make_db_and_pool()
        now = {"t": 0.0}

        def slow_play(a, b, first, seed):
            now["t"] += 600.0
            return strong_play(a, b, first, seed)

        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=0.5,
                games_per_agent=6, base_dir=tmp, seed=1,
                play_fn=slow_play, clock=lambda: now["t"],
                sleeper=lambda s: None)
        self.assertIn("時長上限", result["stop_reason"])
        self.assertIn("半輪已保存", result["stop_reason"])
        # 整輪 70*6/2=210 局，半輪應遠少於整輪
        self.assertLess(result["games_run"], 210)
        self.assertGreater(result["games_run"], 0)

    def test_consecutive_errors_capped(self):
        # 確定性失敗不再無限重試燒整夜：20 次上限停止，
        # traceback 落 log 檔。
        db, pool = make_db_and_pool()
        now = {"t": 0.0}

        def always_fail(a, b, first, seed):
            raise ValueError("always-boom")

        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=8.0,
                games_per_agent=2, base_dir=tmp, seed=1,
                play_fn=always_fail, clock=lambda: now["t"],
                sleeper=lambda s: now.__setitem__(
                    "t", now["t"] + s))
            log_path = os.path.join(
                tmp, "data", "ladder_sandbox_log.txt")
            with open(log_path, encoding="utf-8") as f:
                log_text = f.read()
        self.assertIn("連續失敗", result["stop_reason"])
        self.assertEqual(
            result["errors_recovered"],
            ls.MAX_CONSECUTIVE_ROUND_ERRORS)
        self.assertIn("traceback", log_text)
        self.assertIn("always-boom", log_text)
        self.assertIn("結束：連續失敗", log_text)

    def test_default_clock_is_monotonic(self):
        with open(os.path.join(SRC, "ladder_sandbox.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("clock = clock or time.monotonic", src)

    def test_close_event_warns_when_sandbox_running(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("沙盒執行中", src)
        self.assertIn("關閉視窗將立即停止", src)


if __name__ == "__main__":
    unittest.main()
