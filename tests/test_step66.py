"""Step66 測試：沙盒按鈕可見性修正 + 同時打牌 worker。

Nai 實機截圖：啟動/先跑一輪/停止按鈕不見（整頁捲動 +
輸入框過寬把按鈕擠出畫面右側），同時打牌 worker 設定
也不見。覆蓋：控制列固定在捲動區外、輸入框限寬、
worker 選擇器（自動/1/2/4/8）與啟動傳參（每職業 AI
數量一併傳入，舊版解析了卻沒傳）、後端平行打局與
單程序同種子等價、注入 play_fn 明示降級、CLI 接線。
執行：python3 tests/test_step66.py（在 step66/ 目錄下）
"""
import copy
import os
import random
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(__file__))

# 本環境無 cv2：stub 供 simulator import；寫成檔案放
# PYTHONPATH，spawn 子程序也能載入（真驗平行路徑）
import types as _types  # noqa: E402
for _name in ("cv2", "httpx", "imagehash"):
    sys.modules.setdefault(_name, _types.ModuleType(_name))
_STUB_DIR = tempfile.mkdtemp(prefix="step66-stubs-")
for _name in ("cv2", "httpx", "imagehash"):
    with open(os.path.join(_STUB_DIR, f"{_name}.py"), "w",
              encoding="utf-8") as _f:
        _f.write("# test stub\n")
os.environ["PYTHONPATH"] = os.pathsep.join(
    [_STUB_DIR, SRC] + ([os.environ["PYTHONPATH"]]
                         if os.environ.get("PYTHONPATH") else []))

import ladder_sandbox as ls  # noqa: E402
from test_step59 import make_db_and_pool, strong_play  # noqa: E402
from test_step64 import _install_qt_stubs  # noqa: E402


class TestWorkerParsing(unittest.TestCase):
    def test_parse_and_resolve(self):
        self.assertEqual(ls.parse_sandbox_workers(None), -1)
        self.assertEqual(ls.parse_sandbox_workers("自動"), -1)
        self.assertEqual(ls.parse_sandbox_workers("4"), 4)
        self.assertEqual(ls.parse_sandbox_workers(1), 1)
        for bad in (0, -2, "abc", 2.5, True):
            with self.assertRaises(ValueError):
                ls.parse_sandbox_workers(bad)
        auto = ls.resolve_sandbox_workers(-1, cpu_count=16)
        self.assertEqual(auto["effective"], 15)  # Step249 上限16保留1核
        self.assertEqual(
            ls.resolve_sandbox_workers(4, cpu_count=16)["effective"], 4)
        self.assertEqual(
            ls.resolve_sandbox_workers(8, cpu_count=4)["effective"], 3)
        self.assertEqual(
            ls.resolve_sandbox_workers(1, cpu_count=16)["effective"], 1)
        self.assertEqual(ls.format_sandbox_workers(-1), "自動")


class TestParallelRound(unittest.TestCase):
    def _state(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        return db, pool, state

    def test_parallel_matches_sequential_same_seed(self):
        db, pool, state = self._state()
        seq_state = copy.deepcopy(state)
        par_state = copy.deepcopy(state)
        seq = ls.run_round(
            seq_state, db, meta_pool=pool, games_per_agent=2,
            agents_per_class=2, rng=random.Random(7), workers=1)
        par = ls.run_round(
            par_state, db, meta_pool=pool, games_per_agent=2,
            agents_per_class=2, rng=random.Random(7), workers=2)
        self.assertTrue(seq["ok"] and par["ok"])
        self.assertEqual(seq["games"], par["games"])
        self.assertEqual(seq["parallel_mode"], "sequential")
        self.assertEqual(par["workers_requested"], 2)
        if par["parallel_mode"] == "spawn":
            self.assertEqual(par["workers_effective"], 2)
        else:  # spawn 不可用環境須明示降級，不假裝平行
            self.assertTrue(par["parallel_fallback"])
        def snapshot(st):
            return sorted(
                (a["id"], round(a["cr"], 6), a["games"],
                 a["wins"], a["losses"], a["draws"])
                for a in st["agents"])
        self.assertEqual(snapshot(seq_state), snapshot(par_state))

    def test_injected_play_fn_falls_back_explicitly(self):
        db, pool, state = self._state()
        summary = ls.run_round(
            state, db, meta_pool=pool, games_per_agent=2,
            agents_per_class=2, rng=random.Random(3),
            play_fn=strong_play, workers=4)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["workers_requested"], 4)
        self.assertEqual(summary["workers_effective"], 1)
        self.assertEqual(summary["parallel_mode"], "sequential")
        self.assertIn("降級單程序", summary["parallel_fallback"])

    def test_run_sandbox_workers_summary(self):
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=0, max_rounds=1,
                games_per_agent=2, agents_per_class=2,
                base_dir=tmp, seed=1, workers=1,
                play_fn=strong_play)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["workers_requested"], 1)
            self.assertEqual(result["workers_effective"], 1)
            text = ls.format_sandbox_summary(result)
            self.assertIn("同時打牌 worker", text)


class TestSandboxControlBarUI(unittest.TestCase):
    def setUp(self):
        self.cp = _install_qt_stubs()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        manager = types.SimpleNamespace(
            db=types.SimpleNamespace(cards={}),
            active_deck_name=None, active_deck_ids=[])
        self.panel = self.cp.ControlPanel(
            base_dir=self.tmp.name, deck_manager=manager,
            auto_check_update=False)

    def test_fixed_control_bar_and_worker_selector(self):
        panel = self.panel
        for attr in ("sandbox_control_bar", "sandbox_header_widget",
                     "sandbox_btn", "sandbox_one_round_btn",
                     "sandbox_stop_btn", "sandbox_workers_widget",
                     "sandbox_hours_edit", "sandbox_games_edit",
                     "sandbox_agents_edit", "sandbox_summary_label",
                     "sandbox_scroll_area"):
            self.assertTrue(hasattr(panel, attr), attr)
        self.assertEqual(panel.sandbox_btn.text(),
                         "啟動天梯沙盒（睡眠運行）")
        self.assertEqual(panel.sandbox_one_round_btn.text(), "先跑一輪")
        self.assertEqual(panel.sandbox_stop_btn.text(), "停止沙盒")
        # worker 選擇器：自動/1/2/4/8，預設自動
        self.assertEqual(panel._selected_sandbox_workers(), -1)
        widget = panel.sandbox_workers_widget
        if getattr(widget, "combo_items", None):
            self.assertEqual(
                [label for label, _v in widget.combo_items],
                ["自動", "1", "2", "4", "8"])
            widget.combo_index = 3
            self.assertEqual(panel._selected_sandbox_workers(), 4)
        # 結構：控制列在捲動區外（header 先加、scroll 後加）
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        sandbox_src = src[src.index("def _build_sandbox_tab"):]
        self.assertIn("tab_layout.addWidget(header)", sandbox_src)
        self.assertLess(
            sandbox_src.index("tab_layout.addWidget(header)"),
            sandbox_src.index("scroll.setWidget(content)"))
        self.assertIn("同時打牌 worker 數", sandbox_src)
        self.assertIn("_compact(self.sandbox_hours_edit, 80)",
                      sandbox_src)

    def test_start_passes_agents_and_workers(self):
        panel = self.panel
        panel.sandbox_agents_edit.setText("3")
        widget = panel.sandbox_workers_widget
        if getattr(widget, "combo_items", None):
            widget.combo_index = 2  # "2"
        captured = {}
        original = self.cp.start_ladder_sandbox

        def fake_start(**kwargs):
            captured.update(kwargs)
            return {"ok": True, "stop_reason": "完成",
                    "rounds_run": 1, "games_run": 0,
                    "eliminated_total": 0, "refilled_total": 0,
                    "elapsed_hours": 0.0, "state": None,
                    "champions": [], "cr_distribution": None}

        self.cp.start_ladder_sandbox = fake_start
        try:
            panel._on_start_sandbox(max_rounds=1)
            panel._sandbox_thread.join(timeout=10)
        finally:
            self.cp.start_ladder_sandbox = original
        self.assertEqual(captured.get("agents_per_class"), 3)
        self.assertEqual(captured.get("workers"), 2)
        self.assertIn("同時打牌 worker 2",
                      panel.sandbox_log_box.toPlainText())

    def test_refresh_beside_leaderboard_and_auto_refresh(self):
        panel = self.panel
        self.assertEqual(panel.sandbox_refresh_btn.text(),
                         "重新整理排行榜")
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        sandbox_src = src[src.index("def _build_sandbox_tab"):]
        # 刷新按鈕在排行榜標題列、表格之前
        self.assertLess(
            sandbox_src.index("leaderboard_row.addWidget"),
            sandbox_src.index("self.sandbox_table = QTableWidget()"))
        self.assertIn("sandbox_refresh_btn", sandbox_src[
            sandbox_src.index("leaderboard_row"):
            sandbox_src.index("self.sandbox_table")])
        # 自動刷新：未推演不刷新；推演中依間隔刷新
        self.assertFalse(panel._maybe_auto_refresh_sandbox(now=100.0))
        calls = []
        panel.refresh_sandbox = lambda **kw: calls.append(kw)
        panel._sandbox_thread = types.SimpleNamespace(
            is_alive=lambda: True)
        panel._sandbox_last_auto_refresh = 0.0
        self.assertTrue(panel._maybe_auto_refresh_sandbox(now=100.0))
        self.assertFalse(panel._maybe_auto_refresh_sandbox(now=102.0))
        self.assertTrue(panel._maybe_auto_refresh_sandbox(now=106.0))
        self.assertTrue(panel._maybe_auto_refresh_sandbox(
            now=107.5, force=True))
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(
            kw == {"sync_agents_input": False,
                   "include_replays": False,
                   # Step69 自動刷新狀態未變跳過重建
                   "skip_if_unchanged": True} for kw in calls))

    def test_agents_max_40_and_tier_dash(self):
        # Step69 上限 40 -> 100/職業（共 700 名）
        self.assertEqual(ls.MAX_AGENTS_PER_CLASS, 100)
        self.assertEqual(ls.parse_agents_per_class(100), 100)
        with self.assertRaises(ValueError):
            ls.parse_agents_per_class(101)
        self.assertEqual(
            self.cp.SANDBOX_AGENTS_PER_CLASS_RANGE, (1, 100))
        import ladder_cr as lc
        self.assertEqual(lc.tier_of(1500), "-")
        self.assertEqual(lc.tier_of(1649), "-")
        self.assertEqual(lc.tier_of(1650), "Epic")
        self.assertEqual(lc.tier_of(1750), "Ultimate")
        self.assertEqual(lc.tier_of(1850), "Legend")

    def test_cli_workers_wiring(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            main_src = f.read()
        self.assertIn("--sandbox-workers", main_src)
        self.assertIn("workers=args.sandbox_workers", main_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
