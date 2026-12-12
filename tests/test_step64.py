"""Step64 測試：沙盒展示改善。

覆蓋：排行榜表格完整顯示（可捲動分頁/最小高度）、冠軍構築
好讀分段展示、最終 CR>1800 職業圓餅圖資料與文字圖例
（含無人達標）、每職業 AI 數量可調整（UI/CLI/後端，
調大補新、調小保留高 CR 封存、舊狀態推斷）。
執行：python3 tests/test_step64.py（在 step64/ 目錄下）
"""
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

import ladder_sandbox as ls  # noqa: E402
from test_step59 import make_db_and_pool  # noqa: E402


class TestCrDistribution(unittest.TestCase):
    def _state(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        return db, state

    def test_distribution_strictly_above_1800(self):
        _db, state = self._state()
        forest = [a for a in state["agents"] if a["class_id"] == 1]
        for agent, cr in zip(forest, (1900, 1850, 1801, 1800)):
            agent["cr"] = float(cr)
        royal = [a for a in state["agents"]
                 if a["class_id"] == 2][0]
        royal["cr"] = 2000.0
        dist = ls.cr_class_distribution(state)
        self.assertEqual(dist["threshold"], 1800.0)
        self.assertEqual(dist["total"], 4)
        self.assertEqual(dist["agent_total"], 70)
        by_name = {s["class_name"]: s for s in dist["slices"]}
        self.assertEqual(by_name["精靈"]["count"], 3)
        self.assertEqual(by_name["精靈"]["percent"], 75.0)
        self.assertEqual(by_name["皇家"]["count"], 1)
        self.assertEqual(by_name["巫師"]["count"], 0)
        self.assertTrue(all(s["color"] for s in dist["slices"]))
        text = ls.format_cr_class_distribution(distribution=dist)
        self.assertIn("最終 CR>1800 職業分布：共 4 名", text)
        self.assertIn("精靈：3 名（75.0%）", text)

    def test_distribution_empty_is_explicit(self):
        _db, state = self._state()
        dist = ls.cr_class_distribution(state)
        self.assertEqual(dist["total"], 0)
        text = ls.format_cr_class_distribution(distribution=dist)
        self.assertIn("尚無 AI 的 CR 超過 1800", text)
        self.assertIn("精靈：0 名（最高 CR 1500）", text)

    def test_summary_includes_final_distribution(self):
        _db, state = self._state()
        state["agents"][0]["cr"] = 1900.0
        result = {"stop_reason": "完成", "rounds_run": 1,
                  "games_run": 210, "eliminated_total": 0,
                  "refilled_total": 0, "elapsed_hours": 0.1,
                  "state": state,
                  "champions": ls.class_champions(state),
                  "cr_distribution": ls.cr_class_distribution(state)}
        text = ls.format_sandbox_summary(result)
        self.assertIn("最終 CR>1800 職業分布：共 1 名", text)


class TestAgentsPerClass(unittest.TestCase):
    def test_parse_range(self):
        self.assertEqual(ls.parse_agents_per_class(None), 10)
        self.assertEqual(ls.parse_agents_per_class("20"), 20)
        self.assertEqual(ls.parse_agents_per_class(1), 1)
        self.assertEqual(ls.parse_agents_per_class(40), 40)
        # Step69 上限放寬至 100/職業
        self.assertEqual(ls.parse_agents_per_class(100), 100)
        for bad in (0, 101, "abc", 2.5, True):
            with self.assertRaises(ValueError):
                ls.parse_agents_per_class(bad)

    def test_create_with_custom_count(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=3,
            rng=random.Random(1))
        self.assertEqual(ls.roster_counts(state),
                         {cid: 3 for cid in range(1, 8)})
        self.assertEqual(state["agents_per_class"], 3)

    def test_resize_up_adds_and_down_keeps_high_cr(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        up = ls.resize_roster(state, db, meta_pool=pool,
                              agents_per_class=4,
                              rng=random.Random(2))
        self.assertEqual(len(up["added"]), 14)
        self.assertEqual(ls.roster_counts(state),
                         {cid: 4 for cid in range(1, 8)})
        forest = sorted(
            [a for a in state["agents"] if a["class_id"] == 1],
            key=lambda a: a["name"])
        for agent, cr in zip(forest, (1900, 1800, 1600, 1400)):
            agent["cr"] = float(cr)
        keep_names = {forest[0]["name"], forest[1]["name"]}
        down = ls.resize_roster(state, db, meta_pool=pool,
                                agents_per_class=2,
                                rng=random.Random(3))
        self.assertEqual(len(down["retired"]), 14)
        self.assertEqual(ls.roster_counts(state),
                         {cid: 2 for cid in range(1, 8)})
        remaining = {a["name"] for a in state["agents"]
                     if a["class_id"] == 1}
        self.assertEqual(remaining, keep_names)
        retired = [r for r in state["eliminated"]
                   if r.get("reason") == "roster_resize"]
        self.assertEqual(len(retired), 14)
        self.assertEqual(state["agents_per_class"], 2)

    def test_run_sandbox_resizes_existing_state(self):
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            state, _ = ls.create_sandbox_state(
                db, meta_pool=pool, agents_per_class=2,
                rng=random.Random(1))
            ls.save_state(state, tmp)
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=0, max_rounds=1,
                games_per_agent=2, agents_per_class=3,
                base_dir=tmp, seed=1,
                play_fn=lambda a, b, first, seed: 1)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["agents_per_class"], 3)
            self.assertEqual(ls.roster_counts(result["state"]),
                             {cid: 3 for cid in range(1, 8)})
            self.assertIsNotNone(result["cr_distribution"])
            loaded = ls.load_state(tmp)
            self.assertEqual(loaded["agents_per_class"], 3)

    def test_legacy_state_infers_agents_per_class(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=4,
            rng=random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            ls.save_state(state, tmp)
            import json
            path = ls.state_path(tmp)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            del data["agents_per_class"]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            loaded = ls.load_state(tmp)
            self.assertEqual(loaded["agents_per_class"], 4)


class TestChampionFormat(unittest.TestCase):
    def test_readable_grouped_by_cost(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        text = ls.format_class_champions(state, db=db)
        self.assertIn("【精靈第 1 名】", text)
        self.assertIn("構築（40 張）：", text)
        self.assertIn("費：", text)
        self.assertIn("×", text)
        self.assertEqual(text.count("第 1 名】"), 7)


class _FakeSignal:
    def connect(self, fn):
        self.fn = fn


class _FakeWidget:
    def __init__(self, *args, **kwargs):
        self._text = args[0] if args and isinstance(args[0], str) else ""
        self._plain = ""
        self.clicked = _FakeSignal()
        self.timeout = _FakeSignal()
        self.itemSelectionChanged = _FakeSignal()
        self.cellClicked = _FakeSignal()
        self.tabs_added = []
        self.items = {}
        self.enabled = True
        self.visible = True
        self.object_name = ""
        self.combo_items = []
        self.combo_index = 0
        self.row_count = 0
        self.min_height = None
        self.max_height = None

    def setText(self, text):
        self._text = str(text)

    def text(self):
        return self._text

    def setPlainText(self, text):
        self._plain = str(text)

    def toPlainText(self):
        return self._plain

    def append(self, text):
        self._plain = (self._plain + "\n" + str(text)).strip("\n")

    def addTab(self, widget, label):
        self.tabs_added.append((widget, label))
        return len(self.tabs_added) - 1

    def setItem(self, row, col, item):
        self.items[(row, col)] = item

    def item(self, row, col):
        return self.items.get((row, col))

    def setRowCount(self, count):
        self.row_count = int(count)

    def setEnabled(self, enabled):
        self.enabled = bool(enabled)

    def setObjectName(self, name):
        self.object_name = name

    def setMinimumHeight(self, height):
        self.min_height = int(height)

    def setMaximumHeight(self, height):
        self.max_height = int(height)

    def addItem(self, label, data=None):
        self.combo_items.append((str(label), data))

    def currentText(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][0]
        return self._text

    def currentData(self):
        if self.combo_items:
            return self.combo_items[self.combo_index][1]
        return None

    def __getattr__(self, name):
        return lambda *a, **k: None


def _install_qt_stubs():
    if "control_panel" in sys.modules:
        return sys.modules["control_panel"]
    widgets = types.ModuleType("PyQt6.QtWidgets")
    for name in ("QWidget", "QTabWidget", "QVBoxLayout", "QHBoxLayout",
                 "QLabel", "QLineEdit", "QTextEdit", "QPushButton",
                 "QTableWidget", "QFrame", "QHeaderView",
                 "QProgressBar", "QComboBox", "QScrollArea"):
        setattr(widgets, name, type(name, (_FakeWidget,), {}))
    widgets.QTableWidgetItem = type("QTableWidgetItem",
                                    (_FakeWidget,), {})
    widgets.QFileDialog = type("QFileDialog", (), {
        "getOpenFileName": staticmethod(lambda *a, **k: ("", ""))})
    widgets.QApplication = type("QApplication", (_FakeWidget,), {
        "instance": classmethod(lambda cls: None)})
    core = types.ModuleType("PyQt6.QtCore")
    core.QTimer = type("QTimer", (_FakeWidget,), {})
    core.Qt = types.SimpleNamespace()
    gui = types.ModuleType("PyQt6.QtGui")
    gui.QFont = type("QFont", (_FakeWidget,), {})
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = core, gui, widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", core),
                      ("PyQt6.QtGui", gui),
                      ("PyQt6.QtWidgets", widgets)):
        sys.modules[name] = mod
    import control_panel
    return control_panel


class TestSandboxDisplayUI(unittest.TestCase):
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

    def test_display_widgets_and_agents_input(self):
        panel = self.panel
        for attr in ("sandbox_agents_edit", "sandbox_pie_chart",
                     "sandbox_pie_text_box",
                     "sandbox_champions_box",
                     "sandbox_scroll_area"):
            self.assertTrue(hasattr(panel, attr), attr)
        self.assertEqual(panel.sandbox_agents_edit.text(), "10")
        self.assertEqual(panel.sandbox_table.min_height,
                         self.cp.SANDBOX_TABLE_MIN_HEIGHT)
        self.assertGreaterEqual(panel.sandbox_table.min_height, 400)
        self.assertEqual(panel.sandbox_champions_box.min_height,
                         self.cp.SANDBOX_CHAMPIONS_MIN_HEIGHT)

    def test_refresh_shows_all_rows_pie_and_count(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=3,
            rng=random.Random(1))
        state["agents"][0]["cr"] = 1900.0
        ls.save_state(state, self.tmp.name)
        info = self.panel.refresh_sandbox()
        self.assertEqual(self.panel.sandbox_table.row_count, 21)
        self.assertEqual(self.panel.sandbox_agents_edit.text(), "3")
        self.assertIn("每職業設定 3 名",
                      self.panel.sandbox_summary_label.text())
        self.assertEqual(
            self.panel.sandbox_pie_chart.distribution()["total"], 1)
        self.assertIn("CR>1800",
                      self.panel.sandbox_pie_text_box.toPlainText())
        self.assertEqual(info["agents_per_class"], 3)

    def test_champions_go_to_dedicated_box(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        ls.save_state(state, self.tmp.name)
        text = self.panel._on_show_sandbox_champions()
        self.assertIn("【精靈第 1 名】", text)
        self.assertEqual(
            self.panel.sandbox_champions_box.toPlainText(), text)

    def test_invalid_agents_count_rejected(self):
        self.panel.sandbox_agents_edit.setText("101")
        self.panel._on_start_sandbox(max_rounds=1)
        self.assertIn("1-100",
                      self.panel.sandbox_log_box.toPlainText())
        self.assertIsNone(self.panel._sandbox_thread)

    def test_cli_agents_wiring(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            main_src = f.read()
        self.assertIn("--sandbox-agents", main_src)
        self.assertIn("agents_per_class=args.sandbox_agents",
                      main_src)



class TestVariantDiffAndDedup(unittest.TestCase):
    def test_deck_diff_roundtrip_more_a_less_b(self):
        baseline = ["a"] * 3 + ["b"] * 3 + ["c"] * 34
        variant = ["a"] * 2 + ["b"] * 3 + ["c"] * 33 + ["d"] * 2
        diff = ls.deck_diff(baseline, variant)
        self.assertEqual(diff, {"add": {"d": 2},
                                "remove": {"a": 1, "c": 1}})
        self.assertEqual(sorted(ls.apply_deck_diff(baseline, diff)),
                         sorted(variant))
        agent = {"baseline_name": "主流", "deck_diff": diff}
        text = ls.format_deck_diff_vs_baseline(agent)
        self.assertIn("多帶：d×2", text)
        self.assertIn("少帶：a×1、c×1", text)

    def test_variants_recorded_as_diff_and_saved_compact(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        # 每名 AI 都有基準與差異；代表表差異為空、變體非空
        for agent in state["agents"]:
            self.assertTrue(agent["baseline_id"])
            self.assertIsNotNone(agent["deck_diff"])
            baseline = state["baselines"][agent["baseline_id"]]
            restored = ls.apply_deck_diff(
                baseline["deck_ids"], agent["deck_diff"])
            self.assertEqual(sorted(restored),
                             sorted(agent["deck_ids"]))
        reps = [a for a in state["agents"]
                if a["origin"] == "representative"]
        self.assertTrue(all(
            ls.deck_diff_size(a["deck_diff"]) == 0 for a in reps))
        with tempfile.TemporaryDirectory() as tmp:
            path = ls.save_state(state, tmp)
            import json
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            # 存檔：agent 不存完整 deck_ids，基準只存一份/原型
            self.assertTrue(all(
                "deck_ids" not in a for a in saved["agents"]))
            self.assertLessEqual(len(saved["baselines"]), 14)
            compact_size = os.path.getsize(path)
            full = json.dumps(state, ensure_ascii=False)
            self.assertLess(compact_size, len(full.encode()))
            loaded = ls.load_state(tmp)
            self.assertEqual(len(loaded["agents"]), 70)
            for before, after in zip(
                    sorted(state["agents"], key=lambda a: a["id"]),
                    sorted(loaded["agents"], key=lambda a: a["id"])):
                self.assertEqual(sorted(after["deck_ids"]),
                                 sorted(before["deck_ids"]))
                self.assertEqual(after["fingerprint"],
                                 before["fingerprint"])

    def test_fingerprint_dedup_keeps_highest_cr(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        # 人工塞入相同牌組的複製 AI（同指紋）
        import copy
        duplicate = copy.deepcopy(state["agents"][0])
        duplicate["id"] = "agent_dup"
        duplicate["name"] = "複製牌組"
        duplicate["cr"] = 1400.0
        state["agents"][0]["cr"] = 1700.0
        state["agents"].append(duplicate)
        removed = ls.deduplicate_agents(state)
        self.assertEqual(len(removed), 1)
        fps = [a["fingerprint"] for a in state["agents"]]
        self.assertEqual(len(fps), len(set(fps)))
        self.assertNotIn("複製牌組",
                         [a["name"] for a in state["agents"]])
        self.assertEqual(removed[0]["reason"],
                         "duplicate_fingerprint")
        self.assertNotIn("deck_ids", removed[0])

    def test_ensure_roster_never_duplicates_fingerprint(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=10,
            rng=random.Random(5))
        fps = [a["fingerprint"] for a in state["agents"]]
        self.assertEqual(len(fps), len(set(fps)))
        # 淘汰一名後填補也不與現役/淘汰指紋重複
        victim = state["agents"][0]
        victim["cr"] = 1000.0
        victim["games"] = 30
        result = ls.eliminate_and_refill(
            state, db, meta_pool=pool, rng=random.Random(6))
        self.assertEqual(len(result["eliminated"]), 1)
        fps = [a["fingerprint"] for a in state["agents"]]
        self.assertEqual(len(fps), len(set(fps)))
        self.assertNotIn(victim["fingerprint"], fps)
        self.assertNotIn("deck_ids", result["eliminated"][0])
        self.assertIsNotNone(result["eliminated"][0]["deck_diff"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
