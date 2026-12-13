"""Step59 測試：天梯沙盒（每職業 10 AI / CR 配對 /
CR<1500 淘汰自動填補 / 整夜運行 / UI 分頁排行榜）。

覆蓋：族群建立（主流代表+變體優先、不足交叉/突變補滿
每職業 10 名、指紋不重複、來源明示）、CR 接近配對與
賽程局數/先攻平衡、淘汰保護（未滿 30 局不刪、每輪每
職業上限、封存紀錄）與填補維持 10 名（新 AI CR1500、
已淘汰構築不回鍋）、整夜運行（輪數/時長/停止半輪不
淘汰/checkpoint 續跑/reset 封存）、排行榜與勝率榜、
UI 同一 control_panel 新增「6 天梯沙盒」分頁（排行榜
表格、啟動/停止/跑一輪/重置、淘汰填補 log）、CLI sandbox。
執行：python3 tests/test_step59.py（在 step59/ 目錄下）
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

import ladder_sandbox as ls  # noqa: E402


def make_db_and_pool(variants_per_arch=2, archs_per_class=2):
    cards = {}
    for cls in range(0, 8):
        for i in range(60):
            cid = f"{cls}{i:04d}"
            cards[cid] = {"name": f"卡{cls}-{i}", "cost": 1 + i % 8,
                          "class_id": cls, "type": 1,
                          "atk": 2, "hp": 2,
                          # Step116：假卡明示輪替合法
                          "is_include_rotation": True}
    db = types.SimpleNamespace(cards=cards)

    def deck(cls, offset):
        ids = []
        for i in range(14):
            ids += [f"{cls}{(offset + i) % 60:04d}"] * 3
        return ids[:40]

    pool = []
    for cls in range(1, 8):
        for a in range(archs_per_class):
            pool.append({
                "name": f"主流{cls}-{a}", "slug": f"arch{cls}_{a}",
                "class_id": cls, "prior": 0.5,
                "deck_ids": deck(cls, a * 7),
                "variants": [
                    {"name": f"變體{j}", "weight": 1.0,
                     "deck_ids": deck(cls, a * 7 + j + 1)}
                    for j in range(variants_per_arch)]})
    return db, pool


def strong_play(agent_a, agent_b, a_is_first, seed):
    """確定性假對局：名稱雜湊高者勝（製造 CR 分化）。"""
    import hashlib
    ha = int(hashlib.sha1(agent_a["name"].encode()).hexdigest(), 16)
    hb = int(hashlib.sha1(agent_b["name"].encode()).hexdigest(), 16)
    return 1 if ha % 1000 > hb % 1000 else -1


class TestPopulation(unittest.TestCase):
    def test_seed_ten_per_class_meta_first(self):
        db, pool = make_db_and_pool()
        state, info = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        self.assertEqual(ls.roster_counts(state),
                         {cid: 10 for cid in range(1, 8)})
        self.assertEqual(len(state["agents"]), 70)
        fps = [a["fingerprint"] for a in state["agents"]]
        self.assertEqual(len(set(fps)), 70)  # 指紋不重複
        origins = [a["origin"] for a in state["agents"]]
        # 14 代表 + 28 變體優先入選，其餘生成補滿
        self.assertEqual(origins.count("representative"), 14)
        self.assertEqual(origins.count("variant"), 28)
        generated = [o for o in origins
                     if o.startswith("generated_")]
        self.assertEqual(len(generated), 28)
        for agent in state["agents"]:
            self.assertEqual(len(agent["deck_ids"]), 40)
            self.assertEqual(agent["cr"], 1500.0)
            if agent["origin"].startswith("generated_"):
                self.assertTrue(agent["parent_names"])
        self.assertEqual(info["warnings"], [])

    def test_seed_realistic_meta_counts(self):
        # 現環境形狀：41 套既有構築 -> 補 29 名生成達 70
        db, pool = make_db_and_pool(variants_per_arch=0,
                                    archs_per_class=1)
        # 人工湊 13 代表 + 28 變體的分布近似：每職業變體數不一
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(2))
        self.assertEqual(sum(ls.roster_counts(state).values()), 70)

    def test_missing_class_warns_not_fabricate(self):
        db, pool = make_db_and_pool()
        pool = [a for a in pool if a["class_id"] != 7]
        state, info = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        self.assertEqual(ls.roster_counts(state)[7], 0)
        self.assertTrue(any("超越者" in w
                            for w in info["warnings"]))


class TestMatchmaking(unittest.TestCase):
    def _agents(self, crs):
        return [{"id": f"a{i}", "name": f"A{i}", "cr": cr,
                 "archetype": f"arch{i}", "class_id": 1,
                 "games": 0, "first_games": 0}
                for i, cr in enumerate(crs)]

    def test_pair_by_cr_proximity(self):
        agents = self._agents([1600, 1580, 1000, 990, 600, 620])
        pairs, byes = ls.pair_agents(agents, rng=random.Random(0))
        self.assertEqual(byes, [])
        paired = {frozenset((a["id"], b["id"])) for a, b in pairs}
        self.assertIn(frozenset(("a0", "a1")), paired)
        self.assertIn(frozenset(("a2", "a3")), paired)
        self.assertIn(frozenset(("a4", "a5")), paired)

    def test_schedule_games_and_first_balance(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        schedule = ls.schedule_round(
            state["agents"], 6, rng=random.Random(3))
        self.assertEqual(len(schedule), 210)  # 70*6/2
        from collections import Counter
        played = Counter()
        firsts = Counter()
        for match in schedule:
            played[match["a_id"]] += 1
            played[match["b_id"]] += 1
            firsts[match["a_id"] if match["a_is_first"]
                   else match["b_id"]] += 1
        self.assertTrue(all(v == 6 for v in played.values()))
        self.assertTrue(all(2 <= firsts[a["id"]] <= 4
                            for a in state["agents"]))


class TestEliminationRefill(unittest.TestCase):
    def _state_after_rounds(self, rounds=6):
        db, pool = make_db_and_pool()
        rng = random.Random(1)
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=rng)
        summaries = []
        for _ in range(rounds):
            summaries.append(ls.run_round(
                state, db, meta_pool=pool, games_per_agent=6,
                rng=rng, play_fn=strong_play))
        return db, pool, state, summaries

    def test_no_elimination_before_30_games(self):
        _db, _pool, _state, summaries = self._state_after_rounds(4)
        # 4 輪 * 6 局 = 24 局 < 30，CR 再低也不淘汰
        self.assertTrue(all(not s["eliminated"] for s in summaries))

    def test_eliminate_below_1500_and_refill_to_ten(self):
        _db, _pool, state, summaries = self._state_after_rounds(6)
        eliminated = [e for s in summaries for e in s["eliminated"]]
        refilled = [r for s in summaries for r in s["refilled"]]
        self.assertTrue(eliminated)
        self.assertEqual(len(eliminated), len(refilled))
        self.assertEqual(ls.roster_counts(state),
                         {cid: 10 for cid in range(1, 8)})
        for record in eliminated:
            self.assertLess(record["cr"], 1500)
            self.assertGreaterEqual(record["games"], 30)
            self.assertIn("eliminated_round", record)
        for record in refilled:
            self.assertEqual(record["cr"], 1500.0)
            self.assertEqual(record["games"], 0)
        # 已淘汰構築不立即回鍋：現役指紋與封存指紋不重疊
        active_fps = {a["fingerprint"] for a in state["agents"]}
        elim_fps = {e["fingerprint"] for e in state["eliminated"]}
        self.assertFalse(active_fps & elim_fps)
        # 每輪每職業淘汰上限 3 名
        for summary in summaries:
            from collections import Counter
            per_class = Counter(e["class_id"]
                                for e in summary["eliminated"])
            self.assertTrue(all(v <= 3 for v in per_class.values()))

    def test_leaderboard_and_winrate(self):
        _db, _pool, state, _s = self._state_after_rounds(6)
        rows = ls.leaderboard(state)
        self.assertEqual(len(rows), 70)
        self.assertEqual(rows[0]["rank"], 1)
        self.assertGreaterEqual(rows[0]["cr"], rows[-1]["cr"])
        text = ls.format_leaderboard(state, top_n=5, per_class_top=1)
        self.assertIn("天梯沙盒排行榜", text)
        self.assertIn("各職業前 1 名", text)
        self.assertIn("累計淘汰", text)
        self.assertIn("非實戰", text)
        best = ls.best_by_winrate(state, min_games=30, limit=5)
        self.assertTrue(all(r["games"] >= 30 for r in best))

    def test_class_champions_deck_content(self):
        db, _pool, state, _s = self._state_after_rounds(2)
        champions = ls.class_champions(state, db=db)
        self.assertEqual(len(champions), 7)  # 每職業第 1 名
        for champion in champions:
            self.assertEqual(
                sum(e["count"] for e in champion["deck_content"]), 40)
            self.assertIsNotNone(champion["winrate"])
            self.assertGreater(champion["cr"], 0)
            costs = [e["cost"] for e in champion["deck_content"]]
            self.assertEqual(costs, sorted(costs))
        text = ls.format_class_champions(state, db=db)
        self.assertIn("各職業第 1 名構築", text)
        self.assertIn("第 1 名", text)
        self.assertIn("勝率", text)
        self.assertIn("CR", text)
        self.assertIn("費：卡", text)  # 卡名清單（Step64 依費用合併）


class TestRunSandbox(unittest.TestCase):
    def test_rounds_checkpoint_resume_reset(self):
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=None, max_rounds=2,
                games_per_agent=6, base_dir=tmp, seed=1,
                play_fn=strong_play)
            self.assertTrue(result["ok"])
            self.assertEqual(result["rounds_run"], 2)
            self.assertEqual(result["games_run"], 420)
            self.assertTrue(os.path.exists(
                os.path.join(tmp, "data", "ladder_sandbox.json")))
            # 續跑：輪數累計不重頭
            result2 = ls.run_sandbox(
                db=db, meta_pool=pool, hours=None, max_rounds=1,
                games_per_agent=6, base_dir=tmp, seed=2,
                play_fn=strong_play)
            self.assertEqual(result2["state"]["round"], 3)
            # reset：舊狀態封存不刪除、重新建立
            result3 = ls.run_sandbox(
                db=db, meta_pool=pool, hours=None, max_rounds=1,
                games_per_agent=2, base_dir=tmp, seed=3,
                play_fn=strong_play, reset=True)
            self.assertEqual(result3["state"]["round"], 1)
            backups = [f for f in os.listdir(
                os.path.join(tmp, "data")) if ".bak-" in f]
            self.assertTrue(backups)
            text = ls.format_sandbox_summary(result3)
            self.assertIn("天梯沙盒結束", text)
            self.assertIn("排行榜", text)
            # 推演結束展示各職業第1名構築（卡名/勝率/CR）
            self.assertIn("各職業第 1 名構築", text)
            self.assertEqual(len(result3["champions"]), 7)

    def test_stop_mid_round_no_elimination(self):
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            calls = {"n": 0}

            def should_stop():
                calls["n"] += 1
                return calls["n"] > 10

            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=8, max_rounds=5,
                games_per_agent=6, base_dir=tmp, seed=1,
                play_fn=strong_play, should_stop=should_stop)
            self.assertIn("停止", result["stop_reason"])
            self.assertEqual(result["eliminated_total"], 0)
            self.assertEqual(result["state"]["round"], 0)
            self.assertGreater(result["games_run"], 0)
            self.assertLess(result["games_run"], 210)

    def test_empty_meta_pool_guidance(self):
        db, _pool = make_db_and_pool()
        result = ls.run_sandbox(db=db, meta_pool=[], hours=1)
        self.assertFalse(result["ok"])
        self.assertIn("build-meta", result["guidance"])


# ------------------------------------------------------------------
# UI 分頁（同一 control_panel，不另開視窗）
# ------------------------------------------------------------------

class _FakeSignal:
    def __init__(self):
        self.handlers = []

    def connect(self, fn):
        self.handlers.append(fn)

    def emit(self, *args):
        for fn in self.handlers:
            fn(*args)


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

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False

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
                 "QProgressBar", "QComboBox"):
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


class TestSandboxUI(unittest.TestCase):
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

    def test_sandbox_tab_in_same_panel(self):
        labels = [label for _, label in self.panel.tabs.tabs_added]
        self.assertEqual(labels[-2], "6 天梯沙盒")  # Step80 後加 7 打牌助手
        self.assertEqual(labels, list(self.cp.TAB_LABELS))
        for attr in ("sandbox_btn", "sandbox_one_round_btn",
                     "sandbox_stop_btn", "sandbox_table",
                     "sandbox_log_box", "sandbox_hours_edit",
                     "sandbox_games_edit", "sandbox_refresh_btn",
                     "sandbox_champions_btn", "sandbox_reset_btn"):
            self.assertTrue(hasattr(self.panel, attr), attr)
        self.assertEqual(self.panel.sandbox_hours_edit.text(), "8")
        self.assertEqual(self.panel.sandbox_games_edit.text(), "6")
        self.assertIn("尚無", self.panel.sandbox_summary_label.text())

    def test_leaderboard_table_refresh(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        ls.save_state(state, self.tmp.name)
        info = self.panel.refresh_sandbox()
        self.assertTrue(info["exists"])
        self.assertEqual(self.panel.sandbox_table.row_count, 70)
        self.assertIn("現役 70 名",
                      self.panel.sandbox_summary_label.text())
        first_name = self.panel.sandbox_table.item(0, 2).text()
        self.assertTrue(first_name)

    def test_reset_two_click_archives(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1))
        ls.save_state(state, self.tmp.name)
        self.panel._on_reset_sandbox()  # 第一次只武裝確認
        self.assertTrue(os.path.exists(
            ls.state_path(self.tmp.name)))
        self.panel._on_reset_sandbox()  # 第二次封存
        self.assertFalse(os.path.exists(
            ls.state_path(self.tmp.name)))
        self.assertIn("封存",
                      self.panel.sandbox_log_box.toPlainText())

    def test_cli_and_spec_wiring(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            main_src = f.read()
        self.assertIn('"sandbox"', main_src)
        self.assertIn("--sandbox-rounds", main_src)
        self.assertIn("run_sandbox", main_src)
        with open(os.path.join(SRC, "sv_ai_v2.spec"),
                  encoding="utf-8") as f:
            self.assertIn("ladder_sandbox", f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
