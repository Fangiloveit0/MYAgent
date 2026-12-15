"""線KU255：主流專用排行榜按套牌彙總。

Nai 截圖主流專用前 6 名全 Midrange Abysscraft 副本
「有點偏科」：逐名榜被同套副本洗版。主流專用預設
按套牌彙總（14 套平均 CR/總勝率/局數），檢視下拉
可切副本明細、彙總列雙擊展開該套副本；一般模式
維持原榜。
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import control_panel as cp  # noqa: E402
import ladder_sandbox as ls  # noqa: E402
try:
    from tests.test_line_kq255 import META, make_db  # noqa: E402
except ImportError:
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_line_kq255 import META, make_db  # noqa: E402

SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()


def _agent(name, arch, slug, cr, wins, losses, draws=0,
           origin="representative", class_id=1):
    return {"id": name, "name": name, "archetype": arch,
            "slug": slug, "origin": origin, "class_id": class_id,
            "cr": cr, "wins": wins, "losses": losses,
            "draws": draws, "games": wins + losses + draws,
            "deck_ids": list(range(40))}


class TestMetaDeckStandings(unittest.TestCase):
    def test_aggregate_math_sort_and_copies(self):
        state = {"agents": [
            _agent("Mid#1", "Midrange Abysscraft", "mid",
                   1761, 32, 10),
            _agent("Mid#2", "Midrange Abysscraft", "mid",
                   1731, 30, 12),
            _agent("Mid#3", "Midrange Abysscraft", "mid",
                   1719, 29, 13),
            _agent("Clue#1", "Clue Swordcraft", "clue",
                   1600, 20, 20, draws=2),
            _agent("Clue#2", "Clue Swordcraft", "clue",
                   1500, 10, 30),
            # 非代表混入不計入彙總
            _agent("變體", "Midrange Abysscraft", "mid",
                   2400, 99, 0, origin="evolved_variant"),
            _agent("匯入", "Clue Swordcraft", "clue",
                   2400, 99, 0, origin="user_imported"),
        ]}
        rows = ls.meta_deck_standings(state)
        self.assertEqual(len(rows), 2)
        top = rows[0]
        self.assertEqual(top["archetype"], "Midrange Abysscraft")
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["copies_count"], 3)
        self.assertAlmostEqual(top["avg_cr"],
                               (1761 + 1731 + 1719) / 3, places=1)
        self.assertEqual(top["best_cr"], 1761)
        self.assertEqual((top["wins"], top["losses"],
                          top["games"]), (91, 35, 126))
        self.assertAlmostEqual(top["winrate"], 91 / 126, places=4)
        self.assertEqual([c["name"] for c in top["copies"]],
                         ["Mid#1", "Mid#2", "Mid#3"])
        clue = rows[1]
        self.assertAlmostEqual(clue["winrate"],
                               (30 + 0.5 * 2) / 82, places=4)

    def test_empty_and_no_games(self):
        self.assertEqual(ls.meta_deck_standings(None), [])
        self.assertEqual(ls.meta_deck_standings({"agents": []}), [])
        rows = ls.meta_deck_standings({"agents": [
            _agent("A#1", "A", "a", 1500, 0, 0)]})
        self.assertIsNone(rows[0]["winrate"])
        self.assertEqual(rows[0]["avg_cr"], 1500.0)


class TestLoadLeaderboardMetaRows(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()

    def test_meta_only_has_14_rows_general_empty(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=20,
            base_dir=self.base, sandbox_mode="meta_only")
        # 模擬偏科：一套副本 CR 全拉高
        for agent in state["agents"]:
            if agent["slug"] == "m1_0":
                agent["cr"] = 1750.0
                agent["wins"], agent["games"] = 30, 42
                agent["losses"] = 12
        ls.save_state(state, self.base, "meta_only")
        info = cp.load_sandbox_leaderboard(self.base, "meta_only")
        self.assertEqual(len(info["rows"]), 140)
        self.assertEqual(len(info["meta_rows"]), 14)
        self.assertEqual(info["meta_rows"][0]["copies_count"], 10)
        self.assertEqual(info["meta_rows"][0]["avg_cr"], 1750.0)
        self.assertEqual(info["meta_rows"][0]["games"], 420)
        general = cp.load_sandbox_leaderboard(self.base, "general")
        self.assertEqual(general["meta_rows"], [])


class _FakeItem:
    def __init__(self, text):
        self.text = text

    def setBackground(self, *_a):
        pass

    def setForeground(self, *_a):
        pass

    def setFont(self, *_a):
        pass


class _FakeTable:
    def __init__(self):
        self.headers = None
        self.rows = 0
        self.items = {}
        self.heights = {}

    def setHorizontalHeaderLabels(self, labels):
        self.headers = list(labels)

    def setRowCount(self, n):
        self.rows = n

    def setItem(self, i, j, item):
        self.items[(i, j)] = item.text

    def setRowHeight(self, i, h):
        self.heights[i] = h


class TestUiWiring(unittest.TestCase):
    def test_source_wiring(self):
        for needle in ("按套牌彙總（14 套）", "副本明細（全部 AI）",
                       "_fill_sandbox_meta_table",
                       "_on_sandbox_table_double_clicked",
                       "cellDoubleClicked", "平均 CR", "總勝率",
                       "_sandbox_view_programmatic"):
            self.assertIn(needle, SRC)

    def test_fill_meta_table_and_double_click_expand(self):
        panel = object.__new__(cp.ControlPanel)
        panel.sandbox_table = _FakeTable()
        meta_rows = ls.meta_deck_standings({"agents": [
            _agent("Mid#1", "Midrange Abysscraft", "mid",
                   1761, 32, 10),
            _agent("Mid#2", "Midrange Abysscraft", "mid",
                   1731, 30, 12),
            _agent("Clue#1", "Clue Swordcraft", "clue",
                   1600, 20, 20)]})
        orig_item = cp.QTableWidgetItem
        cp.QTableWidgetItem = _FakeItem
        try:
            panel._fill_sandbox_meta_table(meta_rows)
        finally:
            cp.QTableWidgetItem = orig_item
        table = panel.sandbox_table
        self.assertEqual(table.rows, 2)
        self.assertIn("平均 CR", table.headers)
        self.assertEqual(table.items[(0, 2)],
                         "Midrange Abysscraft")
        self.assertEqual(table.items[(0, 3)], "2")
        self.assertEqual(set(table.heights.values()),
                         {cp.TABLE_ROW_HEIGHT})
        # 雙擊彙總列 -> 篩選該套副本明細
        panel._sandbox_meta_rows = meta_rows
        panel._selected_leaderboard_view = lambda: "meta"
        panel._set_leaderboard_view = lambda view: None
        panel.refresh_sandbox = lambda **_kw: "refreshed"
        self.assertEqual(
            panel._on_sandbox_table_double_clicked(0), "refreshed")
        self.assertEqual(panel._sandbox_detail_filter,
                         "Midrange Abysscraft")
        self.assertIsNone(panel._on_sandbox_table_double_clicked(9))


if __name__ == "__main__":
    unittest.main()
