"""線KX255：主流專用第1名構築顯示。

Nai 截圖主流專用下「各職業第1名構築」仍顯示
Amulet Havencraft-新變體3405：冠軍按鈕固定讀一般
狀態檔。修：依模式讀對應狀態、meta_only 冠軍只挑
主流代表（污染亦排除）、匯入排名主流專用不顯示、
回放清單過濾新變體舊回放；一般模式維持原行為。
"""
import json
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


def _agent(name, cr, origin="representative", class_id=6):
    return {"id": name, "name": name, "archetype": name,
            "slug": name, "origin": origin,
            "class_id": class_id, "cr": cr, "wins": 10,
            "losses": 5, "draws": 0, "games": 15,
            "deck_ids": [str(i) for i in range(40)],
            "parent_names": ["母體甲"] if origin != "representative"
            else []}


def _polluted_state(mode="meta_only"):
    return {"sandbox_mode": mode, "agents": [
        _agent("Amulet Havencraft-新變體3405", 2400,
               origin="evolved_variant"),
        _agent("匯入主教", 2300, origin="user_imported"),
        _agent("Amulet Havencraft", 1696),
        _agent("Amulet Havencraft#2", 1600),
    ]}


class TestChampionsMetaOnly(unittest.TestCase):
    def test_meta_only_champion_is_representative(self):
        state = _polluted_state()
        champs = ls.class_champions(state)
        self.assertEqual([c["name"] for c in champs],
                         ["Amulet Havencraft"])
        # 明示模式亦同；一般模式維持原行為（變體可奪冠）
        champs = ls.class_champions(state, sandbox_mode="meta_only")
        self.assertEqual(champs[0]["origin"], "representative")
        general = ls.class_champions(
            _polluted_state("general"), sandbox_mode="general")
        self.assertIn("新變體3405", general[0]["name"])

    def test_format_meta_only_no_variant_text(self):
        state = _polluted_state()
        text = ls.format_class_champions(state)
        self.assertIn("主流專用", text)
        self.assertIn("無變體", text)
        self.assertNotIn("新變體3405", text)
        self.assertNotIn("母體", text)
        self.assertNotIn("差異", text)
        # 傳入污染 champions 亦過濾
        polluted = ls.class_champions(
            _polluted_state("general"), sandbox_mode="general")
        text2 = ls.format_class_champions(
            state, champions=polluted, sandbox_mode="meta_only")
        self.assertNotIn("新變體3405", text2)


class TestLeaderboardModeAware(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()

    def test_meta_state_champions_and_no_user_rows(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=20,
            base_dir=self.base, sandbox_mode="meta_only")
        # 污染：塞入高 CR 變體與匯入，冠軍不得被奪
        state["agents"].append(_agent(
            "Meta6-0-新變體9999", 2400,
            origin="evolved_variant", class_id=6))
        state["agents"].append(_agent(
            "匯入牌組甲", 2350, origin="user_imported",
            class_id=6))
        ls.save_state(state, self.base, "meta_only")
        info = cp.load_sandbox_leaderboard(self.base, "meta_only")
        self.assertEqual(info["user_rows"], [])
        self.assertTrue(info["champions"])
        for champ in info["champions"]:
            self.assertEqual(champ["origin"], "representative")
            self.assertNotIn("新變體", champ["name"])
        # 一般狀態不存在時不讀到主流狀態冒充
        general = cp.load_sandbox_leaderboard(self.base, "general")
        self.assertFalse(general["exists"])


class TestReplayFilter(unittest.TestCase):
    def test_meta_only_filters_variant_replays(self):
        base = tempfile.mkdtemp()
        os.makedirs(os.path.join(base, "data"))
        replays = [
            {"id": "1", "seq": 2, "steps": [],
             "player_names": ["Amulet Havencraft-新變體3405",
                              "Clue Swordcraft"],
             "meta": {}},
            {"id": "2", "seq": 1, "steps": [],
             "player_names": ["Amulet Havencraft",
                              "Clue Swordcraft"],
             "meta": {}},
        ]
        with open(os.path.join(base, "data",
                               "sandbox_replays.json"),
                  "w", encoding="utf-8") as f:
            json.dump({"replays": replays}, f)
        meta = cp.load_sandbox_replays(base, "meta_only")
        self.assertEqual(
            [r["id"] for r in meta["replays"]], ["2"])
        general = cp.load_sandbox_replays(base, "general")
        self.assertEqual(len(general["replays"]), 2)


class TestUiWiring(unittest.TestCase):
    def test_champions_button_reads_selected_mode(self):
        self.assertIn("state = load_state(self.base_dir, mode)",
                      SRC)
        self.assertIn("sandbox_mode=mode)", SRC)
        self.assertIn("主流專用不納入匯入牌組", SRC)
        self.assertIn("self._selected_sandbox_mode())", SRC)


if __name__ == "__main__":
    unittest.main()
