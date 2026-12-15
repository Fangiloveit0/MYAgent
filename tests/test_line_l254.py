# -*- coding: utf-8 -*-
"""線L254：手牌生成卡顯示稽核。

法術不顯示體值（佔位 atk/hp 不進快照/view/UI）、護符標
倒數與證據/土印攜帶數、舊回放證據護符以玩家計數回填。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
import sandbox_replay as sr  # noqa: E402


def _replay(hand, amulets=(), evidence=0):
    player = {"hp": 20, "cur_pp": 5, "max_pp": 5, "ep": 2,
              "sep": 2, "hand": hand, "hand_count": len(hand),
              "board": [], "amulets": list(amulets), "emblems": [],
              "deck_count": 30, "graveyard": 0, "combo": 0,
              "earth_sigils": 0, "evidence": evidence, "rally": 0,
              "fusion": 0}
    snap = {"turn": 3, "active": 0, "done": False, "winner": -1,
            "players": [player, dict(player, hand=[], amulets=[])]}
    return {"player_names": ["我方", "對手"], "a_is_first": True,
            "initial": snap, "steps": [], "turns": 3,
            "winner_name": "我方"}


class TestHandDisplay(unittest.TestCase):
    def test_snapshot_spell_amulet_no_stats(self):
        spell = sr.snapshot_hand_card(
            {"name": "天劍的深淵", "type": "spell", "cost": 0,
             "atk": 1, "hp": 1})
        self.assertEqual((spell["type"], spell["cost"]), (4, 0))
        self.assertEqual((spell["atk"], spell["hp"]), (0, 0))
        amulet = sr.snapshot_hand_card(
            {"name": "神域的物證", "type": "amulet", "cost": 1,
             "atk": 1, "hp": 1, "tribes": [21]})
        self.assertEqual((amulet["atk"], amulet["hp"]), (0, 0))
        cd = sr.snapshot_hand_card(
            {"name": "月影指環", "type": 3, "cost": 1,
             "effects_v2": {"countdown": 2}})
        self.assertEqual(cd["countdown"], 2)

    def test_view_old_snapshot_placeholder_zeroed(self):
        hand = [{"name": "亡命者的槍擊", "cost": 1, "atk": 1,
                 "hp": 1, "type": 4},
                {"name": "月影指環", "cost": 1, "atk": 1,
                 "hp": 1, "type": 3, "countdown": 2}]
        cards = sr.replay_board_view(
            _replay(hand), -1)["bottom"]["hand"]
        self.assertEqual(cards[0]["type_label"], "法術")
        self.assertEqual(cards[0]["stats_text"], "")
        self.assertEqual((cards[0]["atk"], cards[0]["hp"]), (0, 0))
        self.assertEqual(cards[1]["type_label"], "護符")
        self.assertEqual(cards[1]["countdown"], 2)
        self.assertEqual((cards[1]["atk"], cards[1]["hp"]), (0, 0))

    def test_format_hand_type_labels(self):
        text = sr._format_hand([
            {"name": "天劍的深淵", "cost": 0, "type": 4,
             "atk": 1, "hp": 1},
            {"name": "從者A", "cost": 2, "type": 1,
             "atk": 3, "hp": 4},
            {"name": "月影指環", "cost": 1, "type": 3,
             "countdown": 2}])
        self.assertIn("0費天劍的深淵（法術）", text)
        self.assertIn("2費從者A 3/4", text)
        self.assertIn("1費月影指環（護符，倒數 2）", text)
        self.assertNotIn("天劍的深淵 1/1", text)

    def test_panel_text_ignores_spell_stats(self):
        import test_step62 as t62
        cp = t62._install_qt_stubs()
        text = cp.ControlPanel._hand_card_text(
            {"cost": 0, "short_name": "天劍的深淵",
             "stats_text": "1/1", "type_label": "法術",
             "atk": 1, "hp": 1})
        self.assertIn("0費 天劍的深淵", text)
        self.assertIn("法術", text)
        self.assertNotIn("⚔", text)
        amulet = cp.ControlPanel._hand_card_text(
            {"cost": 1, "short_name": "月影指環",
             "stats_text": "", "type_label": "護符",
             "countdown": 2})
        self.assertIn("護符（倒數 2）", amulet)


class TestAmuletEvidenceDisplay(unittest.TestCase):
    def test_snapshot_amulet_evidence_and_earth(self):
        snap = sr.snapshot_amulet(
            {"card": {"id": "ev", "name": "神域的物證",
                      "tribes": [21]},
             "countdown": None, "evidence": 3})
        self.assertEqual(snap["evidence"], 3)
        # sim 實體缺 evidence 鍵：證據護符自帶 1
        snap = sr.snapshot_amulet(
            {"card": {"name": "神域的物證"}, "countdown": None})
        self.assertEqual(snap["evidence"], 1)
        # 非證據護符不捏造
        snap = sr.snapshot_amulet(
            {"card": {"name": "月影指環"}, "countdown": 2})
        self.assertIsNone(snap["evidence"])
        self.assertEqual(snap["countdown"], 2)
        snap = sr.snapshot_amulet(
            {"card": {"name": "土之印"}, "countdown": None,
             "earth_sigils": 4})
        self.assertEqual(snap["earth_sigils"], 4)

    def test_view_and_panel_amulet_evidence(self):
        amulets = [{"name": "神域的物證", "countdown": None,
                    "evidence": 3},
                   {"name": "月影指環", "countdown": 2}]
        view = sr.replay_board_view(_replay([], amulets), -1)
        got = view["bottom"]["amulets"]
        self.assertEqual(got[0]["evidence"], 3)
        self.assertEqual(got[0]["type_label"], "護符")
        self.assertIsNone(got[1]["evidence"])
        import test_step62 as t62
        cp = t62._install_qt_stubs()
        self.assertEqual(
            cp.ControlPanel._amulet_text(got[0]),
            "神域的物證（證據 3）")
        self.assertEqual(
            cp.ControlPanel._amulet_text(got[1]),
            "月影指環（倒數 2）")

    def test_old_replay_evidence_backfill(self):
        # 舊快照護符無 evidence 鍵：以玩家證據計數回填
        amulets = [{"name": "神域的物證", "countdown": None}]
        view = sr.replay_board_view(
            _replay([], amulets, evidence=5), -1)
        self.assertEqual(view["bottom"]["amulets"][0]["evidence"], 5)
        lines = sr._snapshot_lines(
            {"player_names": ["我方", "對手"]},
            _replay([], amulets, evidence=5)["initial"])
        self.assertTrue(any("神域的物證（證據 5）" in line
                            for line in lines))


if __name__ == "__main__":
    unittest.main()
