# -*- coding: utf-8 -*-
"""Step162：回放卡牌標體質（手牌/場上從者 ⚔攻 ♥血）。

修：sim 生成卡 type 字串型快照歸 0 不標體質；_TYPE_LABELS
官方映射 1從者/2護符/3倒數護符/4法術（舊版法術護符標反）。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
import sandbox_replay as sr  # noqa: E402


def _snap(hand, board=()):
    player = {"hp": 20, "cur_pp": 5, "max_pp": 5, "ep": 2,
              "sep": 2, "hand": hand, "hand_count": len(hand),
              "board": list(board), "amulets": [], "emblems": [],
              "deck_count": 30, "graveyard": 0, "combo": 0,
              "earth_sigils": 0, "evidence": 0, "rally": 0,
              "fusion": 0}
    return {"turn": 3, "active": 0, "done": False, "winner": -1,
            "players": [player, dict(player, hand=[], board=[])]}


class TestCardStats(unittest.TestCase):
    def test_snapshot_string_type_normalized(self):
        card = sr.snapshot_hand_card(
            {"name": "生成從者", "type": "follower", "cost": 2,
             "atk": 3, "hp": 4})
        self.assertEqual(card["type"], 1)
        self.assertEqual((card["atk"], card["hp"]), (3, 4))
        self.assertEqual(sr.snapshot_hand_card(
            {"name": "物證", "type": "amulet"})["type"], 2)
        self.assertEqual(sr.snapshot_hand_card(
            {"name": "法術", "type": "spell"})["type"], 4)

    def test_view_stats_text_and_type_labels(self):
        hand = [
            {"name": "從者A", "cost": 2, "atk": 3, "hp": 4,
             "type": 1},
            {"name": "護符B", "cost": 1, "atk": 0, "hp": 0,
             "type": 2},
            {"name": "倒數C", "cost": 3, "atk": 0, "hp": 0,
             "type": 3},
            {"name": "法術D", "cost": 4, "atk": 0, "hp": 0,
             "type": 4},
            {"name": "生成從者E", "cost": 5, "atk": 6, "hp": 6,
             "type": "follower"},
        ]
        board = [{"name": "場上F", "atk": 5, "hp": 2, "max_hp": 5,
                  "keywords": [], "can_attack": True,
                  "can_face": False}]
        replay = {"player_names": ["我方", "對手"],
                  "a_is_first": True,
                  "initial": _snap(hand, board), "steps": [],
                  "turns": 3, "winner_name": "我方"}
        view = sr.replay_board_view(replay, -1)
        cards = view["bottom"]["hand"]
        self.assertEqual(cards[0]["stats_text"], "3/4")
        self.assertEqual(cards[1]["type_label"], "護符")
        self.assertEqual(cards[1]["stats_text"], "")
        self.assertEqual(cards[2]["type_label"], "護符")
        self.assertEqual(cards[3]["type_label"], "法術")
        self.assertEqual(cards[4]["stats_text"], "6/6")
        self.assertEqual(view["bottom"]["board"][0]["stats_text"],
                         "5/2")

    def test_panel_card_text_shows_stats(self):
        import test_step62 as t62
        cp = t62._install_qt_stubs()
        panel_cls = cp.ControlPanel
        self.assertIn("⚔3 ♥4", panel_cls._hand_card_text(
            {"cost": 2, "short_name": "從者A", "stats_text": "3/4",
             "type_label": "從者", "atk": 3, "hp": 4}))
        self.assertIn("法術", panel_cls._hand_card_text(
            {"cost": 4, "short_name": "法術D", "stats_text": "",
             "type_label": "法術", "atk": 0, "hp": 0}))
        self.assertIn("⚔5 ♥2/5", panel_cls._follower_card_text(
            {"short_name": "場上F", "atk": 5, "hp": 2,
             "max_hp": 5, "damaged": True, "keywords": []}))


if __name__ == "__main__":
    unittest.main()
