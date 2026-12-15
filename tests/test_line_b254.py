# -*- coding: utf-8 -*-
"""線B254：回放場上證據護符標剩餘證據數。

Nai 截圖指正：神域的物證在回放場面只顯示名稱，主戰列才有
證據計數。覆蓋 snapshot_amulet 帶 entity evidence、view model
傳遞、舊快照（護符無 evidence 欄位）以玩家計數回退、文字版
與 control_panel 顯示、非證據護符不誤標。
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))

import sandbox_replay as sr  # noqa: E402


def _player(amulets=None, evidence=0):
    return {"hp": 20, "cur_pp": 2, "max_pp": 2, "ep": 2, "sep": 2,
            "hand": [], "hand_count": 0, "board": [],
            "amulets": amulets or [], "emblems": [],
            "deck_count": 30, "graveyard": 0, "combo": 0,
            "earth_sigils": 0, "evidence": evidence,
            "rally": 0, "fusion": 0}


def _replay(p0):
    snap = {"turn": 5, "active": 0, "done": False, "winner": -1,
            "players": [p0, _player()]}
    return {"player_names": ["皇家", "夢魘"], "a_is_first": True,
            "initial": snap, "steps": []}


class TestSnapshotAmuletEvidence(unittest.TestCase):
    def test_entity_evidence_carried(self):
        snap = sr.snapshot_amulet({
            "card": {"id": "90001210", "name": "神域的物證",
                     "type": "amulet", "tribes": [21]},
            "countdown": None, "evidence": 3})
        self.assertEqual(snap["evidence"], 3)

    def test_evidence_card_missing_key_defaults_one(self):
        # sim 進場登記恆寫入 evidence；手刻實體缺鍵比照 sim
        # 同步語意預設 1，不顯示 0 或捏造其他數。
        snap = sr.snapshot_amulet({
            "card": {"name": "神域的物證", "type": "amulet"},
            "countdown": None})
        self.assertEqual(snap["evidence"], 1)

    def test_non_evidence_amulet_none(self):
        snap = sr.snapshot_amulet({
            "card": {"name": "月影指環", "type": "amulet"},
            "countdown": 2})
        self.assertIsNone(snap["evidence"])
        self.assertEqual(snap["countdown"], 2)


class TestBoardViewEvidence(unittest.TestCase):
    def test_new_snapshot_evidence_passes_through(self):
        replay = _replay(_player(
            amulets=[{"card_id": "90001210", "name": "神域的物證",
                      "countdown": None, "evidence": 3}],
            evidence=3))
        view = sr.replay_board_view(replay, -1)
        self.assertEqual(view["bottom"]["amulets"][0]["evidence"], 3)

    def test_old_snapshot_falls_back_to_player_count(self):
        # 舊回放：護符無 evidence 欄位，玩家計數證據 1（Nai 截圖）
        replay = _replay(_player(
            amulets=[{"card_id": "90001210", "name": "神域的物證",
                      "countdown": None}],
            evidence=1))
        view = sr.replay_board_view(replay, -1)
        self.assertEqual(view["bottom"]["amulets"][0]["evidence"], 1)

    def test_old_snapshot_non_evidence_no_fallback(self):
        replay = _replay(_player(
            amulets=[{"card_id": "am1", "name": "月影指環",
                      "countdown": 2}],
            evidence=2))
        view = sr.replay_board_view(replay, -1)
        self.assertIsNone(view["bottom"]["amulets"][0]["evidence"])

    def test_text_lines_show_evidence(self):
        replay = _replay(_player(
            amulets=[{"card_id": "90001210", "name": "神域的物證",
                      "countdown": None}],
            evidence=2))
        text = sr.format_replay_step(replay, -1)
        self.assertIn("護符：神域的物證（證據 2）", text)


class TestAmuletTextEvidence(unittest.TestCase):
    def test_amulet_text_shows_evidence(self):
        import control_panel as cp
        self.assertEqual(
            cp.ControlPanel._amulet_text(
                {"short_name": "神域的物證", "evidence": 3,
                 "countdown": None}),
            "神域的物證（證據 3）")
        self.assertEqual(
            cp.ControlPanel._amulet_text(
                {"short_name": "月影指環", "evidence": None,
                 "countdown": 2}),
            "月影指環（倒數 2）")


if __name__ == "__main__":
    unittest.main()
