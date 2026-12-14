# -*- coding: utf-8 -*-
"""Step138：回放開局換牌明細（sim 本有 Step71 留換，回放未顯示）。"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import SVHeadlessEnv  # noqa: E402
from sandbox_replay import (  # noqa: E402
    format_replay_step, replay_board_view, snapshot_env)


def _deck(prefix):
    return [{"id": f"{prefix}{i}", "name": f"{prefix}卡{i}",
             "type": "follower", "cost": 1 + i % 8,
             "atk": 2, "hp": 2, "keywords": [],
             "effects_v2": {"target_mode": "none",
                            "keywords": [], "branches": []}}
            for i in range(40)]


class MulliganReplayTest(unittest.TestCase):
    def test_detail_recorded_both_sides(self):
        env = SVHeadlessEnv(_deck("甲"), _deck("乙"), seed=138)
        for side in (0, 1):
            detail = env.mulligan_detail[side]
            self.assertEqual(len(detail["initial"]), 4)
            self.assertEqual(
                len(detail["kept"]) + len(detail["replaced"]), 4)
            self.assertEqual(
                len(detail["replaced"]),
                len(detail["replacements"]))
            self.assertEqual(
                env.mulligan_replaced[side],
                len(detail["replaced"]))

    def test_replay_initial_shows_mulligan(self):
        env = SVHeadlessEnv(_deck("甲"), _deck("乙"), seed=7)
        replay = {"player_names": ["先攻", "後攻"],
                  "initial": snapshot_env(env), "steps": []}
        text = format_replay_step(replay, -1)
        self.assertIn("開局換牌（雙方各抽 4 張留換）", text)
        self.assertIn("保留：", text)
        view = replay_board_view(replay, -1)
        self.assertIn("開局換牌", view["action_text"])
        self.assertIn("保留：", view["delta_text"])

    def test_old_replay_no_detail_explicit(self):
        replay = {"player_names": ["先攻", "後攻"],
                  "initial": {"turn": 1, "active": 0, "players": [
                      {"hp": 20, "hand": [], "board": []},
                      {"hp": 20, "hand": [], "board": []}]},
                  "steps": []}
        self.assertIn("尚無換牌明細（舊回放）",
                      format_replay_step(replay, -1))


if __name__ == "__main__":
    unittest.main()


class MulliganDisplayStep143Test(unittest.TestCase):
    def test_rows_with_cost_and_marks(self):
        env = SVHeadlessEnv(_deck("甲"), _deck("乙"), seed=143)
        replay = {"player_names": ["先攻", "後攻"],
                  "initial": snapshot_env(env), "steps": []}
        view = replay_board_view(replay, -1)
        rows = view["mulligan_rows"]
        self.assertTrue(rows)
        joined = "\n".join(rows)
        self.assertIn("起手4張", joined)
        self.assertIn("✓保留", joined)
        self.assertIn("✗換掉", joined)
        self.assertIn("費·", joined)
        text = format_replay_step(replay, -1)
        self.assertIn("＋換入", text)
