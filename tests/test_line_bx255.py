"""線BX255：舊回放快照缺欄位/型別異常相容守衛。

舊檔可能缺 amulets/emblems/mulligan/計數器（v1）、
player_names 只剩 1 名、steps/players/hand/board 項目
非 dict、meta 非 dict、CR 為字串等。讀取端
（label/summary/score/format/view/animation）不得崩潰，
且不捏造資料（缺血量不產變化、缺標籤明示舊回放）。
"""
import copy
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import sandbox_replay as sr  # noqa: E402


def _player():
    return {
        "hp": 20, "cur_pp": 1, "max_pp": 1, "ep": 2, "sep": 2,
        "hand": [{"name": "A", "cost": 1, "atk": 1, "hp": 1,
                  "type": 1}],
        "hand_count": 1,
        "board": [{"name": "B", "atk": 2, "hp": 2, "max_hp": 2,
                   "keywords": ["守護"], "can_attack": True,
                   "can_face": False}],
        "amulets": [{"name": "神域的物證", "countdown": None}],
        "emblems": [{"name": "紋章：X", "countdown": 3}],
        "deck_count": 30, "graveyard": 0, "evidence": 1,
        "rally": 2, "fusion": 0, "combo": 0, "earth_sigils": 0,
        "mulligan": {"initial": ["A"], "kept": ["A"],
                     "replaced": [], "replacements": []},
    }


def _replay():
    snap = {"turn": 1, "active": 0, "done": False, "winner": -1,
            "players": [_player(), _player()]}
    return {
        "version": 1, "player_names": ["甲", "乙"],
        "a_is_first": True, "initial": copy.deepcopy(snap),
        "steps": [{"index": 0, "turn": 1, "actor": 0,
                   "actor_name": "甲", "action": 158,
                   "label": "結束回合",
                   "snapshot": copy.deepcopy(snap)}],
        "outcome": 1, "winner_name": "甲", "turns": 1, "meta": {},
    }


def _exercise(replay):
    sr.format_replay_label(replay)
    sr.replay_summary(replay)
    sr.score_replay(replay)
    sr.replay_id(replay)
    sr.format_replay_step(replay, -1)
    sr.format_replay_step(replay, 0)
    sr.replay_board_view(replay, -1)
    sr.replay_board_view(replay, 0)
    sr.animation_frames(replay, 0)


class TestOldSnapshotCompat(unittest.TestCase):
    def test_v1_missing_fields(self):
        replay = _replay()
        for snap in (replay["initial"],
                     replay["steps"][0]["snapshot"]):
            for player in snap["players"]:
                for key in ("amulets", "emblems", "mulligan",
                            "evidence", "rally", "fusion",
                            "combo", "earth_sigils"):
                    player.pop(key, None)
        _exercise(replay)
        view = sr.replay_board_view(replay, -1)
        self.assertEqual(view["bottom"]["amulets"], [])
        self.assertIn("尚無換牌明細（舊回放）",
                      sr.format_replay_step(replay, -1))

    def test_short_or_bad_player_names(self):
        replay = _replay()
        replay["player_names"] = ["甲"]
        _exercise(replay)
        self.assertEqual(sr.replay_summary(replay)["player_names"],
                         ["甲", "玩家2"])
        replay["player_names"] = "甲乙丙"
        _exercise(replay)
        self.assertEqual(sr.replay_summary(replay)["player_names"],
                         ["玩家1", "玩家2"])

    def test_malformed_containers_do_not_crash(self):
        variants = []
        replay = _replay(); replay["steps"] = ["x"]
        variants.append(replay)
        replay = _replay(); replay["steps"] = {"a": 1}
        variants.append(replay)
        replay = _replay()
        replay["initial"]["players"] = ["x", None]
        variants.append(replay)
        replay = _replay()
        for player in replay["initial"]["players"]:
            player.update(hand="abc", board={"x": 1},
                          amulets="y", emblems=5)
        variants.append(replay)
        replay = _replay()
        for player in replay["initial"]["players"]:
            player.update(hand=["A", None], board=["B", None],
                          amulets=[None], emblems=[None])
        variants.append(replay)
        replay = _replay()
        replay.update(initial="x",
                      steps=[{"snapshot": "y", "label": "z"}])
        variants.append(replay)
        replay = _replay(); replay["meta"] = "x"
        variants.append(replay)
        replay = _replay()
        replay["steps"][0].update(entered="x",
                                  vanished=[None, "y"])
        variants.append(replay)
        variants.append({})
        for variant in variants:
            _exercise(variant)

    def test_bad_cr_and_final_do_not_crash_score(self):
        replay = _replay()
        replay["meta"] = {"cr_a": "x", "cr_b": 1500}
        replay["final"] = {"players": ["x", "y"]}
        self.assertIsInstance(sr.score_replay(replay), float)
        self.assertIsInstance(sr.replay_summary(replay), dict)

    def test_string_keywords_and_mulligan_not_split(self):
        replay = _replay()
        replay["initial"]["players"][0]["board"][0][
            "keywords"] = "守護"
        replay["initial"]["players"][0]["mulligan"] = {
            "initial": "AB", "kept": "A"}
        view = sr.replay_board_view(replay, -1)
        self.assertEqual(
            view["bottom"]["board"][0]["keywords"], ["守護"])
        text = sr.format_replay_step(replay, -1)
        self.assertIn("起手4張：AB", text)

    def test_missing_step_label_and_hp_not_fabricated(self):
        replay = _replay()
        replay["steps"] = [{"snapshot": replay["steps"][0][
            "snapshot"]}]
        text = sr.format_replay_step(replay, 0)
        self.assertIn("（舊回放無動作標籤）", text)
        # 缺血量：動畫不捏造血量變化
        replay = _replay()
        del replay["initial"]["players"][0]["hp"]
        frames = sr.animation_frames(replay, 0)
        self.assertTrue(all(not f["hp_deltas"] for f in frames))


if __name__ == "__main__":
    unittest.main()
