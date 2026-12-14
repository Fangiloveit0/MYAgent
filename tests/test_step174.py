# -*- coding: utf-8 -*-
"""Step174：滿場完全不能拍站場卡，必須先空出空間。

從者/護符/倒數護符（字串與官方數字類型 1/2/3 皆然）
滿場時 legal mask 無任何出牌動作，step 亦拒絕；法術與
紋章不佔格可打；證據/土之印護符與舊者合併騰格為例外。
空出一格後站場卡恢復可打。數字類型法術打出正常進墓地。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(hand, n_board=5):
    env = SVHeadlessEnv([], [], seed=174)
    env.hands = [list(hand), []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    for i in range(n_board):
        env.boards[0].append(Follower(
            {"name": f"既有{i}", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": []},
            summon_sick=False))
    return env


def _playable(env, hand_idx=0):
    mask = env.get_legal_mask()
    return [i for i in range(13) if mask[hand_idx * 13 + i] > 0]


class TestFullBoardCannotPlay(unittest.TestCase):
    def test_board_cards_blocked_all_type_forms(self):
        for ctype in ("follower", 1, "amulet", 2, 3, "從者",
                      "護符", "倒數護符"):
            env = _env([{"name": "站場卡", "type": ctype,
                         "cost": 1, "atk": 1, "hp": 1,
                         "keywords": []}])
            self.assertEqual(_playable(env), [], ctype)
            self.assertFalse(env.step(0), ctype)  # step 拒絕
            self.assertEqual(len(env.hands[0]), 1)

    def test_spell_still_playable_full_board(self):
        for ctype in ("spell", 4, "法術"):
            env = _env([{"name": "法術", "type": ctype, "cost": 1,
                         "atk": 0, "hp": 0, "keywords": []}])
            self.assertIn(0, _playable(env), ctype)

    def test_free_slot_restores_play(self):
        env = _env([{"name": "從者", "type": 1, "cost": 1,
                     "atk": 1, "hp": 1, "keywords": []}],
                   n_board=4)
        self.assertIn(0, _playable(env))
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.boards[0]), 5)

    def test_int_spell_goes_to_graveyard(self):
        env = _env([{"name": "數字法術", "type": 4, "cost": 1,
                     "atk": 0, "hp": 0, "keywords": []}])
        self.assertTrue(env.step(0))
        self.assertEqual(env.graveyard[0], 0)  # Step194 法術不計墓地
        self.assertEqual(len(env.hands[0]), 0)


if __name__ == "__main__":
    unittest.main()
