# -*- coding: utf-8 -*-
"""Step165：回手（bounce_follower）手牌滿時去向稽核。

官方規則：手牌上限 9 張，返回手牌時手牌已滿者消失（消滅），
不進墓地、不計影子、不觸發謝幕曲。舊版 bounce 手牌滿時把卡
塞進 graveyard + graveyard_cards，污染死靈術計數與
copy_from_destroyed 已破壞池（回手不是破壞）。其他加入手牌
路徑（add_to_hand/copy/tutor）手牌滿皆直接不加入、不進墓地，
唯 bounce 不一致。

修：手牌滿回手改消失——不進墓地/身分池，依 banish 路徑登記
_last_vanished_opp_follower 並分派 ally/opp_card_vanished。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def _card(name, branches=None):
    return {"name": name, "type": "follower", "cost": 3,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}


def _env():
    env = SVHeadlessEnv([], [], seed=165)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 8
    return env


def _bounce(env, target="chosen_opp_follower", chosen_opp=0):
    card = {"name": "回手", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [
                {"trigger": "fanfare", "condition_type": "none",
                 "actions": [{"action_type": "bounce_follower",
                              "target": target, "value": 1}]}]}}
    env.execute_compiled_branches(card, trigger="fanfare", owner=0,
                                  chosen_opp=chosen_opp)


class Step165Test(unittest.TestCase):
    def test_bounce_full_hand_vanishes_not_graveyard(self):
        env = _env()
        env.boards[1].append(Follower(_card("被回手者")))
        env.hands[1] = [_card("手牌%d" % i) for i in range(9)]
        gy_before = env.graveyard[1]
        _bounce(env)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(len(env.hands[1]), 9)
        self.assertNotIn("被回手者",
                         [c["name"] for c in env.hands[1]])
        # 消失不進墓地、不留身分供已破壞池複製
        self.assertEqual(env.graveyard[1], gy_before)
        self.assertNotIn("被回手者",
                         [c.get("name")
                          for c in env.graveyard_cards[1]])

    def test_bounce_full_hand_fires_vanished_triggers(self):
        env = _env()
        watcher = _card("消失監視", branches=[
            {"trigger": "opp_card_vanished",
             "condition_type": "none",
             "actions": [{"action_type": "draw", "value": 1}]}])
        env.boards[0].append(Follower(watcher))
        env.boards[1].append(Follower(_card("被回手者")))
        env.hands[1] = [_card("手牌%d" % i) for i in range(9)]
        env.decks[0] = [_card("牌庫卡")]
        _bounce(env)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["牌庫卡"])

    def test_bounce_normal_returns_to_hand(self):
        env = _env()
        env.boards[1].append(Follower(_card("被回手者")))
        env.hands[1] = [_card("手牌0")]
        gy_before = env.graveyard[1]
        _bounce(env)
        self.assertEqual(env.boards[1], [])
        self.assertIn("被回手者",
                      [c["name"] for c in env.hands[1]])
        self.assertEqual(env.graveyard[1], gy_before)

    def test_bounce_all_partial_space_rest_vanish(self):
        env = _env()
        for i in range(3):
            env.boards[1].append(Follower(_card("敵從者%d" % i)))
        env.hands[1] = [_card("手牌%d" % i) for i in range(8)]
        gy_before = env.graveyard[1]
        _bounce(env, target="all_opp_followers")
        self.assertEqual(env.boards[1], [])
        # 只剩 1 格手牌：1 張回手、其餘 2 張消失不進墓地
        self.assertEqual(len(env.hands[1]), 9)
        self.assertEqual(env.graveyard[1], gy_before)
        self.assertEqual(env.graveyard_cards[1], [])


if __name__ == "__main__":
    unittest.main()
