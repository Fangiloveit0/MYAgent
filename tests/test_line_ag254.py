# -*- coding: utf-8 -*-
"""線AG254：入場曲/進場監視邊界。

- Fanfare 只在手牌打出時發動（召喚不觸發），self_entered
  打出/召喚皆發動。
- 進場監視（ally/opp_follower_entered）只有進場當下已在場
  者接收：打出者入場曲中途召喚的監視者、獲得的紋章，
  不得誤收「打出者進場」觸發（原分派時掃當前場面會誤收）。
"""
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

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _branch(trigger, action):
    return {"trigger": trigger, "condition_type": "none",
            "condition_threshold": 0, "actions": [action]}


def _draw():
    return {"action_type": "draw", "value": 1, "target": ""}


def _card(name, branches=(), typ="follower"):
    return {"id": name, "name": name, "type": typ, "cost": 1,
            "atk": 2, "hp": 2, "life": 2, "keywords": [],
            "effects_v2": {"branches": list(branches),
                           "target_mode": "none", "keywords": []}}


def _env():
    env = SVHeadlessEnv([], [])
    env.hands = [[], []]
    env.decks = [[_card("填充") for _ in range(10)],
                 [_card("填充") for _ in range(10)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 5
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _watcher(name="監視者"):
    return _card(name, [_branch("ally_follower_entered", _draw())])


class TestEnteredWatcherSnapshot(unittest.TestCase):
    def test_fanfare_summoned_watcher_misses_played_entry(self):
        env = _env()
        env.decks[0] = [_watcher() for _ in range(5)]
        env.hands[0] = [_card("打出者", [_branch("fanfare", {
            "action_type": "summon_from_deck", "value": 1,
            "target": ""})])]
        env.step(0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["打出者", "監視者"])
        # 監視者進場時打出者已在場，不得為打出者抽牌
        self.assertEqual(len(env.hands[0]), 0)
        # 之後新的友方進場，監視者照常觸發
        env.hands[0] = [_card("後來者")]
        env.step(0)
        self.assertEqual(len(env.hands[0]), 1)

    def test_fanfare_gained_emblem_misses_played_entry(self):
        env = _env()
        env.hands[0] = [_card("打出者", [_branch("fanfare", {
            "action_type": "gain_emblem", "token_name": "監視紋章",
            "emblem_branches": [
                _branch("ally_follower_entered", _draw())]})])]
        env.step(0)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(len(env.hands[0]), 0)
        env.hands[0] = [_card("後來者")]
        env.step(0)
        self.assertEqual(len(env.hands[0]), 1)

    def test_existing_watcher_still_triggers(self):
        env = _env()
        env.boards[0] = [Follower(_watcher("既有監視"))]
        env.hands[0] = [_card("打出者")]
        env.step(0)
        self.assertEqual(len(env.hands[0]), 1)

    def test_existing_opp_watcher_still_triggers(self):
        env = _env()
        env.boards[1] = [Follower(_card(
            "敵監視", [_branch("opp_follower_entered", _draw())]))]
        env.hands[0] = [_card("打出者")]
        env.step(0)
        self.assertEqual(len(env.hands[1]), 1)


class TestFanfareVsSelfEntered(unittest.TestCase):
    def _both(self):
        return _card("雙觸發", [
            _branch("fanfare", _draw()),
            _branch("self_entered", {
                "action_type": "heal", "value": 3,
                "target": "my_leader"})])

    def test_summon_no_fanfare_but_self_entered(self):
        env = _env()
        env.hp[0] = 10
        env.decks[0] = [self._both() for _ in range(3)]
        env.hands[0] = [_card("召喚法術", [_branch("fanfare", {
            "action_type": "summon_from_deck", "value": 1,
            "target": ""})], typ="spell")]
        env.step(0)
        self.assertEqual([f.name for f in env.boards[0]], ["雙觸發"])
        self.assertEqual(len(env.hands[0]), 0)  # 入場曲未發
        self.assertEqual(env.hp[0], 13)         # self_entered 發動

    def test_play_fires_both(self):
        env = _env()
        env.hp[0] = 10
        env.hands[0] = [self._both()]
        env.step(0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.hp[0], 13)


if __name__ == "__main__":
    unittest.main()
