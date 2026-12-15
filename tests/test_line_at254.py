# -*- coding: utf-8 -*-
"""線AT254：hand trigger 手牌監視建模（回合開始/使用法術/捨棄）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _trig(text):
    return [b["trigger"] for b in C(text, "測試")["branches"]]


def _card(name, cost=5, branches=None, ctype="follower"):
    return {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}


def _watch(trigger, value=1):
    return [{"trigger": trigger, "condition_type": "none",
             "actions": [{"action_type": "cost_reduce_self",
                          "value": value}]}]


class TestCompileHandTriggers(unittest.TestCase):
    def test_hand_start_of_turn_phrases(self):
        for text in ("手牌中自己的回合開始時，此卡費用-1。",
                     "手牌中，我方回合開始時，此卡費用-1。",
                     "手牌中：當友方的回合開始時，此卡費用-1。"):
            self.assertEqual(_trig(text), ["hand_start_of_turn"], text)

    def test_hand_spell_played_phrases(self):
        for text in ("手牌中自己使用法術時，此卡費用-1。",
                     "手牌中，我方使用法術時，此卡費用-1。",
                     "手牌中：當友方使用法術時，此卡費用-1。"):
            self.assertEqual(_trig(text), ["hand_spell_played"], text)

    def test_hand_discarded_phrases(self):
        for text in ("手牌中自己捨棄手牌時，此卡費用-1。",
                     "手牌中，我方捨棄卡片時，此卡費用-1。"):
            self.assertEqual(_trig(text), ["hand_discarded"], text)

    def test_enemy_variants_still_suppressed(self):
        self.assertEqual(
            _trig("手牌中敵方回合開始時，此卡費用-1。"),
            ["hand_opp_start_of_turn"])  # BG255 已建模
        self.assertEqual(
            _trig("手牌中自己捨棄手牌時，此卡費用-1。"),
            ["hand_discarded"])
        # 裸句（場上監視未建模）維持抑制，不誤歸手牌
        self.assertEqual(_trig("自己捨棄手牌時，抽1張牌。"),
                         ["unsupported"])


class TestSimHandTriggers(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=254)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)],
                     [_card(f"敵牌{i}") for i in range(10)]]
        env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 8
        return env

    def test_hand_spell_played_only_on_spell(self):
        env = self._env()
        watcher = _card("監視者", 4, _watch("hand_spell_played"))
        env.hands[0] = [_card("法術", 1, ctype="spell"), watcher]
        self.assertTrue(env.step(0))
        self.assertEqual(env._effective_cost(watcher), 3)
        env2 = self._env()
        watcher2 = _card("監視者", 4, _watch("hand_spell_played"))
        env2.hands[0] = [_card("從者", 1), watcher2]
        self.assertTrue(env2.step(0))
        self.assertEqual(env2._effective_cost(watcher2), 4)

    def test_hand_start_of_turn_snapshot_before_draw(self):
        env = self._env()
        watcher = _card("監視者", 4, _watch("hand_start_of_turn"))
        drawn = _card("抽到的監視者", 4, _watch("hand_start_of_turn"))
        env.hands[0] = [watcher]
        env.decks[0] = env.decks[0] + [drawn]  # 抽牌取尾端
        env.active = 1
        self.assertTrue(env.step(158))  # 敵方結束回合 -> 我方開始
        self.assertEqual(env.active, 0)
        self.assertEqual(env._effective_cost(watcher), 3)
        # 本回合抽到的牌不在抽牌前快照內，不觸發
        _drawn = [c for c in env.hands[0]
                  if c.get("name") == "抽到的監視者"]
        self.assertEqual(len(_drawn), 1)
        self.assertEqual(env._effective_cost(_drawn[0]), 4)

    def test_hand_discarded_watcher_not_self(self):
        env = self._env()
        watcher = _card("監視者", 4, _watch("hand_discarded"))
        victim = _card("被捨棄者", 4, _watch("hand_discarded"))
        env.hands[0] = [watcher, victim]
        env._discard_card_at(0, 1)
        self.assertEqual(env._effective_cost(watcher), 3)
        # 被捨棄卡本身不收監視觸發（走 discarded 分支）
        self.assertEqual(env._effective_cost(victim), 4)
        self.assertFalse(any(c is victim for c in env.hands[0]))


if __name__ == "__main__":
    unittest.main()
