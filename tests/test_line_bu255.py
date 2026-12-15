# -*- coding: utf-8 -*-
"""線BU255：自己使用護符/從者（卡）時監視建模。

原缺口：compile「自己使用護符時」落 unsupported、「自己使用
從者卡時」無標記、手牌中版誤歸 fanfare；sim 場上從者/護符
card_played 分派未帶 context_follower（使其…目標解析不到）。
修法比照 11004110 紋章前例：card_played/hand_card_played +
event_filter_type。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, ctype="follower", cost=1, branches=None):
    return {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}


def _watch(ftype, actions, trigger="card_played"):
    return {"trigger": trigger, "condition_type": "none",
            "event_filter_type": ftype, "actions": actions}


_DRAW = [{"action_type": "draw", "value": 1}]


class CompileTest(unittest.TestCase):
    def _trig(self, text):
        r = C(text)
        return ([(b.get("trigger"), b.get("event_filter_type"))
                 for b in r["branches"]], r.get("needs_llm"))

    def test_amulet_and_follower_watchers(self):
        for text, want in (
                ("當自己使用護符卡時，抽取1張卡片。",
                 ("card_played", "amulet")),
                ("自己使用護符時，抽取1張卡片。",
                 ("card_played", "amulet")),
                ("當自己使用從者卡時，抽取1張卡片。",
                 ("card_played", "follower")),
                ("自己使用從者時，抽取1張卡片。",
                 ("card_played", "follower")),
                ("我方使用護符卡時，抽取1張卡片。",
                 ("card_played", "amulet")),
                ("使用護符時，抽取1張卡片。",
                 ("card_played", "amulet")),
                ("當自己使用法術卡時，抽取1張卡片。",
                 ("spell_played", None)),
                ("手牌中，當自己使用護符卡時，抽取1張卡片。",
                 ("hand_card_played", "amulet")),
                ("手牌中自己使用從者時，抽取1張卡片。",
                 ("hand_card_played", "follower"))):
            got, needs = self._trig(text)
            self.assertEqual(got, [want], text)
            self.assertFalse(needs, text)

    def test_opp_watchers_stay_unsupported(self):
        # BJ255 已建模敵方護符/從者；法術卡仍 unsupported
        for text, want in (("敵方使用護符卡時，抽取1張卡片。",
                            "opp_card_played"),
                           ("敵方使用從者卡時，抽取1張卡片。",
                            "opp_card_played"),
                           ("敵方使用法術卡時，抽取1張卡片。",
                            "unsupported")):
            got, needs = self._trig(text)
            self.assertEqual(got[0][0], want, text)
            self.assertEqual(needs, want == "unsupported", text)


class SimTest(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=255)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)],
                     [_card(f"敵牌{i}") for i in range(10)]]
        env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 8
        return env

    def test_board_amulet_watcher_only_on_amulet(self):
        env = self._env()
        env.boards[0] = [Follower(_card(
            "監視者", branches=[_watch("amulet", _DRAW)]))]
        env.hands[0] = [_card("小從者"), _card("小法術", "spell"),
                        _card("小護符", "amulet")]
        env.step(0)          # 打出從者：不觸發
        self.assertEqual(len(env.hands[0]), 2)
        env.step(0)          # 打出法術：不觸發
        self.assertEqual(len(env.hands[0]), 1)
        env.step(0)          # 打出護符：抽1
        self.assertEqual(len(env.hands[0]), 1)

    def test_board_follower_watcher_grants_entered(self):
        env = self._env()
        env.boards[0] = [Follower(_card("監視者", branches=[_watch(
            "follower",
            [{"action_type": "gain_keyword", "keyword": "ward",
              "target": "entered_follower"}])]))]
        env.hands[0] = [_card("小護符", "amulet"), _card("新從者")]
        env.step(0)          # 護符：不觸發
        env.step(0)          # 從者：使其獲得守護
        new = [f for f in env.boards[0]
               if f.card_data["name"] == "新從者"][0]
        self.assertTrue(new.ward)

    def test_hand_amulet_watcher(self):
        env = self._env()
        hand = _card("手牌監視", branches=[_watch(
            "amulet",
            [{"action_type": "cost_reduce_self", "value": 1}],
            trigger="hand_card_played")])
        env.hands[0] = [_card("小從者"), _card("小護符", "amulet"),
                        hand]
        env.step(0)          # 從者：不觸發
        self.assertEqual(env._effective_cost(hand), 1)
        env.step(0)          # 護符：費用-1
        self.assertEqual(env._effective_cost(hand), 0)


if __name__ == "__main__":
    unittest.main()
