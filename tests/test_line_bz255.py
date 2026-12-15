# -*- coding: utf-8 -*-
"""線BZ255：倒數護符使用監視。

查證：WB 卡片三大類型為從者/法術/護符，倒數是護符的
關鍵字（非獨立類型）；sim _normalized_card_type 將
type=3/countdown_amulet 正規化為 amulet，出牌 card_played
分派已涵蓋。缺口在 compile：「使用護符（卡）時」原一律
unsupported 漏發，手牌版甚至誤歸 fanfare 打出即發。
修：card_played/hand_card_played + event_filter_type=
amulet（含倒數）；明示「倒數護符」者 filter=
countdown_amulet，只認帶倒數者。敵方/雙方/任何玩家版
sim 無分派，維持 unsupported 抑制。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def branches(text):
    return C(text, "測試", "follower").get("branches", [])


def trig_filt(text):
    return [(b.get("trigger"), b.get("event_filter_type"))
            for b in branches(text)]


def _card(name, typ, branches=None, **extra):
    card = {"id": name, "name": name, "type": typ, "cost": 1,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _play(played, filt):
    """場上監視者 card_played+filter 抽1，打出 played 後回手牌數。"""
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[played], []]
    env.decks = [[_card("牌庫%d" % i, "follower")
                  for i in range(20)]] * 2
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    watcher = _card("監視者", "follower", branches=[{
        "trigger": "card_played", "condition_type": "none",
        "event_filter_type": filt,
        "actions": [{"action_type": "draw", "value": 1}]}])
    env.boards[0] = [Follower(watcher)]
    assert env.step(0)
    return len(env.hands[0])


class TestCompileAmuletWatcher(unittest.TestCase):
    def test_amulet_watcher_includes_countdown(self):
        for text in ("當自己使用護符卡時，抽1張牌。",
                     "自己使用護符時，抽1張牌。",
                     "使用護符卡時，抽1張牌。",
                     "我方使用護符卡時，抽1張牌。",
                     "友方使用護符卡時，抽1張牌。"):
            self.assertEqual(trig_filt(text),
                             [("card_played", "amulet")], text)

    def test_countdown_only_watcher(self):
        self.assertEqual(
            trig_filt("當自己使用倒數護符卡時，抽1張牌。"),
            [("card_played", "countdown_amulet")])

    def test_hand_watcher_not_fanfare(self):
        self.assertEqual(
            trig_filt("手牌中，當自己使用護符卡時，"
                      "這張卡片的消費-1。"),
            [("hand_card_played", "amulet")])
        self.assertEqual(
            trig_filt("手牌中自己使用倒數護符時，"
                      "這張卡片的消費-1。"),
            [("hand_card_played", "countdown_amulet")])

    def test_enemy_both_any_suppressed(self):
        # 敵方使用護符卡已由 CF255 建模 opp_card_played
        for text in ("雙方使用護符卡時，抽1張牌。",
                     "任何玩家使用護符卡時，抽1張牌。"):
            self.assertEqual([t for t, _ in trig_filt(text)],
                             ["unsupported"], text)


class TestSimAmuletWatcher(unittest.TestCase):
    def test_countdown_amulet_fires_amulet_watcher(self):
        # 打出後手牌 1（抽1補回）= 監視發動；法術/從者不發=0
        self.assertEqual(_play(_card("倒數護符", "countdown_amulet",
                                     countdown=3), "amulet"), 1)
        self.assertEqual(_play(_card("倒數護符", 3, countdown=3),
                               "amulet"), 1)
        self.assertEqual(_play(_card("普通護符", "amulet"),
                               "amulet"), 1)
        self.assertEqual(_play(_card("法術", "spell"), "amulet"), 0)
        self.assertEqual(_play(_card("從者", "follower"),
                               "amulet"), 0)

    def test_countdown_filter_only_countdown(self):
        self.assertEqual(
            _play(_card("倒數護符", "countdown_amulet", countdown=3),
                  "countdown_amulet"), 1)
        self.assertEqual(_play(_card("普通護符", "amulet"),
                               "countdown_amulet"), 0)


if __name__ == "__main__":
    unittest.main()
