# -*- coding: utf-8 -*-
"""線AD254：回手/暫奪/永久奪取狀態保留稽核。

結論（實測）：回手以原卡回手不保留進化/增益/受傷；
永久奪取同實例保留狀態；暫時奪取原標 needs_llm 且
sim 無歸還，本線補 duration=until_end_of_turn 回合
結束歸還。未知：WB 官方通則未查到暫奪場滿處置與
被奪者回手歸屬條文，場滿保守保留標記再試、回手
維持現行回控制者手牌，待 Nai/官方確認。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower
from compile_effects_llm import compile_card_rule_based


def _env():
    e = SVHeadlessEnv([], [], seed=254)
    e.hands = [[], []]; e.decks = [[], []]; e.active = 0
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]; e.hp = [20, 20]
    return e


def _follower():
    f = Follower({"id": "1", "name": "x", "type": "follower",
                  "cost": 2, "atk": 2, "hp": 3, "keywords": [],
                  "effects_v2": {"branches": []}},
                 summon_sick=False)
    f.evolved = True; f.atk = 5; f.hp = 1; f.max_hp = 5
    return f


def _act(e, action, owner=0):
    e.execute_compiled_branches(
        {"name": "s", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [action]}]}},
        trigger="fanfare", owner=owner, chosen_opp=0)


class TestAD254(unittest.TestCase):
    def test_temp_steal_compile(self):
        for t in ("直到回合結束為止，奪取1個敵方從者的操控權。",
                  "本回合中，奪取1個敵方從者的操控權。",
                  "奪取1個敵方從者的操控權，直到回合結束為止。"):
            r = compile_card_rule_based(
                {"name": "x", "type": "follower", "cost": 3,
                 "skill_text": "【入場曲】" + t})
            self.assertFalse(r["needs_llm"], t)
            a = r["branches"][0]["actions"][0]
            self.assertEqual(a["action_type"], "steal_follower")
            self.assertEqual(a["duration"], "until_end_of_turn")

    def test_temp_steal_returns_state_kept(self):
        e = _env(); f = _follower(); e.boards = [[], [f]]
        _act(e, {"action_type": "steal_follower",
                 "target": "chosen_opp_follower",
                 "duration": "until_end_of_turn"})
        self.assertEqual(e.boards[0], [f])
        e.step(158)
        self.assertEqual(e.boards[1], [f])
        self.assertEqual((f.atk, f.hp, f.evolved), (5, 1, True))
        self.assertIsNone(f.temp_steal_return_to)

    def test_permanent_steal_no_return(self):
        e = _env(); f = _follower(); e.boards = [[], [f]]
        _act(e, {"action_type": "steal_follower",
                 "target": "chosen_opp_follower"})
        e.step(158)
        self.assertEqual(e.boards[0], [f])

    def test_bounce_resets_state(self):
        e = _env(); f = _follower(); e.boards = [[], [f]]
        _act(e, {"action_type": "bounce_follower",
                 "target": "chosen_opp_follower"})
        self.assertEqual(e.boards[1], [])
        self.assertEqual(len(e.hands[1]), 1)
        self.assertEqual((e.hands[1][0]["atk"],
                          e.hands[1][0]["hp"]), (2, 3))


if __name__ == "__main__":
    unittest.main()
