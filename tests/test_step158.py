# -*- coding: utf-8 -*-
"""Step158：蛻變的波流 10853310 超進化解禁回合抽牌減費。

官方日文：手札1枚をデッキに戻し2枚引く。超進化可能ターン
ならそれらのコスト-1。「それら」=抽到的2張，非返回牌堆者
（舊筆記誤讀且未寫條件）。修法：draw 動作登記
_last_added_hand，覆寫加 super_evolve_unlocked 條件分支
cost_reduce_hand target=just_added_hand；just_added 比對改
身分，避免同名同費既有手牌被誤減。[近似] 18 筆不變
（返回指定仍為費用最高啟發式）。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _effects():
    path = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        ov = json.load(fh)["overrides"]
    hit = [e for e in ov if "蛻變的波流" in e["names"]]
    assert len(hit) == 1
    return hit[0]["effects"]


def _run(owner, turn):
    env = SVHeadlessEnv([], [], seed=158)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = owner; env.cur_pp = [10, 10]
    env.max_pp = [10, 10]; env.hp = [20, 20]
    env.ep = [2, 2]; env.sep = [2, 2]; env.turn = turn
    keep = {"name": "留手", "type": "follower", "cost": 1,
            "atk": 1, "hp": 1, "keywords": []}
    back = {"name": "返回", "type": "follower", "cost": 9,
            "atk": 9, "hp": 9, "keywords": []}
    env.hands[owner] = [keep, back]
    env.decks[owner] = [
        {"name": "牌%d" % i, "type": "follower", "cost": 3,
         "atk": 3, "hp": 3, "keywords": []} for i in range(5)]
    card = {"name": "蛻變的波流", "type": "spell", "cost": 2,
            "keywords": [], "effects_v2": _effects()}
    env.execute_compiled_branches(
        card, trigger="fanfare", owner=owner)
    return env, keep


class Step158Test(unittest.TestCase):
    def _check(self, owner, turn, reduced):
        env, keep = _run(owner, turn)
        hand = env.hands[owner]
        self.assertEqual(len(hand), 3)  # 留手 + 抽2
        self.assertIn("返回",
                      [c["name"] for c in env.decks[owner]])
        self.assertEqual(keep.get("cost_reduction", 0), 0)
        drawn = [c for c in hand if c["name"] != "留手"]
        self.assertEqual(len(drawn), 2)
        for c in drawn:
            self.assertEqual(c.get("cost_reduction", 0),
                             1 if reduced else 0)

    def test_first_player_turn7_reduced(self):
        self._check(0, 7, True)

    def test_first_player_turn6_not_reduced(self):
        self._check(0, 6, False)

    def test_second_player_turn6_reduced(self):
        self._check(1, 6, True)

    def test_second_player_turn5_not_reduced(self):
        self._check(1, 5, False)

    def test_just_added_identity_not_equality(self):
        env, _keep = _run(0, 3)
        same = {"name": "同卡", "type": "follower", "cost": 3,
                "atk": 3, "hp": 3, "keywords": []}
        added = dict(same)
        env.hands[0] = [same, added]
        env._last_added_hand = [added]
        card = {"name": "測試", "type": "spell", "cost": 1,
                "keywords": [], "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": "none",
                    "actions": [{
                        "action_type": "cost_reduce_hand",
                        "target": "just_added_hand",
                        "value": 1}]}]}}
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        # 減費以 dict 複本寫回手牌，檢查手牌實例本身。
        self.assertEqual(
            env.hands[0][0].get("cost_reduction", 0), 0)
        self.assertEqual(
            env.hands[0][1].get("cost_reduction", 0), 1)

    def test_opp_draw_does_not_register(self):
        env, _keep = _run(0, 3)
        env._last_added_hand = []
        env.decks[1] = [{"name": "敵牌", "type": "follower",
                         "cost": 2, "atk": 2, "hp": 2,
                         "keywords": []}]
        card = {"name": "測試", "type": "spell", "cost": 1,
                "keywords": [], "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": "none",
                    "actions": [{
                        "action_type": "draw",
                        "target": "opp_leader", "value": 1}]}]}}
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env._last_added_hand, [])
        self.assertEqual(len(env.hands[1]), 1)


if __name__ == "__main__":
    unittest.main()
