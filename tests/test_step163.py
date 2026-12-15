# -*- coding: utf-8 -*-
"""Step163：牌堆中回合結束瞬念召喚（10904110 澤勒爾）。

舊 sim 無牌堆內觸發，『於牌堆中發動：自己回合結束時，已使用
原始消費含 1～8 全部則瞬念召喚自身』整段未寫入。修：新增
trigger deck_end_of_turn（action 158 只掃結束回合者自己牌堆
快照）＋ action summon_self_from_deck（身分比對移除真卡、
場滿留牌堆、召喚不觸發入場曲）。[近似] 15→14。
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
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def _zerael():
    return {"name": "間斷的輪迴‧澤勒爾", "type": "follower",
            "cost": 8, "atk": 6, "hp": 6, "keywords": ["intimidate"],
            "effects_v2": {"keywords": ["intimidate"], "branches": [
                {"trigger": "fanfare", "condition_type": "none",
                 "actions": [{"action_type": "dmg_follower",
                              "target": "chosen_opp_follower",
                              "value": 9}]},
                {"trigger": "deck_end_of_turn",
                 "condition_type": "used_costs_cover_1_to_8",
                 "condition_threshold": 1,
                 "actions": [{"action_type": "summon_self_from_deck",
                              "target": "self", "value": 1}]}]}}


def _env(used):
    env = SVHeadlessEnv([], [], seed=163)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[_zerael()], [{"name": "填充", "type": "spell",
                                 "cost": 1}]]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8; env.used_costs = [set(used), set()]
    return env


class Step163Test(unittest.TestCase):
    def test_summons_at_own_turn_end_when_costs_cover(self):
        env = _env(range(1, 9))
        env.step(158)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["間斷的輪迴‧澤勒爾"])
        self.assertEqual(env.decks[0], [])
        # 召喚不觸發入場曲（敵場無目標亦不報錯）、威懾常駐
        self.assertTrue(env.boards[0][0].intimidate)

    def test_no_summon_when_cost_missing(self):
        env = _env([1, 2, 3, 4, 5, 6, 7])  # 缺 8
        env.step(158)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.decks[0]), 1)

    def test_no_summon_on_opponent_turn_end(self):
        env = _env(range(1, 9))
        env.active = 1
        env.decks[0] = env.decks[0] + [{"name": "填充",
                                        "type": "spell", "cost": 1}]
        env.step(158)  # 敵方回合結束，只掃敵方牌堆
        self.assertEqual(env.boards[0], [])
        # 澤勒爾仍在牌堆（回合開始抽的是填充卡）
        self.assertEqual([c["name"] for c in env.decks[0]],
                         ["間斷的輪迴‧澤勒爾"])

    def test_board_full_stays_in_deck(self):
        env = _env(range(1, 9))
        env.boards[0] = [Follower(
            {"name": f"佔格{i}", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1}, summon_sick=False)
            for i in range(5)]
        env.step(158)
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual(len(env.decks[0]), 1)

    def test_two_copies_each_summon(self):
        env = _env(range(1, 9))
        env.decks[0] = [_zerael(), _zerael()]
        env.step(158)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertEqual(env.decks[0], [])

    def test_override_entry_written(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        entry = next(e for e in ov
                     if 10904110 in (e.get("card_ids") or []))
        branches = entry["effects"]["branches"]
        deck_br = [b for b in branches
                   if b["trigger"] == "deck_end_of_turn"]
        self.assertEqual(len(deck_br), 1)
        self.assertEqual(deck_br[0]["condition_type"],
                         "used_costs_cover_1_to_8")
        self.assertEqual(deck_br[0]["actions"][0]["action_type"],
                         "summon_self_from_deck")
        self.assertNotIn("[近似]", entry["reading_notes"])
        n = sum(1 for e in ov
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4


if __name__ == "__main__":
    unittest.main()
