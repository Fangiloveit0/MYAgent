# -*- coding: utf-8 -*-
"""Step153：just_summoned_all（本次結算全部進場者，跨分支）
修陶醉的研究者爆能段守護只給第 3 張；just_added_hand 跨
evolve→super_evolve 保留驗證（羅弗拉德）；優雅的照護者
metric 計護符實體驗證。解除 3 筆 [近似]（36→33）。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

_OV = None


def _effects(name):
    global _OV
    if _OV is None:
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            _OV = json.load(fh)["overrides"]
    hit = [e for e in _OV if name in e["names"]]
    assert len(hit) == 1, name
    return hit[0]


def _env():
    env = SVHeadlessEnv([], [], seed=153)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _card(name, cost, atk=3, hp=3):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": _effects(name)["effects"]}


class Step153Test(unittest.TestCase):
    def test_enhance_ward_covers_all_three(self):
        env = _env()
        env.execute_compiled_branches(
            _card("陶醉的研究者", 6), trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 3)
        self.assertEqual([f.ward for f in env.boards[0]],
                         [True, True, True])

    def test_no_enhance_no_ward(self):
        env = _env(); env.cur_pp = [1, 10]  # 剩餘 PP 不足爆能差額 2
        env.execute_compiled_branches(
            _card("陶醉的研究者", 6), trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertEqual([f.ward for f in env.boards[0]],
                         [False, False])

    def test_just_summoned_still_latest_batch(self):
        # 劍王逐段授予不互染：基礎段 bane、爆能段 drain，
        # 第一張不得沾到 drain（just_summoned 語意不變）。
        env = _env()
        card = {"name": "合成劍王", "type": "follower", "cost": 5,
                "atk": 3, "hp": 3, "keywords": [],
                "effects_v2": {"branches": [
                    {"trigger": "fanfare",
                     "condition_type": "none",
                     "actions": [
                         {"action_type": "summon_follower",
                          "token_name": "士兵甲", "value": 2,
                          "hp_value": 2, "secondary_value": 1},
                         {"action_type": "gain_keyword",
                          "keyword": "bane",
                          "target": "just_summoned"}]},
                    {"trigger": "fanfare",
                     "condition_type": "enhance",
                     "condition_threshold": 7,
                     "actions": [
                         {"action_type": "summon_follower",
                          "token_name": "士兵乙", "value": 2,
                          "hp_value": 2, "secondary_value": 1},
                         {"action_type": "gain_keyword",
                          "keyword": "drain",
                          "target": "just_summoned"}]}]}}
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual(len(env.boards[0]), 2)
        first, second = env.boards[0]
        self.assertTrue(first.bane)
        self.assertFalse(first.drain)
        self.assertTrue(second.drain)
        self.assertFalse(second.bane)

    def test_super_evolve_reduces_only_copied(self):
        env = _env()
        env.decks[1] = [
            {"name": "敵卡%d" % i, "type": "follower", "cost": 5,
             "atk": 2, "hp": 2, "keywords": [],
             "effects_v2": {"branches": []}} for i in range(10)]
        env.hands[0] = [{"name": "原手牌", "type": "spell",
                         "cost": 3, "atk": 0, "hp": 0,
                         "keywords": [],
                         "effects_v2": {"branches": []}}]
        card = _card("佇天《倒吊人》‧羅弗拉德", 7, 4, 4)
        f = Follower(card); env.boards[0] = [f]
        env.execute_compiled_branches(
            card, trigger="evolve", owner=0, self_follower=f)
        self.assertEqual(len(env.hands[0]), 6)  # 原手牌全捨
        env.execute_compiled_branches(
            card, trigger="super_evolve", owner=0,
            self_follower=f)
        self.assertEqual(
            [env._effective_cost(c) for c in env.hands[0]],
            [4] * 6)

    def test_elegant_sitter_metric_counts_amulet(self):
        env = _env()
        env.execute_compiled_branches(
            _card("優雅的照護者", 2, 2, 2), trigger="fanfare",
            owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(
            env._metric("my_board_original_cost_1_count", 0, {}),
            1)
        # 再加 1 張 1 費從者湊滿 2，進化回復 2
        env.boards[0].append(Follower(
            {"name": "一費從者", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": [],
             "effects_v2": {"branches": []}}))
        env.hp[0] = 15
        env.execute_compiled_branches(
            _card("優雅的照護者", 2, 2, 2), trigger="evolve",
            owner=0)
        self.assertEqual(env.hp[0], 17)

    def test_approx_count_31(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        n = sum(1 for e in ov
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清3筆；原 Step157 再清3筆；原 Step156 再清7筆；原 Step155 再清3筆；原 Step154 再清 2 筆
        for name in ("陶醉的研究者", "佇天《倒吊人》‧羅弗拉德",
                     "優雅的照護者"):
            self.assertNotIn("[近似]",
                             _effects(name)["reading_notes"])


if __name__ == "__main__":
    unittest.main()
