# -*- coding: utf-8 -*-
"""線H15：倒數護符稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=15)
    env.hands = [[], []]; env.decks = [[], []]; env.boards = [[], []]
    env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.hp = [20, 20]
    return env


def _amulet(name, cd, branches=None):
    return {"name": name, "type": "amulet", "cost": 2, "atk": 0,
            "hp": 0, "keywords": [],
            "effects_v2": {"branches": branches or [],
                           "keywords": [], "target_mode": "none",
                           "countdown": cd}}


class _DB:
    def card_to_feature_vector(self, c):
        import numpy as np
        return np.zeros(24, dtype=np.float32)


class TestH15(unittest.TestCase):
    def test_card_countdown_text_and_guard(self):
        cd = SVHeadlessEnv._card_countdown
        self.assertEqual(cd({"skill_text": "【倒數_2】【謝幕曲】抽1"}), 2)
        self.assertEqual(
            cd({"skill_text": "【カウントダウン_3】"}), 3)
        # 引用他卡倒數不誤判本卡倒數
        self.assertIsNone(cd({"skill_text": "召喚倒數2的護符"}))
        self.assertIsNone(
            cd({"skill_text": "使倒數護符的倒數回合數-1"}))
        self.assertIsNone(cd({"countdown": True}))
        self.assertIsNone(cd({"countdown": 2.9}))
        self.assertEqual(cd({"countdown": "3"}), 3)
        self.assertEqual(cd({"effects_v2": {"countdown": -1},
                             "skill_text": "【倒數_2】"}), 2)

    def test_adjust_zero_does_not_expire(self):
        env = _env()
        card = _amulet("零倒數", 0, [{"trigger": "last_words",
            "actions": [{"action_type": "draw", "value": 1}]}])
        env.amulet_entities[0] = [{"card": card, "countdown": 0}]
        env.amulet_count[0] = 1
        env.decks[0] = [_amulet("牌", None)]
        src = {"name": "零調整", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{"trigger": "fanfare",
                   "actions": [{"action_type": "adjust_countdown",
                                "value": 0,
                                "filter_name": "零倒數"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.hands[0], [])
        # 負調整歸零仍正常破壞+謝幕曲
        src["effects_v2"]["branches"][0]["actions"][0]["value"] = -1
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(len(env.hands[0]), 1)

    def test_adjust_zero_emblem_kept(self):
        env = _env()
        emb = {"name": "紋章：零", "type": "amulet", "countdown": 0,
               "effects_v2": {"branches": [], "is_emblem": True}}
        env.emblems[0] = [emb]
        src = {"name": "零調整", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{"trigger": "fanfare",
                   "actions": [{"action_type": "adjust_countdown",
                                "value": 0,
                                "filter_name": "紋章"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.emblems[0], [emb])

    def test_hand_countdown_feature_by_field(self):
        env = _env()
        env.hands[0] = [_amulet("倒數三", 3),
                        {"name": "普通護符", "type": "amulet",
                         "cost": 1, "effects_v2": {"branches": []}},
                        {"name": "從者", "type": "follower", "cost": 1,
                         "atk": 1, "hp": 1, "countdown": 2,
                         "effects_v2": {"branches": []}}]
        _g, hand, _mb, _ob, _ids = env.encode_structured_state(_DB())
        self.assertEqual(float(hand[0, 22]), 1.0)
        self.assertEqual(float(hand[1, 22]), 0.0)
        self.assertEqual(float(hand[2, 22]), 0.0)


if __name__ == "__main__":
    unittest.main()
