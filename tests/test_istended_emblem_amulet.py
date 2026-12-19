# -*- coding: utf-8 -*-
"""10954110 夷蘇丹忒VS茉爾契坎妲紋章：謝幕曲「卡片」含護符。

Nai 2026-12-18 回放實測：自己場上唯一謝幕曲卡是結晶護符
淵底上校（倒數3），回合結束紋章未觸發。根因 metric
my_last_words_board_count 與 random_my_follower 隨機池皆只認
從者。修復後護符計入條件、入隨機池、破壞觸發謝幕曲。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=7)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 10
    env.cur_pp = [0, 0]; env.max_pp = [10, 9]
    env.amulet_entities = [[], []]
    env.amulet_count = [0, 0]
    return env


def _lw_amulet():
    # 結晶護符形狀：謝幕曲回復主戰者2（驗觸發用）
    card = {"name": "淵底上校結晶", "type": "amulet", "cost": 2,
            "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "last_words",
                "actions": [{"action_type": "heal", "value": 2}]}],
                "keywords": [], "target_mode": "none"}}
    return {"card": card, "countdown": 3}


def _emblem_card():
    return {"name": "紋章：夷蘇丹忒VS茉爾契坎妲", "type": "spell",
            "cost": 0,
            "effects_v2": {"branches": [{
                "trigger": "end_of_turn",
                "condition_type": "threshold",
                "condition_metric": "my_last_words_board_count",
                "condition_op": ">=", "condition_threshold": 1,
                "actions": [
                    {"action_type": "destroy_follower", "value": 0,
                     "target": "random_my_follower",
                     "filter_keyword": "last_words"},
                    {"action_type": "destroy_follower", "value": 0,
                     "target": "random_opp_follower"}]}],
                "keywords": [], "target_mode": "none"}}


class TestIstendedEmblemAmulet(unittest.TestCase):
    def test_metric_counts_last_words_amulet(self):
        env = _env()
        env.amulet_entities[0] = [_lw_amulet()]
        self.assertEqual(
            env._metric("my_last_words_board_count", 0), 1)

    def test_metric_ignores_plain_amulet(self):
        env = _env()
        plain = _lw_amulet()
        plain["card"] = dict(plain["card"], effects_v2={
            "branches": [], "keywords": [], "target_mode": "none"})
        env.amulet_entities[0] = [plain]
        self.assertEqual(
            env._metric("my_last_words_board_count", 0), 0)

    def test_emblem_destroys_amulet_and_opp_follower(self):
        # 截圖局面：自己僅謝幕曲護符、敵方僅巴哈姆特
        env = _env()
        env.hp = [18, 12]
        env.amulet_entities[0] = [_lw_amulet()]
        env.amulet_count = [1, 0]
        env.boards[1] = [Follower({"name": "白銀巴哈姆特",
                                   "type": "follower", "cost": 9,
                                   "atk": 13, "hp": 13})]
        env.execute_compiled_branches(
            _emblem_card(), trigger="end_of_turn", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.hp[0], 20)  # 謝幕曲回復2觸發
        self.assertEqual(env.boards[1], [])  # 敵從者被破壞


if __name__ == "__main__":
    unittest.main()
