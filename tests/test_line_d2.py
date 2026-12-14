# -*- coding: utf-8 -*-
"""線D2：牌庫+手牌增益疊加還原、同名生成複製身分。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=204)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _src(act):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [act]}],
                "keywords": [], "target_mode": "none"}}


class TestDeckHandBuffRestore(unittest.TestCase):
    def test_stacked_buff_restores_original(self):
        env = _env()
        env.decks[0] = [{"name": "兵", "type": "follower",
                         "cost": 2, "atk": 2, "hp": 2,
                         "keywords": [],
                         "effects_v2": {"branches": [],
                                        "keywords": []}}]
        env.execute_compiled_branches(_src({
            "action_type": "buff_deck_followers",
            "value": 2, "secondary_value": 2}),
            trigger="fanfare", owner=0)
        env.hands[0] = [env.decks[0].pop()]  # 抽入手
        self.assertEqual((env.hands[0][0]["atk"],
                          env.hands[0][0]["hp"]), (4, 4))
        env.execute_compiled_branches(_src({
            "action_type": "buff_hand_follower",
            "value": 3, "secondary_value": 3}),
            trigger="fanfare", owner=0)
        self.assertEqual((env.hands[0][0]["atk"],
                          env.hands[0][0]["hp"]), (7, 7))
        restored = env._reset_cost_mods(env.hands[0][0])
        self.assertEqual((restored["atk"], restored["hp"]),
                         (2, 2))


class TestSameNameGenerated(unittest.TestCase):
    def test_copy_cost_class_stats(self):
        env = _env()
        src = {"name": "寸裂的盜匪", "type": "follower",
               "cost": 3, "class_id": 6, "atk": 3, "hp": 2,
               "keywords": [],
               "effects_v2": {"branches": [{
                   "trigger": "last_words", "actions": []}],
                   "keywords": []}}
        gen = env._generated_card(
            {"token_name": "寸裂的盜匪"}, src)
        self.assertEqual((gen["cost"], gen["class_id"],
                          gen["atk"], gen["hp"]), (3, 6, 3, 2))
        self.assertEqual(
            len(gen["effects_v2"]["branches"]), 1)

    def test_add_to_deck_same_name(self):
        env = _env()
        card = {"name": "步履《愚者》‧琳庫露",
                "type": "follower", "cost": 4, "class_id": 6,
                "atk": 3, "hp": 3, "keywords": ["rush"],
                "effects_v2": {"branches": [{
                    "trigger": "super_evolve", "actions": [{
                        "action_type": "add_to_deck",
                        "token_name": "步履《愚者》‧琳庫露",
                        "value": 10}]}],
                    "keywords": ["rush"]}}
        env.execute_compiled_branches(
            card, trigger="super_evolve", owner=0)
        self.assertEqual(len(env.decks[0]), 10)
        self.assertTrue(all(
            c["cost"] == 4 and c["class_id"] == 6
            and c["atk"] == 3 for c in env.decks[0]))


if __name__ == "__main__":
    unittest.main()
