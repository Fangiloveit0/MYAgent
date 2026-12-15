# -*- coding: utf-8 -*-
"""線C2：tutor 抽牌語意 + 捨棄全部快照。"""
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
    env = SVHeadlessEnv([], [], seed=204)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.drawn_this_turn = [0, 0]
    return env


def _src(act):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [act]}],
                "keywords": [], "target_mode": "none"}}


def _deck_card(name="檢索目標"):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 2, "keywords": []}


class TestTutorDraw(unittest.TestCase):
    def test_counts_as_draw(self):
        env = _env()
        env.decks[0] = [_deck_card()]
        env.boards[0] = [Follower(
            {"name": "抽牌監視", "type": "follower", "cost": 2,
             "atk": 2, "hp": 2, "keywords": [],
             "effects_v2": {"branches": [{
                 "trigger": "card_drawn", "actions": [{
                     "action_type": "dmg_face", "value": 1,
                     "target": "opp_leader"}]}],
                 "keywords": []}}, summon_sick=False)]
        env.execute_compiled_branches(_src({
            "action_type": "tutor", "value": 1,
            "counts_as_draw": True}), trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["檢索目標"])
        self.assertEqual(env.drawn_this_turn[0], 1)
        self.assertEqual(env.hp[1], 19)

    def test_counts_as_draw_full_hand_burns(self):
        env = _env()
        env.hands[0] = [_deck_card(f"手{i}") for i in range(9)]
        env.decks[0] = [_deck_card()]
        env.execute_compiled_branches(_src({
            "action_type": "tutor", "value": 1,
            "counts_as_draw": True}), trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual([c["name"] for c in env.burned_cards[0]],
                         ["檢索目標"])
        self.assertEqual(env.decks[0], [])
        # 線AB254：燒牌計入本回合抽牌（貪婪含滿手破壞）
        self.assertEqual(env.drawn_this_turn[0], 1)

    def test_add_to_hand_tutor_not_draw(self):
        env = _env()
        env.hands[0] = [_deck_card(f"手{i}") for i in range(9)]
        env.decks[0] = [_deck_card()]
        env.execute_compiled_branches(_src({
            "action_type": "tutor", "value": 1}),
            trigger="fanfare", owner=0)
        self.assertEqual(len(env.decks[0]), 1)  # 滿手不取不燒
        self.assertEqual(env.burned_cards[0], [])
        self.assertEqual(env.drawn_this_turn[0], 0)


class TestDiscardSnapshot(unittest.TestCase):
    def test_discard_all_no_rediscard_added(self):
        env = _env()
        # 被捨時加回 1 張到手牌的卡
        env.hands[0] = [
            {"name": "加回者", "type": "follower", "cost": 9,
             "atk": 1, "hp": 1, "keywords": [],
             "effects_v2": {"branches": [{
                 "trigger": "discarded", "actions": [{
                     "action_type": "add_to_hand", "value": 1,
                     "token_name": "授予天刀"}]}],
                 "keywords": []}},
            _deck_card("普通")]
        env.execute_compiled_branches(_src({
            "action_type": "discard_hand", "value": 9}),
            trigger="fanfare", owner=0)
        names = [c["name"] for c in env.hands[0]]
        self.assertNotIn("加回者", names)
        self.assertNotIn("普通", names)
        self.assertEqual(len(names), 1)  # 加回的卡留手牌不重捨


if __name__ == "__main__":
    unittest.main()
