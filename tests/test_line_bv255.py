# -*- coding: utf-8 -*-
"""線BV255：copy-on-draw clone 等價/隔離。

clone 牌堆只複製 list、卡 dict 共享；離堆（抽/燒/檢索/
拉怪/瞬念召喚）與牌堆內觸發/buff_deck 先深複製，分支改寫
（含巢狀 keywords/tribes/effects_v2）不污染本體。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _card(name, cost=2, atk=2, hp=2, branches=None):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": atk, "hp": hp, "keywords": ["ward"],
            "tribes": [1],
            "effects_v2": {"target_mode": "none",
                           "keywords": ["ward"],
                           "branches": branches or []}}


def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[_card(f"甲{i}") for i in range(10)],
                 [_card(f"乙{i}") for i in range(10)]]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.turn = 6
    return env


def _src(actions):
    return _card("來源", branches=[{
        "trigger": "fanfare", "condition_type": "none",
        "actions": actions}])


class TestCopyOnDraw(unittest.TestCase):
    def test_clone_shares_deck_dicts_list_independent(self):
        env = _env(); c = env.clone()
        self.assertIs(c.decks[0][-1], env.decks[0][-1])
        c.decks[0].pop(); c.rng.shuffle(c.decks[1])
        self.assertEqual(len(env.decks[0]), 10)
        self.assertEqual([x["name"] for x in env.decks[1]],
                         [f"乙{i}" for i in range(10)])

    def test_draw_copy_isolated_nested(self):
        env = _env(); c = env.clone()
        drawn = c._draw_cards(0, 1)[0]
        drawn["atk"] = 99; drawn["keywords"].append("storm")
        drawn["tribes"].append(9)
        drawn["effects_v2"]["keywords"].append("storm")
        orig = env.decks[0][-1]
        self.assertEqual((orig["atk"], orig["keywords"],
                          orig["tribes"],
                          orig["effects_v2"]["keywords"]),
                         (2, ["ward"], [1], ["ward"]))
        self.assertIsNot(drawn, orig)

    def test_two_clones_draw_equivalent(self):
        env = _env()
        a, b = env.clone(), env.clone()
        da = [x["name"] for x in a._draw_cards(0, 3)]
        db = [x["name"] for x in b._draw_cards(0, 3)]
        self.assertEqual(da, db)
        self.assertEqual(len(env.decks[0]), 10)
        self.assertEqual(env.hands[0], [])

    def test_burn_copy_isolated(self):
        env = _env(); c = env.clone()
        c.hands[0] = [_card(f"手{i}") for i in range(9)]
        c._draw_cards(0, 1)
        burned = c.burned_cards[0][-1]
        burned["keywords"].append("storm"); burned["atk"] = 99
        self.assertEqual(env.decks[0][-1]["keywords"], ["ward"])
        self.assertEqual(env.decks[0][-1]["atk"], 2)

    def test_tutor_and_summon_from_deck_isolated(self):
        env = _env(); c = env.clone()
        c.execute_compiled_branches(
            _src([{"action_type": "tutor", "value": 1}]),
            trigger="fanfare", owner=0)
        self.assertEqual(len(c.hands[0]), 1)
        c.hands[0][0]["keywords"].append("storm")
        self.assertTrue(all("storm" not in x["keywords"]
                            for x in env.decks[0]))
        c.execute_compiled_branches(
            _src([{"action_type": "summon_from_deck", "value": 1}]),
            trigger="fanfare", owner=0)
        f = c.boards[0][-1]
        f.card_data["keywords"].append("storm")
        f.card_data["tribes"].append(9)
        self.assertTrue(all("storm" not in x["keywords"]
                            and 9 not in x["tribes"]
                            for x in env.decks[0]))

    def test_buff_deck_in_clone_not_pollute_parent(self):
        env = _env(); c = env.clone()
        c.execute_compiled_branches(
            _src([{"action_type": "buff_deck_followers",
                   "value": 2, "secondary_value": 2}]),
            trigger="fanfare", owner=0)
        self.assertTrue(all(x["atk"] == 4 for x in c.decks[0]))
        self.assertTrue(all(x["atk"] == 2 for x in env.decks[0]))
        drawn = c._draw_cards(0, 1)[0]
        self.assertEqual(drawn["atk"], 4)

    def test_deck_end_trigger_copy_on_write(self):
        env = _env()
        z = _card("瞬念", branches=[{
            "trigger": "deck_end_of_turn",
            "condition_type": "none",
            "actions": [{"action_type": "summon_self_from_deck",
                         "target": "self", "value": 1}]}])
        env.decks[0] = [z]
        c = env.clone(); c.step(158)
        self.assertEqual([f.name for f in c.boards[0]], ["瞬念"])
        self.assertEqual(env.decks[0], [z])
        self.assertEqual(env.boards[0], [])
        c.boards[0][0].card_data["keywords"].append("storm")
        self.assertEqual(z["keywords"], ["ward"])


if __name__ == "__main__":
    unittest.main()
