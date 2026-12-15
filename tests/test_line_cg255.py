# -*- coding: utf-8 -*-
"""線CG255：墓地/已破壞/燒牌池 clone 只複製 list、條目共享。

池條目為不可變紀錄，離池路徑（墓地回收/亡者召還/
copy/summon_from_destroyed）先 dict() 複製；本檔驗證
clone 內離池與後續改寫不污染本體池。
"""
import os
import sys
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _act(action_type, value=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": 0, "keyword": "", "target": ""}
    act.update(extra)
    return act


def _card(name="卡", cost=2, atk=2, hp=2, ctype="follower", **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": ["ward"],
            "target": "none",
            "effects_v2": {"target_mode": "none",
                           "keywords": ["ward"], "branches": []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    dead = _card("戰死者", _entered_field=True)
    env.graveyard[0] = 1
    env.graveyard_cards[0] = [dead]
    env.destroyed_followers[0] = [dict(dead)]
    env.destroyed_cards[0] = [dict(dead)]
    env.burned_cards[0] = [_card("燒掉的牌")]
    return env


def _run(env, act):
    card = _card("法術", ctype="spell")
    card["effects_v2"]["branches"] = [
        {"trigger": "fanfare", "condition_type": "none",
         "condition_threshold": 0, "actions": [act]}]
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


class TestPoolCloneSharing(unittest.TestCase):
    def test_lists_independent_entries_shared(self):
        env = _env()
        c = env.clone()
        for name in ("graveyard_cards", "destroyed_followers",
                     "destroyed_cards", "burned_cards"):
            self.assertIsNot(getattr(c, name)[0],
                             getattr(env, name)[0], name)
            self.assertIs(getattr(c, name)[0][0],
                          getattr(env, name)[0][0], name)
        c.graveyard_cards[0].append(_card("新"))
        c.burned_cards[0].pop()
        self.assertEqual(len(env.graveyard_cards[0]), 1)
        self.assertEqual(len(env.burned_cards[0]), 1)

    def test_clone_reanimate_and_death_isolated(self):
        env = _env()
        c = env.clone()
        _run(c, _act("reanimate", 2, secondary_value=1))
        self.assertEqual([f.name for f in c.boards[0]], ["戰死者"])
        f = c.boards[0][0]
        f.apply_keyword("storm")
        f.atk = 99
        f.hp = 0
        c._cleanup_dead_followers(0)
        # clone 池新增登記，本體池長度與條目不變
        self.assertEqual(len(c.destroyed_followers[0]), 2)
        self.assertEqual(len(env.destroyed_followers[0]), 1)
        self.assertEqual(len(env.graveyard_cards[0]), 1)
        self.assertEqual(env.destroyed_followers[0][0]["atk"], 2)
        self.assertEqual(
            env.destroyed_followers[0][0]["keywords"], ["ward"])

    def test_clone_copy_from_destroyed_isolated(self):
        env = _env()
        c = env.clone()
        _run(c, _act("copy_from_destroyed", 1))
        self.assertEqual([x["name"] for x in c.hands[0]], ["戰死者"])
        got = c.hands[0][0]
        self.assertIsNot(got, env.destroyed_cards[0][0])
        got["atk"] = 99
        got["keywords"].append("storm")
        got["effects_v2"]["keywords"].append("storm")
        self.assertEqual(env.destroyed_cards[0][0]["atk"], 2)
        self.assertEqual(
            env.destroyed_cards[0][0]["keywords"], ["ward"])
        self.assertEqual(
            env.destroyed_cards[0][0]["effects_v2"]["keywords"],
            ["ward"])
        self.assertEqual(len(env.destroyed_cards[0]), 1)

    def test_clone_summon_destroyed_amulet_isolated(self):
        env = _env()
        amu = _card("破壞護符", ctype="amulet", atk=0, hp=0,
                    _entered_field=True)
        env.destroyed_cards[0].append(amu)
        c = env.clone()
        _run(c, _act("summon_from_destroyed", 1,
                     filter_type="amulet"))
        self.assertEqual(len(c.amulet_entities[0]), 1)
        ent = c.amulet_entities[0][0]
        self.assertIsNot(ent["card"], amu)
        c._destroy_amulet_entity(0, ent)
        self.assertEqual(len(c.destroyed_cards[0]), 3)
        self.assertEqual(len(env.destroyed_cards[0]), 2)

    def test_clone_graveyard_recovery_isolated(self):
        env = _env()
        c = env.clone()
        _run(c, _act("add_to_hand", 1, source="graveyard"))
        self.assertEqual([x["name"] for x in c.hands[0]], ["戰死者"])
        self.assertEqual(len(c.graveyard_cards[0]), 0)
        self.assertEqual(len(env.graveyard_cards[0]), 1)
        self.assertEqual(env.graveyard[0], 1)
        c.hands[0][0]["atk"] = 99
        self.assertEqual(env.graveyard_cards[0][0]["atk"], 2)

    def test_clone_discard_and_burn_isolated(self):
        env = _env()
        c = env.clone()
        c.hands[0] = [_card("捨棄者")]
        c._discard_card_at(0, 0)
        c.hands[0] = [_card(f"手{i}") for i in range(9)]
        c._draw_cards(0, 1)  # 滿手燒牌
        self.assertEqual(len(c.graveyard_cards[0]), 2)
        self.assertEqual(len(c.burned_cards[0]), 2)
        self.assertEqual(len(env.graveyard_cards[0]), 1)
        self.assertEqual(len(env.burned_cards[0]), 1)

    def test_two_clones_independent(self):
        env = _env()
        a, b = env.clone(), env.clone()
        _run(a, _act("add_to_hand", 1, source="graveyard"))
        self.assertEqual(len(a.graveyard_cards[0]), 0)
        self.assertEqual(len(b.graveyard_cards[0]), 1)
        _run(b, _act("reanimate", 2, secondary_value=1))
        self.assertEqual([f.name for f in b.boards[0]], ["戰死者"])
        self.assertEqual(env.boards[0], [])


if __name__ == "__main__":
    unittest.main()
