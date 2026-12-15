# -*- coding: utf-8 -*-
"""線B253：六張生成法術「深淵」身分/效果（天劍除外，另線）。

舊版：天槍/天刀/天斧生成端缺 filter_type/cost -> 1費1/1
從者進場；天眼/天晶/天書雖法術型但 branches=[] 打出無效果。
官方身分：天槍90014330 1費指定己方未進化從者進化；
天刀90044330 2費捨棄/打出皆敵主戰1傷+己主戰回1；
天斧90074320 0費複製己方原費5+從者入手並-3費；
天眼90054330 1費抽2；天晶90034330 6費召喚魔手+信仰拆分；
天書90064320 1費破壞指定卡+再生成（己護符再打臉2）。
"""
import json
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

COSTS = {"天槍的深淵": 1, "天刀的深淵": 2, "天斧的深淵": 0,
         "天眼的深淵": 1, "天晶的深淵": 6, "天書的深淵": 1}


def _card(name, cost=1, atk=2, hp=2):
    return {"id": name, "name": name, "type": "follower",
            "cost": cost, "atk": atk, "hp": hp, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": []}}


def _env():
    env = SVHeadlessEnv([], [], seed=253)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _gen(env, name):
    return env._generated_card({
        "action_type": "add_to_hand", "source": "generated",
        "token_name": name, "value": 1})


class TestDepthsIdentity(unittest.TestCase):
    def test_all_six_are_spells_with_effects(self):
        env = _env()
        for name, cost in COSTS.items():
            gen = _gen(env, name)
            self.assertEqual(gen["type"], "spell", name)
            self.assertEqual(gen["cost"], cost, name)
            self.assertEqual((gen["atk"], gen["hp"]), (0, 0), name)
            self.assertTrue(
                gen["effects_v2"]["branches"], name)

    def test_override_generators_carry_filter(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            items = json.load(fh)["overrides"]
        seen = {}
        for it in items:
            for b in (it.get("effects") or {}).get("branches", []):
                for a in b.get("actions", []):
                    if (a.get("action_type") == "add_to_hand"
                            and a.get("token_name") in COSTS):
                        seen.setdefault(a["token_name"], []).append(a)
        for name, cost in COSTS.items():
            self.assertIn(name, seen)
            for a in seen[name]:
                self.assertEqual(a.get("filter_type"), "spell", name)
                self.assertEqual(a.get("generated_cost"), cost, name)
        # 天眼本體條目已補
        ids = {cid for it in items for cid in it.get("card_ids", [])}
        self.assertIn(90054330, ids)


class TestDepthsPlay(unittest.TestCase):
    def test_eye_draws_two_not_board(self):
        env = _env()
        env.hands[0] = [_gen(env, "天眼的深淵")]
        env.step(0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(env.cur_pp[0], 9)

    def test_blades_damage_heal_and_discard(self):
        env = _env()
        env.hp = [15, 20]
        env.hands[0] = [_gen(env, "天刀的深淵")]
        env.step(0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.hp, [16, 19])
        self.assertEqual(env.cur_pp[0], 8)
        gen = _gen(env, "天刀的深淵")
        env.execute_compiled_branches(
            gen, trigger="discarded", owner=0)
        self.assertEqual(env.hp, [17, 18])

    def test_crystals_summons_hand(self):
        env = _env()
        env.hands[0] = [_gen(env, "天晶的深淵")]
        env.step(0)
        self.assertEqual(
            [f.name for f in env.boards[0]], ["天晶的魔手"])
        self.assertEqual(env.cur_pp[0], 4)

    def test_lance_evolves_chosen(self):
        env = _env()
        target = Follower(_card("目標", atk=2, hp=2),
                          summon_sick=False)
        env.boards[0] = [target]
        gen = _gen(env, "天槍的深淵")
        env.execute_compiled_branches(
            gen, trigger="fanfare", owner=0, chosen_my=0)
        self.assertTrue(target.evolved)
        self.assertEqual((target.atk, target.hp), (4, 4))

    def test_axe_copies_big_follower_discounted(self):
        env = _env()
        target = Follower(_card("大從者", cost=6, atk=5, hp=5),
                          summon_sick=False)
        env.boards[0] = [target]
        gen = _gen(env, "天斧的深淵")
        env.execute_compiled_branches(
            gen, trigger="fanfare", owner=0, chosen_my=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["大從者"])
        self.assertEqual(env._effective_cost(env.hands[0][0]), 3)

    def test_tome_destroys_and_regenerates_spell(self):
        env = _env()
        victim = Follower(_card("敵從者"), summon_sick=False)
        env.boards[1] = [victim]
        gen = _gen(env, "天書的深淵")
        env.execute_compiled_branches(
            gen, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(len(env.hands[0]), 1)
        regen = env.hands[0][0]
        self.assertEqual(
            (regen["name"], regen["type"], regen["cost"]),
            ("天書的深淵", "spell", 1))
        self.assertTrue(regen["effects_v2"]["branches"])


if __name__ == "__main__":
    unittest.main()
