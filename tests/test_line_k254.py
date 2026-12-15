# -*- coding: utf-8 -*-
"""線K254：具名生成護符/倒數護符身分稽核守衛。

覆蓋 override 全部顯式具名護符生成（戰慄的海賊旗/新約黑白/
月影指環/神域的物證，召喚與入手兩路徑）與通用護符生成、
大地之魔片：倒數（實體+卡本體）、tribes、策動分支、
關鍵字同步、無 act 不入 pending_act、破壞後複本倒數保留。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=8)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _run(env, act):
    card = {"name": "來源", "type": "follower", "cost": 1,
            "atk": 1, "hp": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [act]}]}}
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


def _summon(name):
    return {"action_type": "summon_follower", "filter_type": "amulet",
            "token_name": name, "value": 0, "hp_value": 0,
            "secondary_value": 1, "side": "my"}


class TestSummonedAmulets(unittest.TestCase):
    # 名稱 -> (倒數, 費用 or None=不鎖, 分支 triggers)
    CASES = {
        "戰慄的海賊旗": (7, None, ["spell_played", "last_words"]),
        "新約‧黑之章": (1, 3, ["last_words"]),
        "新約‧白之章": (1, 3, ["last_words"]),
        "月影指環": (1, None, ["end_of_turn"]),
    }

    def test_summon_identity_countdown_branches(self):
        for name, (cd, cost, triggers) in self.CASES.items():
            with self.subTest(name=name):
                env = _env(); _run(env, _summon(name))
                self.assertEqual(len(env.amulet_entities[0]), 1)
                ent = env.amulet_entities[0][0]
                card = ent["card"]
                self.assertEqual(ent["countdown"], cd)
                # 卡本體同步印刷倒數（回手/複本不遺失）
                self.assertEqual(card["countdown"], cd)
                self.assertEqual(
                    card["effects_v2"]["countdown"], cd)
                self.assertEqual(card["type"], "amulet")
                self.assertEqual((card["atk"], card["hp"]), (0, 0))
                if cost is not None:
                    self.assertEqual(card["cost"], cost)
                self.assertEqual(
                    [b["trigger"] for b in
                     card["effects_v2"]["branches"]], triggers)
                # 無 act 分支不入策動佇列
                self.assertEqual(env.pending_act[0], [])

    def test_moon_ring_light_rune_synced(self):
        env = _env(); _run(env, _summon("月影指環"))
        card = env.amulet_entities[0][0]["card"]
        self.assertIn("light_rune", card["keywords"])
        self.assertTrue(card["light_rune"])
        self.assertTrue(card["effects_v2"]["light_rune"])

    def test_evidence_summon_act_and_tribes(self):
        env = _env(); _run(env, _summon("神域的物證"))
        ent = env.amulet_entities[0][0]
        self.assertEqual(ent["card"]["tribes"], [21])
        self.assertEqual(ent["evidence"], 1)
        self.assertEqual(
            [b["trigger"] for b in
             ent["card"]["effects_v2"]["branches"]], ["act"])
        self.assertEqual(len(env.pending_act[0]), 1)

    def test_destroyed_copy_keeps_countdown(self):
        env = _env(); _run(env, _summon("戰慄的海賊旗"))
        ent = env.amulet_entities[0][0]
        env._destroy_amulet_entity(0, ent)
        self.assertEqual(env.amulet_entities[0], [])
        chosen = [c for c in env.destroyed_cards[0]
                  if c.get("name") == "戰慄的海賊旗"]
        self.assertTrue(chosen)
        self.assertTrue(env._summon_graveyard_copy(chosen[0], 0))
        self.assertEqual(
            env.amulet_entities[0][0]["countdown"], 7)


class TestGeneratedAmuletToHand(unittest.TestCase):
    def test_named_countdown_amulets_to_hand(self):
        for name, cd in (("戰慄的海賊旗", 7), ("新約‧黑之章", 1),
                         ("新約‧白之章", 1), ("月影指環", 1)):
            with self.subTest(name=name):
                env = _env()
                _run(env, {"action_type": "add_to_hand",
                           "filter_type": "amulet",
                           "token_name": name, "value": 1})
                self.assertEqual(len(env.hands[0]), 1)
                c = env.hands[0][0]
                self.assertEqual(c["type"], "amulet")
                self.assertEqual((c["atk"], c["hp"]), (0, 0))
                self.assertEqual(c["countdown"], cd)
                self.assertTrue(c["effects_v2"]["branches"])
                # 打出後實體倒數正確、不進從者場
                self.assertTrue(env.step(0))
                self.assertEqual(env.boards[0], [])
                self.assertEqual(
                    env.amulet_entities[0][0]["countdown"], cd)

    def test_evidence_to_hand_act_tribes(self):
        env = _env()
        _run(env, {"action_type": "add_to_hand",
                   "token_name": "神域的物證", "value": 1})
        c = env.hands[0][0]
        self.assertEqual((c["type"], c["tribes"]), ("amulet", [21]))
        self.assertEqual(
            [b["trigger"] for b in c["effects_v2"]["branches"]],
            ["act"])

    def test_magic_sediment_identity(self):
        env = _env()
        _run(env, {"action_type": "add_to_hand",
                   "filter_type": "amulet",
                   "token_name": "大地之魔片", "value": 1})
        c = env.hands[0][0]
        self.assertEqual(c["tribes"], [8])
        self.assertTrue(c["is_earth_sigil"])
        self.assertTrue(c["effects_v2"]["is_earth_sigil"])

    def test_generic_amulet_zero_stats_countdown(self):
        env = _env()
        _run(env, {"action_type": "add_to_hand",
                   "filter_type": "countdown_amulet",
                   "token_name": "未知倒數護符", "value": 1,
                   "countdown": 3})
        c = env.hands[0][0]
        self.assertEqual(c["type"], "amulet")
        self.assertEqual((c["atk"], c["hp"]), (0, 0))
        self.assertEqual(c["countdown"], 3)


if __name__ == "__main__":
    unittest.main()
