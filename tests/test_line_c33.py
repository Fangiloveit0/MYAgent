# -*- coding: utf-8 -*-
"""線C33 encode 熱路徑優化（行為不變）。

鎖定：手牌 16-23 通道數值、分支觸發原地變更即時反映、
指紋失效、倒數型別判定、奧義計數、費用快路徑、
write_feature_vector 缺欄位 fallback、護符列編碼。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
from module_1_database import CardDatabase  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def card(**kw):
    c = {"id": "9001", "name": "x", "cost": 3, "atk": 2, "hp": 3,
         "type": 1, "class_id": "0", "keywords": ["ward"],
         "effects": {"draw": 1},
         "effects_v2": {"keywords": [], "branches": [
             {"trigger": "fusion", "actions": []},
             {"trigger": "act", "actions": []}]}}
    c.update(kw)
    return c


def env_with(hand, turn=7, evo=2):
    env = SVHeadlessEnv(seed=1)
    env.turn = turn
    env.evolve_count = [evo, 0]
    env.hands = [hand, []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.amulet_entities = [[], []]
    return env


DB = CardDatabase.__new__(CardDatabase)


class TestC33(unittest.TestCase):
    def test_hand_channels(self):
        c = card(fused_count=3, spellboost_count=4,
                 _skybound_base=1)
        g, hand, my_b, opp_b, _ids = env_with([c]).encode_structured_state(DB)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        row = hand[0]
        self.assertAlmostEqual(float(row[0]), 0.3)
        self.assertAlmostEqual(float(row[16]), 8 / 15)
        self.assertAlmostEqual(float(row[17]), 3 / 5)
        self.assertEqual(float(row[18]), 1.0)
        self.assertEqual(float(row[19]), 0.0)
        self.assertAlmostEqual(float(row[20]), 0.2)  # 線LJ255 sb/20
        self.assertEqual(float(row[21]), 1.0)
        self.assertEqual(float(row[22]), 0.0)
        self.assertEqual(float(row[23]), 1.0)

    def test_branch_mutation_reflected(self):
        c = card()
        env = env_with([c])
        self.assertEqual(float(env.encode_structured_state(DB)[1][0, 19]), 0.0)
        c["effects_v2"]["branches"].append(
            {"trigger": "enhance", "actions": []})
        self.assertEqual(float(env.encode_structured_state(DB)[1][0, 19]), 1.0)
        c["effects_v2"]["branches"] = []
        row = env.encode_structured_state(DB)[1][0]
        self.assertEqual((float(row[18]), float(row[21])), (0.0, 0.0))

    def test_fingerprint_invalidation(self):
        c = card()
        env = env_with([c])
        env.encode_structured_state(DB)
        c["effects"]["draw"] = 3
        row = env.encode_structured_state(DB)[1][0]
        self.assertAlmostEqual(float(row[9]), 1.0)
        c["atk"] = 6
        row = env.encode_structured_state(DB)[1][0]
        self.assertAlmostEqual(float(row[1]), 0.5)

    def test_countdown_types(self):
        cases = [
            ({"type": 3}, 1.0),
            ({"type": "countdown_amulet"}, 1.0),
            ({"type": 2, "countdown": 2}, 1.0),
            ({"type": "amulet", "countdown_value": 0}, 1.0),
            ({"type": "護符", "skill_text": "【倒數_2】"}, 1.0),
            ({"type": 2}, 0.0),
            ({"type": "amulet"}, 0.0),
            ({"type": 1, "countdown": 2}, 0.0),
            ({"type": "follower", "countdown": 2}, 0.0),
            ({"type": 4}, 0.0),
            ({"type": " AMULET ", "countdown": 1}, 1.0),
            ({"type": 2.0, "countdown": 1}, 1.0),
        ]
        for kw, want in cases:
            with self.subTest(kw=kw):
                env = env_with([card(**kw)])
                row = env.encode_structured_state(DB)[1][0]
                self.assertEqual(float(row[22]), want)

    def test_skybound_frozen_and_plain(self):
        env = env_with([card(_skybound_frozen=12), card(id="9002")])
        hand = env.encode_structured_state(DB)[1]
        self.assertAlmostEqual(float(hand[0, 16]), 12 / 15)
        self.assertAlmostEqual(float(hand[1, 16]), 9 / 15)

    def test_effective_cost_paths(self):
        env = env_with([])
        plain = card()
        self.assertEqual(env._effective_cost(plain), 3)
        plain["cost_reduction"] = 1
        self.assertEqual(env._effective_cost(plain), 2)
        plain["cost_reduction_temp"] = 5
        self.assertEqual(env._effective_cost(plain), 0)
        del plain["cost_reduction"], plain["cost_reduction_temp"]
        plain["_set_cost"] = 1
        self.assertEqual(env._effective_cost(plain), 1)
        del plain["_set_cost"]
        plain["spellboost_count"] = 9
        self.assertEqual(env._effective_cost(plain), 3)
        self.assertEqual(env._effective_cost(card(cost=None)), 0)
        self.assertEqual(env._effective_cost(card(cost="x")), 0)
        self.assertEqual(env._effective_cost(card(cost=True)), 1)
        self.assertNotIn("_eff_cost_guard", plain)

    def test_write_feature_missing_fields(self):
        f = Follower(card(), summon_sick=False)
        f.ward = True
        vec = f.to_feature_vector()
        self.assertEqual(float(vec[6]), 1.0)
        g = Follower.__new__(Follower)
        for name in Follower.__slots__:
            try:
                setattr(g, name, getattr(f, name))
            except AttributeError:
                pass
        del g.barrier, g.acted_this_turn, g.triple_attack
        vec2 = g.to_feature_vector()
        self.assertTrue(np.array_equal(vec, vec2))

    def test_amulet_board_row(self):
        env = env_with([])
        env.amulet_entities = [[{"card": card(cost=12), "countdown": 3,
                                 "evidence": 5, "earth_sigils": 15,
                                 "acted_this_turn": True}], []]
        my_b = env.encode_structured_state(DB)[2]
        self.assertAlmostEqual(float(my_b[0, 0]), 1.0)
        self.assertAlmostEqual(float(my_b[0, 3]), 0.5)
        self.assertEqual(float(my_b[0, 16]), 1.0)
        self.assertAlmostEqual(float(my_b[0, 17]), 4 / 11)
        self.assertAlmostEqual(float(my_b[0, 18]), 0.5)
        self.assertAlmostEqual(float(my_b[0, 19]), 1.0)
        self.assertEqual(float(my_b[0, 20]), 1.0)


if __name__ == "__main__":
    unittest.main()
