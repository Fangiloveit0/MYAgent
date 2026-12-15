# -*- coding: utf-8 -*-
"""線AL254：主戰者上限/回復/屏障。
來源：Cygames 官網 Battles https://shadowverse-wb.com/en/system/cardbattle/battle/
GameWith 屏障定義 https://gamewith.net/shadowverse-wb/69078
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _act(env, action):
    env.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [action]}]}},
        trigger="fanfare", owner=0)


class TestLeaderHp(unittest.TestCase):
    def test_heal_capped_at_max(self):
        env = _env(); env.hp = [19, 20]
        self.assertEqual(env._heal_leader(0, 5), 1)
        self.assertEqual(env.hp[0], 20)

    def test_gain_max_hp_raises_cap_and_hp(self):
        env = _env(); env.hp = [10, 20]
        _act(env, {"action_type": "gain_max_hp", "value": 5})
        self.assertEqual((env.hp[0], env.max_hp_leader[0]), (15, 25))
        self.assertEqual(env._heal_leader(0, 99), 10)
        self.assertEqual(env.hp[0], 25)

    def test_max_reduction_clamps_hp_not_lethal(self):
        env = _env()
        _act(env, {"action_type": "set_leader_max_hp",
                   "value": 1, "side": "opp"})
        self.assertEqual((env.hp[1], env.max_hp_leader[1]), (1, 1))
        env = _env(); env.hp = [20, 15]; env.max_hp_leader = [20, 21]
        _act(env, {"action_type": "halve_opp_max_hp", "value": 0})
        self.assertEqual((env.hp[1], env.max_hp_leader[1]), (10, 10))


class TestLeaderBarrier(unittest.TestCase):
    def test_grant_and_block_once(self):
        env = _env()
        _act(env, {"action_type": "gain_keyword",
                   "keyword": "barrier", "target": "my_leader"})
        self.assertTrue(env.leader_barrier[0])
        self.assertEqual(env._damage_leader(0, 7), 0)
        self.assertEqual(env.hp[0], 20)
        self.assertFalse(env.leader_barrier[0])
        self.assertEqual(env._damage_leader(0, 7), 7)
        self.assertEqual(env.hp[0], 13)

    def test_ability_zero_keeps_combat_zero_consumes(self):
        env = _env(); env.leader_barrier = [True, False]
        self.assertEqual(env._damage_leader(0, 0), 0)
        self.assertTrue(env.leader_barrier[0])
        self.assertEqual(env._damage_leader(0, 0, combat=True), 0)
        self.assertFalse(env.leader_barrier[0])

    def test_clone_preserves_barrier(self):
        env = _env(); env.leader_barrier = [True, False]
        clone = env.clone()
        self.assertEqual(clone.leader_barrier, [True, False])
        clone._damage_leader(0, 5)
        self.assertTrue(env.leader_barrier[0])

    def test_drain_face_blocked_no_heal(self):
        env = _env(); env.hp = [10, 20]
        env.leader_barrier = [False, True]
        atk = Follower({"name": "吸血者", "atk": 4, "hp": 4,
                        "keywords": ["drain", "storm"]})
        atk.can_attack = True; atk.can_face = True
        env.boards[0] = [atk]
        self.assertTrue(env.step(127))
        self.assertEqual(env.hp, [10, 20])
        self.assertFalse(env.leader_barrier[1])

    def test_compile_leader_barrier_phrase(self):
        out = C("入場曲 給予自己的主戰者【屏障】。", "測試卡")
        acts = [a for b in out["branches"]
                for a in b["actions"]]
        self.assertIn(
            {"action_type": "gain_keyword", "keyword": "barrier",
             "target": "my_leader"},
            [{k: a.get(k) for k in ("action_type", "keyword", "target")}
             for a in acts])


if __name__ == "__main__":
    unittest.main()
