# -*- coding: utf-8 -*-
"""Step209 Nai確認：奧義進化計數/信仰獎勵/奪取連携/土印合併。"""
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
    env = SVHeadlessEnv([], [], seed=209)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _src(actions):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": actions}], "keywords": [],
                "target_mode": "none"}}


def _f(name):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": 2, "hp": 2, "keywords": []},
                    summon_sick=False)


class TestNaiConfirm(unittest.TestCase):
    def test_steal_counts_rally_own_side(self):
        env = _env()
        env.boards[1] = [_f("敵從者")]
        env.execute_compiled_branches(_src([{
            "action_type": "steal_follower",
            "target": "chosen_opp_follower"}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.rally_count, [1, 0])
        self.assertEqual([f.name for f in env.boards[0]],
                         ["敵從者"])

    def test_faith_insufficient_no_reward(self):
        env = _env(); env.faith_count = [3, 0]
        env.execute_compiled_branches(_src([
            {"action_type": "gain_faith", "value": -10},
            {"action_type": "add_to_hand", "value": 1,
             "token_name": "天槍的深淵"}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 3)
        self.assertEqual(env.hands[0], [])
        env.faith_count = [10, 0]
        env.execute_compiled_branches(_src([
            {"action_type": "gain_faith", "value": -10},
            {"action_type": "add_to_hand", "value": 1,
             "token_name": "天槍的深淵"}]),
            trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["天槍的深淵"])

    def test_earth_sigil_merge_13_plus_1(self):
        env = _env()
        env._adjust_earth_sigils(0, 13)
        self.assertEqual(env.earth_sigils[0], 13)
        env._adjust_earth_sigils(0, 1)
        self.assertEqual(env.earth_sigils[0], 14)
        self.assertEqual(len(env.amulet_entities[0]), 1)


    def test_skybound_only_while_in_hand(self):
        env = _env(); env.turn = 9; env.evolve_count = [2, 0]
        card = env._stamp_skybound(
            {"name": "奧義卡", "type": "follower", "cost": 5,
             "atk": 5, "hp": 5}, 0)
        env.hands[0] = [card]
        self.assertEqual(
            env._metric("skybound_count", 0, card), 9)
        env.evolve_count[0] += 1  # 在手期間進化 +1
        self.assertEqual(
            env._metric("skybound_count", 0, card), 10)
        # 離手後進化不計：回手重新戳記
        env.evolve_count[0] += 3
        back = env._stamp_skybound(card, 0)
        self.assertEqual(
            env._metric("skybound_count", 0, back), 9)


if __name__ == "__main__":
    unittest.main()
