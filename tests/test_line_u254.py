# -*- coding: utf-8 -*-
"""Line U254: silence vs evolve/super-evolve traits, keywords,
fanfare order. Principle (Step207 extension): silence removes
current abilities only; evolve-form keywords, super-evolve
system traits and Evolve/Super-Evolve branches gained after
silence still work, other printed branches stay silenced.
Super-evolve traits source: GAME Watch / GameWith guide
(+3/+3, Rush, 0 damage and cannot be destroyed by abilities
on own turn, pursuit 1 to leader, both triggers fire)."""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[{"name": "x", "type": "spell", "cost": 1}
                  for _ in range(10)]] * 2
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.turn = 7; env.hp = [20, 20]
    env.amulet_entities = [[], []]; env.emblems = [[], []]
    return env


def _card(branches=None):
    return {"name": "A", "type": "follower", "cost": 2,
            "atk": 2, "hp": 5, "keywords": ["ward"],
            "effects_v2": {
                "keywords": ["ward"],
                "evo_keywords": ["bane", "drain"],
                "target_mode": "none",
                "branches": branches if branches is not None else [
                    {"trigger": "evolve", "actions": [
                        {"action_type": "dmg_face",
                         "target": "opp_leader", "value": 2}]},
                    {"trigger": "super_evolve", "actions": [
                        {"action_type": "dmg_face",
                         "target": "opp_leader", "value": 3}]},
                    {"trigger": "last_words", "actions": [
                        {"action_type": "dmg_face",
                         "target": "opp_leader", "value": 5}]}]}}


def _f(card):
    f = Follower(card, summon_sick=False)
    f.can_attack = True; f.can_face = True
    f.entered_this_turn = False
    return f


class TestSilenceThenEvolve(unittest.TestCase):
    def test_evolve_branch_and_evo_keywords_fire(self):
        env = _env(); a = _f(_card()); a.silence()
        env.boards[0] = [a]
        env.step(117)
        self.assertEqual(env.hp[1], 18)
        self.assertFalse(a.ward)
        self.assertTrue(a.bane and a.drain)
        self.assertTrue(a.silenced)
        env.execute_compiled_branches(
            a.card_data, trigger="last_words", owner=0,
            self_follower=a)
        self.assertEqual(env.hp[1], 18)

    def test_super_evolve_both_branches_and_traits(self):
        env = _env(); a = _f(_card()); a.silence()
        env.boards[0] = [a]
        env.boards[1] = [_f({"name": "D", "type": "follower",
                              "cost": 4, "atk": 4, "hp": 4,
                              "keywords": []})]
        env.step(122)
        self.assertEqual(env.hp[1], 15)
        self.assertTrue(env._is_invincible(0, a))
        env.step(128)
        self.assertEqual(env.boards[0][0].hp, 8)
        self.assertEqual(env.hp[1], 14)

    def test_resilence_during_evolve_stops_later_branch(self):
        branches = [
            {"trigger": "evolve", "actions": [
                {"action_type": "silence", "target": "self"}]},
            {"trigger": "evolve", "actions": [
                {"action_type": "dmg_face",
                 "target": "opp_leader", "value": 2}]}]
        env = _env(); a = _f(_card(branches)); a.silence()
        env.boards[0] = [a]
        env.step(117)
        self.assertEqual(env.hp[1], 20)

    def test_fanfare_self_silence_order(self):
        branches = [
            {"trigger": "fanfare", "actions": [
                {"action_type": "silence", "target": "self"}]},
            {"trigger": "fanfare", "actions": [
                {"action_type": "dmg_face",
                 "target": "opp_leader", "value": 2}]}]
        env = _env(); a = _f(_card(branches))
        env.boards[0] = [a]
        env.execute_compiled_branches(
            a.card_data, trigger="fanfare", owner=0,
            self_follower=a)
        self.assertTrue(a.silenced)
        self.assertEqual(env.hp[1], 20)

    def test_temp_silence_super_evolve_expire_restores(self):
        env = _env(); a = _f(_card())
        env.boards[0] = [a]
        a.silence("until_end_of_turn")
        env.step(122)
        self.assertTrue(env._is_invincible(0, a))
        a.remove_temp_effects(own_turn_end=True)
        self.assertFalse(a.silenced)
        self.assertTrue(a.ward and a.bane)
        self.assertTrue(env._is_invincible(0, a))

    def test_super_then_silence_loses_traits(self):
        env = _env(); a = _f(_card())
        env.boards[0] = [a]
        env.step(122)
        a.silence()
        self.assertFalse(env._is_invincible(0, a))
        self.assertFalse(a.bane or a.drain or a.ward)


if __name__ == "__main__":
    unittest.main()
