# -*- coding: utf-8 -*-
"""Step199 大批：pending 分配傷害併入＋三線稽核修正。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, atk=2, hp=5, **kw):
    d = {"name": name, "type": "follower", "cost": 2,
         "atk": atk, "hp": hp, "keywords": []}
    d.update(kw)
    return d


def _env():
    env = SVHeadlessEnv([], [], seed=199)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    return env


def _act(env, action, owner=0, card=None, self_f=None):
    src = card or {"name": "來源", "type": "spell", "cost": 3}
    src = dict(src)
    src["effects_v2"] = {"branches": [{
        "trigger": "fanfare", "actions": [action]}],
        "keywords": [], "target_mode": "none"}
    env.execute_compiled_branches(
        src, trigger="fanfare", owner=owner, self_follower=self_f)


class TestDistributeImmune(unittest.TestCase):
    def test_immune_allocates_one(self):
        env = _env()
        imm = Follower(_card("免傷", 1, 5), summon_sick=False)
        imm.immune_damage = True
        env.boards[1] = [imm, Follower(_card("一般", 1, 2),
                                       summon_sick=False)]
        _act(env, {"action_type": "distribute_damage", "value": 3,
                   "target": "all_opp_followers"})
        self.assertEqual([(f.name, f.hp) for f in env.boards[1]],
                         [("免傷", 5)])  # 一般吃 2 死亡

    def test_immune_leader_remainder(self):
        env = _env()
        imm = Follower(_card("免傷", 1, 5), summon_sick=False)
        imm.immune_damage = True
        env.boards[1] = [imm]
        _act(env, {"action_type": "distribute_damage", "value": 3,
                   "target": "all_opp_followers_and_leader"})
        self.assertEqual(env.hp[1], 18)


class TestSimultaneousAoE(unittest.TestCase):
    def test_damaged_trigger_after_all_damage(self):
        env = _env()
        a = _card("A", 2, 5, effects_v2={"branches": [{
            "trigger": "follower_damaged", "actions": [{
                "action_type": "buff_follower", "value": 0,
                "secondary_value": 3,
                "target": "all_my_followers"}]}],
            "keywords": []})
        env.boards[1] = [Follower(a, summon_sick=False),
                         Follower(_card("B", 1, 2), summon_sick=False)]
        _act(env, {"action_type": "dmg_all_opp", "value": 3,
                   "target": "all_opp_followers"})
        # B 同時吃 3 死亡，A 受傷後才 +0/+3：5-3+3=5
        self.assertEqual([(f.name, f.hp) for f in env.boards[1]],
                         [("A", 5)])


class TestHpZeroCleanup(unittest.TestCase):
    def test_negative_heal_cleans_up(self):
        env = _env()
        env.boards[0] = [Follower(_card("M", 3, 2), summon_sick=False)]
        _act(env, {"action_type": "heal", "value": -5,
                   "target": "chosen_my_follower"})
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.graveyard[0], 1)

    def test_swap_zero_hp_cleans_up(self):
        env = _env()
        f = Follower(_card("W", 0, 5, keywords=["ward"]),
                     summon_sick=False)
        env.boards[0] = [f]
        _act(env, {"action_type": "swap_atk_hp", "value": 0,
                   "target": "self"}, card=_card("W", 0, 5), self_f=f)
        self.assertEqual(env.boards[0], [])


class TestKeywordLifecycle(unittest.TestCase):
    def test_innate_ambush_lost_then_temp_expires(self):
        f = Follower(_card("潛", keywords=["ambush"]),
                     summon_sick=False)
        f.lose_ambush()
        f.apply_keyword("ambush", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ambush)

    def test_innate_ward_removed_then_temp_expires(self):
        f = Follower(_card("守", keywords=["ward"]),
                     summon_sick=False)
        f.remove_keyword("ward")
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ward)

    def test_temp_silence_restores_expired_temp(self):
        f = Follower(_card("X"), summon_sick=False)
        f.apply_keyword("ward", "until_end_of_turn")
        f.silence(duration="until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ward)
        self.assertEqual(f.temp_keywords, [])

    def test_permanent_duration_registers(self):
        f = Follower(_card("X"), summon_sick=False)
        f.apply_keyword("ward", "permanent")
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

    def test_evo_flag_double_attack(self):
        env = _env()
        f = Follower(_card("E", effects_v2={
            "evo_double_attack": True, "branches": []}),
            summon_sick=False)
        env._apply_evo_form(f)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)
        f.apply_keyword("double_attack", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)

    def test_copy_perm_storm_can_attack(self):
        env = _env()
        f = Follower(_card("S"), summon_sick=False)
        f.entered_this_turn = False
        f.apply_keyword("storm")
        env.boards[0] = [f]
        _act(env, {"action_type": "copy_follower", "value": 1,
                   "target": "chosen_my_follower"})
        self.assertEqual(len(env.boards[0]), 2)
        clone = env.boards[0][1]
        self.assertTrue(clone.can_attack)
        self.assertTrue(clone.can_face)


class TestZoneActions(unittest.TestCase):
    def test_copy_to_hand_no_target_noop(self):
        env = _env()
        _act(env, {"action_type": "copy_to_hand", "value": 1,
                   "target": "chosen_my_follower",
                   "filter_cost_min": 5})
        self.assertEqual(env.hands[0], [])

    def test_discard_both_counts(self):
        env = _env()
        env.hands = [[_card("a")], [_card("b")]]
        _act(env, {"action_type": "discard_hand", "value": 1,
                   "target": "both_players"})
        self.assertEqual(env.last_discarded_count, [1, 1])
        # 敵方單獨捨棄：計數重置不累積舊值
        env.hands = [[], [_card("c")]]
        _act(env, {"action_type": "discard_hand", "value": 1,
                   "target": "opp_leader"})
        self.assertEqual(env.last_discarded_count[1], 1)

    def test_buff_hand_clone_isolation(self):
        env = _env()
        env.hands[0] = [_card("H", 2, 2)]
        clone = env.clone()
        _act(clone, {"action_type": "buff_hand_follower", "value": 2,
                     "secondary_value": 2, "target": ""})
        self.assertEqual(clone.hands[0][0]["atk"], 4)
        self.assertEqual(env.hands[0][0]["atk"], 2)


if __name__ == "__main__":
    unittest.main()
