# -*- coding: utf-8 -*-
"""Step360：莉安托絲進化文修正＋信仰/PP 儀器＋多指定信仰補位。

官方進化前僅入場曲+信仰；守護與回合結束信仰-10 為進化後。
補位僅信仰差 1 達門檻時排 1 張自己護符。儀器 metrics-only。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
import numpy as np  # noqa: E402
import shared_model as sm  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

_OV = None


def _effects(name):
    global _OV
    if _OV is None:
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            _OV = json.load(fh)["overrides"]
    hit = [e for e in _OV if name in e["names"]]
    assert len(hit) == 1, name
    return hit[0]["effects"]


def _env():
    env = SVHeadlessEnv([], [], seed=360)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 10
    return env


def _liantosi(env, evolved=False):
    card = {"name": "古老天書‧莉安托絲", "type": "follower",
            "cost": 9, "atk": 9, "hp": 9, "keywords": [],
            "effects_v2": _effects("古老天書‧莉安托絲")}
    me = Follower(card, summon_sick=False)
    env.boards[0] = [me]
    if evolved:
        me.evolved = True
        env._apply_evo_form(me)
    return card, me


def _amulet(name, cost=2):
    return {"card": {"name": name, "type": "amulet",
                     "cost": cost, "atk": 0, "hp": 0,
                     "keywords": []},
            "countdown": None}


def _f(name, atk, hp):
    return Follower({"name": name, "type": "follower",
                     "cost": 2, "atk": atk, "hp": hp,
                     "keywords": []}, summon_sick=False)


class LiantosiEvoTest(unittest.TestCase):
    def test_base_no_ward_no_end_trigger(self):
        env = _env(); env.faith_count = [12, 0]
        card, me = _liantosi(env)
        self.assertFalse(me.ward)
        env.execute_compiled_branches(
            card, trigger="end_of_turn", owner=0,
            self_follower=me)
        self.assertEqual(env.faith_count[0], 12)
        self.assertEqual(env.hands[0], [])
        self.assertEqual(env.faith_completions[0], 0)

    def test_evolved_ward_and_end_trigger(self):
        env = _env(); env.faith_count = [12, 0]
        card, me = _liantosi(env, evolved=True)
        self.assertTrue(me.ward)
        env.execute_compiled_branches(
            card, trigger="end_of_turn", owner=0,
            self_follower=me)
        self.assertEqual(env.faith_count[0], 2)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["天書的深淵"])
        self.assertEqual(env.faith_completions[0], 1)

    def test_super_evolved_inherits(self):
        env = _env(); env.faith_count = [10, 0]
        card, me = _liantosi(env)
        me.evolved = True; me.super_evolved = True
        env._apply_evo_form(me)
        self.assertTrue(me.ward)
        env.execute_compiled_branches(
            card, trigger="end_of_turn", owner=0,
            self_follower=me)
        self.assertEqual(env.faith_count[0], 0)
        self.assertEqual(len(env.hands[0]), 1)


class FaithFillTest(unittest.TestCase):
    def _setup(self, faith):
        env = _env(); env.faith_count = [faith, 0]
        env.emblems[0] = [{"name": "信仰：古老天書‧莉安托絲",
                           "is_faith": True,
                           "faith_source_id": 10664120}]
        card, me = _liantosi(env)
        env.boards[1] = [_f("敵A", 5, 5), _f("敵B", 4, 4),
                         _f("敵C", 3, 3)]
        env.amulet_entities[0] = [_amulet("己護符", cost=2)]
        return env, card, me

    def test_fill_own_amulet_at_faith_9(self):
        env, card, me = self._setup(9)
        # 第一指定敵A（chosen_opp=0），補位應排己護符
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0,
            self_follower=me, chosen_opp=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(len(env.boards[1]), 1)

    def test_no_fill_at_faith_8(self):
        env, card, me = self._setup(8)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0,
            self_follower=me, chosen_opp=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.boards[1], [])

    def test_no_fill_at_faith_10(self):
        env, card, me = self._setup(10)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0,
            self_follower=me, chosen_opp=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)


class InstrumentTest(unittest.TestCase):
    def test_peak_and_completion_counters(self):
        env = _env()
        src = {"name": "來源", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare",
                   "condition_type": "none",
                   "actions": [{"action_type": "gain_faith",
                                "value": 7}]}], "keywords": [],
                   "target_mode": "none"}}
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0)
        self.assertEqual(env.faith_peak[0], 7)
        src["effects_v2"]["branches"][0]["actions"] = [
            {"action_type": "gain_faith", "value": -5}]
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 2)
        self.assertEqual(env.faith_peak[0], 7)
        self.assertEqual(env.faith_completions[0], 1)
        clone = env.clone()
        self.assertEqual(clone.faith_peak, env.faith_peak)
        self.assertEqual(clone.faith_completions,
                         env.faith_completions)

    def test_pp_waste_and_liantosi_first_target(self):
        env = _env(); env.cur_pp = [4, 10]
        env.hands[0] = [{"name": "小怪", "type": "follower",
                         "cost": 2, "atk": 1, "hp": 1}]
        mask = np.zeros(246); mask[0] = 1.0
        m = {}
        sm.record_faith_pp_decision(m, env, 0, 158, mask)
        self.assertEqual(m["pp_end_turns"], 1)
        self.assertEqual(m["pp_waste_end"], 1)
        self.assertEqual(m["pp_waste_pp_sum"], 4.0)
        # 費用不足不計浪費
        env.cur_pp = [1, 10]; m2 = {}
        sm.record_faith_pp_decision(m2, env, 0, 158, mask)
        self.assertEqual(m2.get("pp_waste_end", 0), 0)
        # 莉安托絲信仰>=9 首指自己護符
        env.faith_count = [9, 0]
        env.hands[0] = [{"name": "古老天書‧莉安托絲",
                         "card_id": 10664120,
                         "type": "follower", "cost": 9}]
        env.amulet_entities[0] = [_amulet("己護符")]
        m3 = {}
        sm.record_faith_pp_decision(m3, env, 0, 8, mask)
        self.assertEqual(m3["faith_liantosi_plays_ge9"], 1)
        self.assertEqual(
            m3["faith_liantosi_first_own_amulet"], 1)
        m4 = {}
        sm.record_faith_pp_decision(m4, env, 0, 2, mask)
        self.assertEqual(m4["faith_liantosi_plays_ge9"], 1)
        self.assertEqual(
            m4.get("faith_liantosi_first_own_amulet", 0), 0)

    def test_format_monitor_faith_pp(self):
        s = sm.format_search_distill_monitor({
            "faith_games": 10, "faith_peak_avg": 6.5,
            "faith_peak_ge5_rate": 0.6,
            "faith_peak_ge10_rate": 0.2,
            "faith_completions": 3,
            "faith_completions_per_game": 0.3,
            "faith_liantosi_plays_ge9": 4,
            "faith_liantosi_first_own_amulet_rate": 0.25,
            "pp_waste_end": 30, "pp_end_turns": 100,
            "pp_waste_rate": 0.3, "pp_waste_avg_pp": 2.5})
        self.assertIn("信仰局10", s)
        self.assertIn("PP浪費30/100", s)


if __name__ == "__main__":
    unittest.main()
