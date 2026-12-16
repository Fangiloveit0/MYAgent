# -*- coding: utf-8 -*-
"""線LM255：被斬殺機率評估（Nai 2026-12-16 明示）。

公開場攻/策動/進化確定傷害 + 對手牌型先驗手牌超幾何；
獎勵解場/守護/回復降機率，懲罰留場攻>=血量結束回合。
截圖實例：敵場 5/6超進化+5/4+1/1+5/1 總攻16、我血10、
只換一隻結束回合 PP剩2，下回合被斬。
"""
import os, sys, types, unittest
from math import comb
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from tests.test_line_lf255 import (  # noqa: E402
    _card, _env, _prior, _act, BURN, STORM, REMOVAL, WARD, HEAL)
import opponent_model as om  # noqa: E402


def _screenshot_env(**kw):
    env = _env(opp_board=[(5, 6, []), (5, 4, []),
                          (1, 1, []), (5, 1, [])],
               my_hp=10, **kw)
    env.boards[1][0].super_evolved = True
    env.boards[1][0].evolved = True
    return env


class ScreenshotTest(unittest.TestCase):
    def test_board16_vs_hp10_probability_one(self):
        env = _screenshot_env(my_hand=[dict(REMOVAL)])
        env.cur_pp = [2, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3), (STORM, 3)))
        self.assertEqual(r["board_atk"], 16)
        self.assertEqual(r["probability"], 1.0)
        self.assertGreaterEqual(r["guaranteed_damage"], 16)

    def test_defense_actions_improve_phi_despite_saturation(self):
        prior = _prior((BURN, 3), (STORM, 3))
        base = _screenshot_env(my_hand=[dict(REMOVAL)])
        phi_base = om.strategic_potential(base, 0, prior)
        # 解掉 5/6：場攻 16->11 機率仍飽和，邊際獎勵仍正
        removed = _env(opp_board=[(5, 4, []), (1, 1, []),
                                  (5, 1, [])], my_hp=10)
        self.assertGreater(
            om.strategic_potential(removed, 0, prior), phi_base)
        # 鋪守護 / 回復同理
        warded = _screenshot_env(my_board=[(2, 6, ["ward"])])
        self.assertGreater(
            om.strategic_potential(warded, 0, prior), phi_base)
        healed = _screenshot_env()
        healed.hp = [15, 20]
        self.assertGreater(
            om.strategic_potential(healed, 0, prior), phi_base)
        # 解乾淨到場攻<血量且無手牌威脅：機率歸零
        clean = _env(opp_board=[(1, 1, [])], my_hp=10)
        clean.ep = [0, 0]; clean.sep = [0, 0]
        self.assertEqual(om.opponent_lethal_probability(
            clean, 0, _prior())["probability"], 0.0)

    def test_end_turn_leaving_lethal_board_penalized(self):
        prior = _prior((BURN, 3))
        removal2 = dict(REMOVAL, cost=2)
        before = _screenshot_env(my_hand=[removal2])
        before.cur_pp = [2, 0]  # PP剩2可打2費解牌
        phi_before = om.strategic_potential(before, 0, prior)
        after = _screenshot_env(my_hand=[dict(removal2)])
        after.cur_pp = [2, 8]
        after.active = 1  # 已結束回合輪到對手
        for f in after.boards[1]:
            f.can_attack = True
            f.can_face = True
        threat = om.threat_assessment(after, 0, prior)
        self.assertGreater(threat["missed_defense_risk"], 0)
        self.assertLess(threat["phi"], phi_before)
        self.assertLess(om.strategic_bonus(
            phi_before, threat["phi"]), 0)
        # 無剩餘PP或無防守牌：不扣 missed-defense
        spent = _screenshot_env(my_hand=[dict(removal2)])
        spent.cur_pp = [0, 8]; spent.active = 1
        for f in spent.boards[1]:
            f.can_attack = True; f.can_face = True
        self.assertEqual(om.threat_assessment(
            spent, 0, prior)["missed_defense_risk"], 0.0)


class HypergeometricTest(unittest.TestCase):
    def test_burn_probability_formula(self):
        # 場攻6 + 直傷4 = 血10；先驗3張直傷、未見池40、
        # 手牌下回合6張，至少一張直傷機率為超幾何
        env = _env(opp_board=[(6, 6, [])], my_hp=10,
                   opp_hand_n=5, opp_deck_n=35)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3)))
        expected = 1 - comb(37, 6) / comb(40, 6)
        self.assertAlmostEqual(r["probability"], expected,
                               places=4)
        self.assertTrue(r["prior_known"])
        self.assertEqual(r["sources"][0]["name"], "直傷法術")

    def test_seen_copies_deducted(self):
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        env.entered_name_counts[1] = {"直傷法術": 3}
        r = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3)))
        self.assertEqual(r["probability"], 0.0)

    def test_pp_constraint_and_extra_pp(self):
        # 直傷8費：對手 max_pp6 下回合7PP付不起；
        # 後攻額外PP未用則8PP付得起
        big_burn = _card(9, "大直傷", cost=8, ctype="spell",
                         branches=[_act("dmg_face", value=4)])
        env = _env(opp_board=[(6, 6, [])], my_hp=10,
                   opp_max_pp=6)
        env.ep = [0, 0]; env.sep = [0, 0]
        env.extra_pp_used = [True, True]
        self.assertEqual(om.opponent_lethal_probability(
            env, 0, _prior((big_burn, 3)))["probability"], 0.0)
        env.extra_pp_used = [True, False]
        r = om.opponent_lethal_probability(
            env, 0, _prior((big_burn, 3)))
        self.assertEqual(r["pp_next"], 8)
        self.assertGreater(r["probability"], 0.0)

    def test_never_peeks_opp_hand_identity(self):
        prior = _prior((BURN, 3), (STORM, 3))
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        r1 = om.opponent_lethal_probability(env, 0, prior)
        env.hands[1] = [dict(BURN) for _ in range(5)]
        env.decks[1] = [dict(STORM) for _ in range(25)]
        r2 = om.opponent_lethal_probability(env, 0, prior)
        self.assertEqual(r1["probability"], r2["probability"])
        self.assertEqual(r1["expected_damage"],
                         r2["expected_damage"])

    def test_prior_unknown_lower_bound_only(self):
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(env, 0, None)
        self.assertFalse(r["prior_known"])
        self.assertEqual(r["probability"], 0.0)
        self.assertIn("先驗未知", om.opp_lethal_label(r))
        env2 = _env(opp_board=[(11, 6, [])], my_hp=10)
        self.assertEqual(om.opponent_lethal_probability(
            env2, 0, None)["probability"], 1.0)


class PublicDamageTest(unittest.TestCase):
    def test_ward_blocks_board_but_not_direct(self):
        env = _env(my_board=[(2, 6, ["ward"])],
                   opp_board=[(9, 9, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(env, 0, _prior())
        self.assertEqual(r["guaranteed_damage"], 0)
        self.assertEqual(r["ward_hp"], [6])
        # 先驗直傷4+場攻9解守護後打臉不足；直傷10可斬
        big = _card(10, "十傷", cost=5, ctype="spell",
                    branches=[_act("dmg_face", value=10)])
        r2 = om.opponent_lethal_probability(
            env, 0, _prior((big, 3)))
        self.assertGreater(r2["probability"], 0.0)

    def test_engage_and_evolve_counted(self):
        amulet = _card(11, "策動護符", cost=2, ctype="amulet",
                       branches=[{"trigger": "act",
                                  "act_cost": 1,
                                  "actions": [{
                                      "action_type": "dmg_face",
                                      "value": 3,
                                      "target": "opp_leader"}]}])
        env = _env(opp_board=[(5, 5, [])], my_hp=10)
        env.amulet_entities = [[], [{"card": amulet,
                                     "countdown": None}]]
        # 場攻5+策動3+超進化3 = 11 >= 10
        r = om.opponent_lethal_probability(env, 0, _prior())
        self.assertGreaterEqual(r["guaranteed_damage"], 11)
        self.assertEqual(r["probability"], 1.0)
        env.ep = [0, 0]; env.sep = [0, 0]
        r2 = om.opponent_lethal_probability(env, 0, _prior())
        self.assertEqual(r2["guaranteed_damage"], 8)
        self.assertEqual(r2["probability"], 0.0)

    def test_storm_hand_and_space_constraint(self):
        # 場攻6+疾馳5>=10；對手場滿5格疾馳打不出
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((STORM, 3)))
        self.assertGreater(r["probability"], 0.0)
        full = _env(opp_board=[(6, 6, [])] + [(1, 1, [])] * 4,
                    my_hp=10)
        full.ep = [0, 0]; full.sep = [0, 0]
        # 場攻合計10本身已斬，改血12驗格數
        full.hp = [12, 20]
        r2 = om.opponent_lethal_probability(
            full, 0, _prior((STORM, 3)))
        self.assertEqual(r2["probability"], 0.0)

    def test_mixture_prior_weighted(self):
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        single = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3)))["probability"]
        mixed = om.opponent_lethal_probability(
            env, 0, [(_prior((BURN, 3)), 1.0),
                     (_prior(), 1.0)])["probability"]
        self.assertAlmostEqual(mixed, single / 2, places=4)

    def test_defense_bonus_sign(self):
        self.assertGreater(om.defense_bonus(0.9, 0.2), 0)
        self.assertLess(om.defense_bonus(0.2, 0.9), 0)
        self.assertEqual(om.defense_bonus("x", 0.5), 0.0)


class TwoTurnCumulativeTest(unittest.TestCase):
    def test_cumulative_board_and_draw(self):
        # 場攻4：下回合4+進化0=4<10，兩回合累計8+手牌
        # 直傷期望，機率與期望皆高於單回合
        env = _env(opp_board=[(4, 4, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3)))
        self.assertEqual(r["guaranteed_damage"], 4)
        self.assertEqual(r["guaranteed_damage_two_turns"], 8)
        self.assertGreater(r["probability_two_turns"],
                           r["probability"])
        self.assertGreater(r["expected_damage_two_turns"],
                           r["expected_damage"])
        self.assertEqual(r["hand_two_turns"],
                         r["hand_next"] + 1)

    def test_setup_follower_attacks_second_turn(self):
        # 非疾馳7攻手牌：下回合鋪場不打臉，兩回合累計
        # 場攻4x2+鋪場7=15 可斬，機率>單回合
        setup = _card(20, "鋪場七攻", cost=7, atk=7, hp=7)
        env = _env(opp_board=[(4, 4, [])], my_hp=14,
                   opp_max_pp=7)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((setup, 3)))
        self.assertEqual(r["probability"], 0.0)
        self.assertGreater(r["probability_two_turns"], 0.0)

    def test_emblem_and_lastwords_counted(self):
        env = _env(opp_board=[(3, 3, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        env.emblems = [[], [{
            "name": "紋章：燃燒", "type": "amulet", "cost": 0,
            "countdown": None,
            "effects_v2": {"branches": [{
                "trigger": "end_of_turn",
                "condition_type": "none",
                "actions": [{"action_type": "dmg_face",
                             "value": 2,
                             "target": "opp_leader"}]}],
                "keywords": []}}]]
        r = om.opponent_lethal_probability(env, 0, _prior())
        self.assertEqual(r["emblem_damage"], 2)
        self.assertEqual(r["guaranteed_damage"], 5)
        self.assertEqual(r["guaranteed_damage_two_turns"], 10)
        self.assertEqual(r["probability_two_turns"], 1.0)
        # 謝幕直傷：期望計入，撞守護必死時確定計入
        lw = _card(21, "謝幕者", cost=3, atk=3, hp=2,
                   branches=[{"trigger": "last_words",
                              "condition_type": "none",
                              "actions": [{
                                  "action_type": "dmg_face",
                                  "value": 4,
                                  "target": "opp_leader"}]}])
        env2 = _env(my_board=[(5, 6, ["ward"])],
                    opp_board=[], my_hp=10)
        from module_2_simulator import Follower
        env2.boards[1] = [Follower(lw)]
        env2.ep = [0, 0]; env2.sep = [0, 0]
        r2 = om.opponent_lethal_probability(env2, 0, _prior())
        self.assertGreaterEqual(r2["guaranteed_damage"], 4)


class IntegrationTest(unittest.TestCase):
    def test_threat_assessment_fields_and_metric(self):
        env = _screenshot_env(my_hand=[dict(REMOVAL)])
        a = om.threat_assessment(env, 0, _prior((BURN, 3)))
        self.assertEqual(a["opp_lethal_probability"], 1.0)
        self.assertIn("opp_lethal", a)
        import shared_model as sm
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "shared_model.py")).read()
        self.assertIn("opp_lethal_prob_avg", src)
        self.assertTrue(hasattr(sm, "make_model_greedy_policy"))

    def test_win_planning_factor_and_summary(self):
        from win_planning import win_key_factors, win_path_summary
        env = _screenshot_env()
        f = win_key_factors(env, 0,
                            opp_prior_cards=_prior((BURN, 3)))
        self.assertEqual(f["opp_lethal_probability"], 1.0)
        self.assertIn("被斬機率100%", win_path_summary(f))

    def test_alt_s_label_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "module_4_brain.py")).read()
        self.assertIn("opp_lethal_label", src)
        self.assertIn("last_opp_lethal", src)
        self.assertIn("get_posteriors", src)


if __name__ == "__main__":
    unittest.main()
