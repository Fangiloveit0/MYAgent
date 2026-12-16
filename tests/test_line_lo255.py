# -*- coding: utf-8 -*-
"""線LO255：依對手牌算多回合傷害（Nai 2026-12-16 明示
「不只要兩回合，要根據對手的牌去算」）。

曲線逐對手回合：PP 成長/額外 PP、抽牌、場攻策動重複、
進化超進化到點、關鍵卡費用曲線、增幅減費/門檻、融合
累計、護符倒數到期；獎勵提前解場/回復/守護。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from tests.test_line_lf255 import (  # noqa: E402
    _card, _env, _prior, _act, BURN, STORM, FILLER, WARD, HEAL)
import opponent_model as om  # noqa: E402


def _deck(*specs, filler=None):
    deck = []
    for card, n in specs:
        deck.extend([dict(card) for _ in range(n)])
    while len(deck) < 40:
        deck.append(dict(filler or FILLER))
    return deck[:40]


class CurveTest(unittest.TestCase):
    def test_curve_shape_pp_growth_and_monotonic(self):
        env = _env(opp_board=[(4, 4, [])], my_hp=20,
                   opp_max_pp=5)
        env.turn = 5
        env.extra_pp_used = [True, True]
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3)))
        self.assertGreaterEqual(r["horizon"], 4)
        self.assertEqual(len(r["curve"]), r["horizon"])
        self.assertEqual([c["pp"] for c in r["curve"][:4]],
                         [6, 7, 8, 9])
        probs = [c["probability"] for c in r["curve"]]
        exps = [c["expected_damage"] for c in r["curve"]]
        self.assertEqual(probs, sorted(probs))
        self.assertEqual(exps, sorted(exps))
        self.assertAlmostEqual(
            sum(c["expected_this_turn"] for c in r["curve"]),
            r["expected_damage_horizon"], places=2)
        self.assertEqual(r["curve"][1]["hand_size"],
                         r["curve"][0]["hand_size"] + 1)
        self.assertIn("多回合曲線", om.opp_lethal_label(r))

    def test_key_card_cost_curve_window(self):
        # 9費直傷10：PP6/7/8付不起，T+4 PP9到點才有機率
        big = _card(30, "九費斬殺", cost=9, ctype="spell",
                    branches=[_act("dmg_face", value=10)])
        env = _env(my_hp=10, opp_max_pp=5)
        env.turn = 5
        env.extra_pp_used = [True, True]
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _deck((big, 3), filler=HEAL))
        self.assertEqual(r["probability"], 0.0)
        self.assertEqual(r["curve"][2]["probability"], 0.0)
        self.assertGreater(r["curve"][3]["probability"], 0.0)
        self.assertEqual(r["lethal_window_offset"], 4)

    def test_adaptive_horizon_reaches_super_evolve(self):
        env = _env(my_hp=20, opp_max_pp=2)
        env.turn = 2
        r = om.opponent_lethal_probability(
            env, 0, _prior((BURN, 3)))
        # 後攻超進化6回合：turn_next2 -> horizon至少5
        self.assertGreaterEqual(r["horizon"], 5)
        self.assertLessEqual(r["horizon"], 6)

    def test_never_peeks_identity_curve(self):
        prior = _prior((BURN, 3), (STORM, 3))
        env = _env(opp_board=[(4, 4, [])], my_hp=14)
        r1 = om.opponent_lethal_probability(env, 0, prior)
        env.hands[1] = [dict(BURN) for _ in range(5)]
        env.decks[1] = [dict(STORM) for _ in range(25)]
        r2 = om.opponent_lethal_probability(env, 0, prior)
        self.assertEqual(r1["curve"], r2["curve"])


class RhythmTest(unittest.TestCase):
    def test_spellboost_reduction_makes_card_affordable(self):
        # 10費疾馳8、增幅-1費：法術多的牌型估計增幅後
        # 多回合內降到付得起；下回合仍付不起
        storm = _card(31, "增幅疾馳", cost=10, atk=8, hp=8,
                      kw=["storm"], branches=[{
                          "trigger": "hand_spellboost",
                          "condition_type": "none",
                          "actions": [{
                              "action_type": "cost_reduce_self",
                              "value": 1}]}])
        env = _env(my_hp=8, opp_max_pp=5)
        env.turn = 5
        env.extra_pp_used = [True, True]
        env.ep = [0, 0]; env.sep = [0, 0]
        prior = _deck((storm, 3), (HEAL, 20), filler=HEAL)
        r = om.opponent_lethal_probability(env, 0, prior)
        self.assertEqual(r["probability"], 0.0)
        self.assertGreater(r["probability_horizon"], 0.0)

    def test_fusion_threshold_accumulates(self):
        thr = _card(32, "融合門檻直傷", cost=3, ctype="spell",
                    branches=[{
                        "trigger": "fanfare",
                        "condition_type": "fusion",
                        "condition_threshold": 3,
                        "actions": [{"action_type": "dmg_face",
                                     "value": 4,
                                     "target": "opp_leader"}]}])
        fusion_card = dict(FILLER, name="融合素材卡",
                           fusion_target="從者")
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        env.fusion_count = [0, 0]
        prior = _deck((thr, 3), (fusion_card, 12))
        r = om.opponent_lethal_probability(env, 0, prior)
        self.assertEqual(r["probability"], 0.0)
        self.assertGreater(r["curve"][2]["probability"], 0.0)
        # 已融合2次公開計數：門檻更早到點
        env.fusion_count = [0, 2]
        r2 = om.opponent_lethal_probability(env, 0, prior)
        self.assertGreater(r2["curve"][1]["probability"], 0.0)

    def test_countdown_amulet_expiry_turn(self):
        amulet = _card(33, "倒數爆彈", cost=2, ctype="amulet",
                       branches=[{
                           "trigger": "last_words",
                           "condition_type": "none",
                           "actions": [{"action_type": "dmg_face",
                                        "value": 6,
                                        "target": "opp_leader"}]}])
        amulet["countdown"] = 2
        env = _env(opp_board=[(4, 4, [])], my_hp=10)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((amulet, 3)))
        # 場攻4下回合不斬；倒數2護符T+3到期謝幕6+場攻
        self.assertEqual(r["probability"], 0.0)
        self.assertGreater(r["curve"][2]["probability"], 0.0)

    def test_setup_attacks_each_following_turn(self):
        setup = _card(34, "鋪場三攻", cost=3, atk=3, hp=3)
        env = _env(my_hp=20)
        env.ep = [0, 0]; env.sep = [0, 0]
        r = om.opponent_lethal_probability(
            env, 0, _prior((setup, 3)), horizon=4)
        # 鋪場3攻T+2..T+4共攻3次=9（最大傷害含此）
        self.assertGreaterEqual(r["max_damage_horizon"]
                                if "max_damage_horizon" in r
                                else r["curve"][-1]["max_damage"],
                                9)
        self.assertGreater(r["expected_damage_horizon"],
                           r["expected_damage_two_turns"])


class RewardTest(unittest.TestCase):
    def test_early_defense_improves_phi(self):
        # 下回合機率不高、但多回合累計高：提前守護/回復/
        # 解場仍應提高 Φ（折扣曲線風險）
        prior = _prior((BURN, 3), (STORM, 3))
        base = _env(opp_board=[(4, 4, [])], my_hp=13)
        threat = om.threat_assessment(base, 0, prior)
        self.assertGreater(
            threat["opp_lethal_probability_horizon"],
            threat["opp_lethal_probability"])
        self.assertTrue(threat["opp_lethal_curve"])
        phi_base = threat["phi"]
        warded = _env(my_board=[(2, 6, ["ward"])],
                      opp_board=[(4, 4, [])], my_hp=13)
        self.assertGreater(
            om.strategic_potential(warded, 0, prior), phi_base)
        healed = _env(opp_board=[(4, 4, [])], my_hp=18)
        self.assertGreater(
            om.strategic_potential(healed, 0, prior), phi_base)
        cleared = _env(my_hp=13)
        self.assertGreater(
            om.strategic_potential(cleared, 0, prior), phi_base)

    def test_win_planning_curve_factors(self):
        from win_planning import win_key_factors, win_path_summary
        env = _env(opp_board=[(6, 6, [])], my_hp=10)
        f = win_key_factors(env, 0,
                            opp_prior_cards=_prior((BURN, 3)))
        self.assertIn("opp_lethal_curve", f)
        self.assertGreaterEqual(
            f["opp_lethal_probability_horizon"],
            f["opp_lethal_probability"])
        self.assertIn("防守求生", win_path_summary(f))

    def test_monitor_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "shared_model.py")).read()
        self.assertIn("opp_lethal_curve_avg", src)
        ladder = open(os.path.join(
            ROOT, "sv_ai_v2", "ladder_sandbox.py")).read()
        self.assertIn("多回合被斬", ladder)


if __name__ == "__main__":
    unittest.main()
