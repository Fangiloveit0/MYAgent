# -*- coding: utf-8 -*-
"""線LG255：預測怎麼贏（勝率預測與規劃）。

關鍵因素/啟發式勝率/融合校準/MC rollout 可選深度與時間
預算/勝路徑排名/輔助勝負標籤。契約 246/32/24 不擴。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
import win_planning as wp  # noqa: E402


def _env(my_hp=20, opp_hp=20):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[{"name": "x"}] * 20, [{"name": "y"}] * 20]
    env.active = 0; env.turn = 8
    env.cur_pp = [8, 0]; env.max_pp = [8, 8]
    env.hp = [my_hp, opp_hp]
    return env


def _follower(name, atk, hp, **kw):
    card = {"name": name, "type": "follower", "cost": 3,
            "atk": atk, "hp": hp, "keywords": kw.pop("keywords", []),
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}
    f = Follower(card)
    f.can_attack = True; f.can_face = True
    for k, v in kw.items():
        setattr(f, k, v)
    return f


class TestKeyFactors(unittest.TestCase):
    def test_lethal_distance_counts_opp_heal_estimate(self):
        env = _env(opp_hp=7)
        env.boards[0] = [_follower("7攻", 7, 7)]
        f = wp.win_key_factors(env, 0)
        self.assertTrue(f["lethal_now"])
        self.assertEqual(f["lethal_distance"], 0)
        # 對手預估回復 3：7 攻不再斬殺，距離 3
        f2 = wp.win_key_factors(env, 0, opp_heal_estimate=3)
        self.assertFalse(f2["lethal_now"])
        self.assertEqual(f2["lethal_distance"], 3)

    def test_ward_wall_blocks_lethal_flag(self):
        env = _env(opp_hp=5)
        env.boards[0] = [_follower("7攻", 7, 7)]
        env.boards[1] = [_follower("守護", 1, 5, ward=True)]
        f = wp.win_key_factors(env, 0)
        self.assertFalse(f["lethal_now"])
        self.assertEqual(f["opp_ward_wall"], 1)

    def test_death_threat_and_path_summary(self):
        env = _env(my_hp=6)
        env.boards[1] = [_follower("敵8攻", 8, 8)]
        f = wp.win_key_factors(env, 0)
        self.assertTrue(f["death_threat"])
        self.assertIn("防守求生", wp.win_path_summary(f))

    def test_heuristic_prob_direction_and_terminal(self):
        ahead = _env(my_hp=20, opp_hp=5)
        ahead.boards[0] = [_follower("大怪", 8, 8)]
        behind = _env(my_hp=5, opp_hp=20)
        behind.boards[1] = [_follower("大怪", 8, 8)]
        self.assertGreater(wp.heuristic_win_probability(ahead, 0), 0.8)
        self.assertLess(wp.heuristic_win_probability(behind, 0), 0.2)
        ahead.done = True; ahead.winner = 0
        self.assertEqual(wp.heuristic_win_probability(ahead, 0), 1.0)
        ahead.winner = -1  # 和局等同敗局
        self.assertEqual(wp.heuristic_win_probability(ahead, 0), 0.0)


class TestCombineAndCalibration(unittest.TestCase):
    def test_combine_sources_and_weights(self):
        r = wp.combine_win_probability(
            model_value=0.6, rollout_win_rate=0.7,
            heuristic_prob=0.6)
        self.assertAlmostEqual(r["sources"]["model"], 0.8)
        self.assertFalse(r["calibrated"])
        self.assertAlmostEqual(sum(r["weights"].values()), 1.0, places=3)
        self.assertGreater(r["win_probability"], 0.65)
        empty = wp.combine_win_probability()
        self.assertEqual(empty["win_probability"], 0.5)
        self.assertIn("無勝率來源", empty["note"])

    def test_calibration_report(self):
        r = wp.calibration_report(
            [(0.9, True), (0.8, True), (0.2, False), (0.1, False)])
        self.assertEqual(r["n"], 4)
        self.assertLess(r["brier"], 0.05)
        self.assertEqual(wp.calibration_report([])["n"], 0)
        self.assertIsNone(wp.calibration_report([])["brier"])


class TestRollout(unittest.TestCase):
    def test_rollout_lethal_board_wins(self):
        env = _env(opp_hp=7)
        env.boards[0] = [_follower("7攻", 7, 7)]
        r = wp.monte_carlo_rollout(
            env, depth_turns=2, simulations=8,
            time_budget_ms=5000, seed=255)
        self.assertEqual(r["simulations_done"], 8)
        self.assertFalse(r["truncated"])
        self.assertGreater(r["win_rate"], 0.9)
        self.assertIn("ms_per_simulation", r)

    def test_rollout_time_budget_truncates_and_reports(self):
        env = _env()
        env.boards[0] = [_follower("怪", 3, 3)]
        env.boards[1] = [_follower("怪", 3, 3)]
        r = wp.monte_carlo_rollout(
            env, depth_turns=8, simulations=512,
            time_budget_ms=1, seed=255)
        self.assertTrue(r["truncated"])
        self.assertLess(r["simulations_done"], 512)
        self.assertGreaterEqual(r["simulations_done"], 1)

    def test_rollout_deterministic_seed(self):
        env = _env()
        env.boards[0] = [_follower("怪", 4, 4)]
        env.boards[1] = [_follower("怪", 4, 4)]
        a = wp.monte_carlo_rollout(env, simulations=6, seed=42,
                                   time_budget_ms=5000)
        b = wp.monte_carlo_rollout(env, simulations=6, seed=42,
                                   time_budget_ms=5000)
        self.assertEqual(a["mean_value"], b["mean_value"])
        self.assertEqual(a["outcomes"], b["outcomes"])

    def test_plan_win_path_ranks_lethal_attack_first(self):
        env = _env(opp_hp=7)
        env.boards[0] = [_follower("7攻", 7, 7)]
        # 攻擊敵主戰者 action = 127 + 0*6 + 0
        r = wp.plan_win_path(
            env, candidate_actions=[127, 158], simulations=4,
            depth_turns=2, time_budget_ms=5000, seed=255)
        self.assertEqual(r["best_action"], 127)
        self.assertEqual(r["best_win_rate"], 1.0)
        self.assertIn("斬殺", r["path_summary"])
        self.assertEqual(r["ranked"][0]["action"], 127)

    def test_depth_presets(self):
        self.assertLess(wp.DEPTH_PRESETS["shallow"]["depth_turns"],
                        wp.DEPTH_PRESETS["deep"]["depth_turns"])


class TestOutcomeAux(unittest.TestCase):
    def test_aux_labels(self):
        self.assertEqual(wp.outcome_aux_target(0, 0), 1.0)
        self.assertEqual(wp.outcome_aux_target(1, 0), 0.0)
        self.assertEqual(wp.outcome_aux_target(-1, 0), 0.0)
        self.assertEqual(wp.outcome_aux_label_from_target(0.9), 1.0)
        self.assertEqual(wp.outcome_aux_label_from_target(-1.0), 0.0)
        self.assertGreater(wp.OUTCOME_AUX_WEIGHT, 0)
        self.assertLess(wp.OUTCOME_AUX_WEIGHT, 0.5)


if __name__ == "__main__":
    unittest.main()
