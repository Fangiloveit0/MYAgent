# -*- coding: utf-8 -*-
"""線LF255：長線規劃／對手建模獎勵（Nai 2026-12-16 明示）。

公開資訊+牌型先驗推估清場/解牌/回復/斬殺威脅，Φ 差分
獎勵夾 ±0.08 不翻勝負；永不讀對手手牌/牌庫身分。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import numpy as np  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
import opponent_model as om  # noqa: E402
from reward_system import value_target  # noqa: E402


def _card(cid, name, cost=2, atk=2, hp=2, branches=None, kw=None,
          ctype="follower"):
    return {"card_id": cid, "id": str(cid), "name": name,
            "type": ctype, "cost": cost, "atk": atk, "hp": hp,
            "keywords": kw or [],
            "effects_v2": {"branches": branches or [],
                           "keywords": kw or [],
                           "target_mode": "none"}}


def _act(atype, target=None, value=None):
    a = {"action_type": atype}
    if target:
        a["target"] = target
    if value is not None:
        a["value"] = value
    return {"trigger": "fanfare", "condition_type": "none",
            "actions": [a]}


AOE = _card(1, "清場法術", cost=6, ctype="spell",
            branches=[_act("dmg_all_opp", value=3)])
REMOVAL = _card(2, "單解法術", cost=3, ctype="spell",
                branches=[_act("destroy_follower",
                               "chosen_opp_follower")])
HEAL = _card(3, "回復法術", cost=2, ctype="spell",
             branches=[_act("heal", "my_leader", 5)])
BURN = _card(4, "直傷法術", cost=3, ctype="spell",
             branches=[_act("dmg_face", value=4)])
STORM = _card(5, "疾馳者", cost=5, atk=5, hp=4, kw=["storm"])
WARD = _card(6, "守護者", cost=4, atk=2, hp=6, kw=["ward"])
FILLER = _card(7, "填充", cost=2)


def _prior(*specs):
    deck = []
    for card, n in specs:
        deck.extend([dict(card) for _ in range(n)])
    while len(deck) < 40:
        deck.append(dict(FILLER))
    return deck[:40]


def _env(my_board=(), opp_board=(), my_hand=(), my_hp=20, opp_hp=20,
         opp_max_pp=6, opp_hand_n=5, opp_deck_n=25):
    deck = [_card(100 + i, "填充") for i in range(40)]
    env = SVHeadlessEnv(deck, list(deck), seed=255)
    env.active = 0; env.turn = 8
    env.hp = [my_hp, opp_hp]
    env.max_pp = [8, opp_max_pp]; env.cur_pp = [8, 0]
    env.ep = [2, 2]; env.sep = [2, 2]
    env.boards = [[Follower(_card(200 + i, f"我方{i}", atk=a, hp=h,
                                   kw=kw))
                   for i, (a, h, kw) in enumerate(my_board)],
                  [Follower(_card(300 + i, f"敵方{i}", atk=a, hp=h,
                                   kw=kw))
                   for i, (a, h, kw) in enumerate(opp_board)]]
    env.hands = [list(my_hand),
                 [_card(400 + i, "未知") for i in range(opp_hand_n)]]
    env.decks = [[_card(500 + i, "抽牌") for i in range(20)],
                 [_card(600 + i, "未知") for i in range(opp_deck_n)]]
    env.graveyard_cards = [[], []]
    env.entered_name_counts = [{}, {}]
    return env


class ClassifyTest(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(om.classify_card(AOE)["aoe"], 3)
        self.assertEqual(om.classify_card(REMOVAL)["removal"], 99)
        self.assertEqual(om.classify_card(HEAL)["heal"], 5)
        self.assertEqual(om.classify_card(BURN)["face"], 4)
        self.assertEqual(om.classify_card(STORM)["face"], 5)
        self.assertEqual(om.classify_card(WARD)["ward"], 1)
        self.assertEqual(om.classify_card(None)["aoe"], 0)
        self.assertEqual(om.classify_card("壞")["face"], 0)


class ProbabilityTest(unittest.TestCase):
    def test_hypergeometric_and_seen_and_curve(self):
        prior = _prior((AOE, 3))
        env = _env(my_board=[(2, 2, [])] * 3, opp_max_pp=6)
        a = om.threat_assessment(env, 0, prior)
        self.assertTrue(a["prior_known"])
        self.assertGreater(a["aoe_prob"], 0.3)
        # 費用曲線未到：對手下回合 5PP 付不起 6 費清場
        env2 = _env(my_board=[(2, 2, [])] * 3, opp_max_pp=4)
        env2.extra_pp_used = [True, True]  # 後段額外PP已用
        self.assertEqual(
            om.threat_assessment(env2, 0, prior)["aoe_prob"], 0.0)
        # 已公開見過 3 張清場：機率歸零
        env.entered_name_counts[1] = {"清場法術": 3}
        self.assertEqual(
            om.threat_assessment(env, 0, prior)["aoe_prob"], 0.0)

    def test_prior_unknown_no_fabrication(self):
        env = _env(my_board=[(2, 2, [])] * 3)
        a = om.threat_assessment(env, 0, None)
        self.assertFalse(a["prior_known"])
        self.assertEqual(a["aoe_prob"], 0.0)
        self.assertEqual(a["removal_prob"], 0.0)

    def test_never_peeks_opp_hand_identity(self):
        prior = _prior((AOE, 3), (BURN, 3))
        env = _env(my_board=[(3, 3, [])] * 2, my_hp=12)
        phi1 = om.strategic_potential(env, 0, prior)
        # 對手手牌/牌庫身分全換（張數不變）：Φ 必須不變
        env.hands[1] = [dict(AOE) for _ in range(5)]
        env.decks[1] = [dict(BURN) for _ in range(25)]
        self.assertEqual(om.strategic_potential(env, 0, prior), phi1)


class PotentialTest(unittest.TestCase):
    def test_aoe_risk_full_small_board_vs_spread(self):
        prior = _prior((AOE, 3))
        # 同場攻 10：五隻小怪全壓 vs 兩隻大屁股分散站場
        full = _env(my_board=[(2, 2, [])] * 5)
        spread = _env(my_board=[(5, 8, []), (5, 8, [])])
        self.assertLess(om.strategic_potential(full, 0, prior),
                        om.strategic_potential(spread, 0, prior))
        # 無清場先驗時全壓不被此項懲罰
        self.assertGreater(
            om.strategic_potential(full, 0, _prior()),
            om.strategic_potential(full, 0, prior))

    def test_lethal_window_and_ward_heal_mitigation(self):
        prior = _prior((BURN, 3), (STORM, 3))
        danger = _env(opp_board=[(5, 5, []), (4, 4, [])], my_hp=10)
        safe = _env(opp_board=[(5, 5, []), (4, 4, [])], my_hp=20)
        self.assertLess(om.strategic_potential(danger, 0, prior),
                        om.strategic_potential(safe, 0, prior))
        warded = _env(my_board=[(2, 6, ["ward"])],
                      opp_board=[(5, 5, []), (4, 4, [])], my_hp=10)
        self.assertGreater(om.strategic_potential(warded, 0, prior),
                           om.strategic_potential(danger, 0, prior))
        # 線LM255：手牌回復未打出不算防禦（對手先攻）；
        # 已打出回復（血量上升）才降低被斬風險
        heal_hand = _env(opp_board=[(5, 5, []), (4, 4, [])],
                         my_hp=15)
        self.assertGreater(
            om.strategic_potential(heal_hand, 0, prior),
            om.strategic_potential(danger, 0, prior))

    def test_answer_retention(self):
        prior = _prior((REMOVAL, 3))
        threat = [(8, 8, [])]
        with_ans = _env(opp_board=threat, my_hand=[dict(REMOVAL)])
        without = _env(opp_board=threat, my_hand=[dict(FILLER)])
        self.assertGreater(om.strategic_potential(with_ans, 0, prior),
                           om.strategic_potential(without, 0, prior))

    def test_pressure_forcing_uncomfortable(self):
        board = [(6, 6, []), (5, 5, [])]
        no_answer = _env(my_board=board, opp_hp=14)
        has_answer = _env(my_board=board, opp_hp=14)
        self.assertGreater(
            om.strategic_potential(no_answer, 0, _prior()),
            om.strategic_potential(
                has_answer, 0, _prior((REMOVAL, 3), (AOE, 3))))

    def test_phi_bounded_and_bad_input(self):
        env = _env(my_board=[(9, 9, [])] * 5, opp_hp=5, my_hp=3,
                   opp_board=[(9, 9, [])] * 5)
        phi = om.strategic_potential(env, 0, _prior((AOE, 3)))
        self.assertTrue(-1.0 <= phi <= 1.0)
        self.assertEqual(om.strategic_potential(None, 0), 0.0)
        self.assertEqual(om.strategic_potential(env, 2), 0.0)
        self.assertEqual(om.strategic_bonus("x", 0.5), 0.0)
        self.assertEqual(om.strategic_bonus(True, 0.5), 0.0)


class RewardTest(unittest.TestCase):
    def test_bonus_cap_and_no_outcome_flip(self):
        self.assertAlmostEqual(om.strategic_bonus(-1, 1),
                               om.OPP_MODEL_BONUS_CAP)
        self.assertAlmostEqual(om.strategic_bonus(1, -1),
                               -om.OPP_MODEL_BONUS_CAP)
        # 勝局最差 shaping/效率/戰略全扣仍 > 敗局最好全加
        worst_win = value_target(0, 0, -0.25, 1,
                                 strategic_bonus=-99)
        best_loss = value_target(1, 0, 0.25, 1,
                                 strategic_bonus=99)
        self.assertGreater(worst_win, best_loss)
        self.assertGreater(worst_win, 0.5)
        # 預設 bonus=0 與舊行為一致
        self.assertEqual(value_target(0, 0, 0.1, 8),
                         value_target(0, 0, 0.1, 8,
                                      strategic_bonus=0.0))


class IntegrationTest(unittest.TestCase):
    def test_shared_model_collects_bonus_and_metric(self):
        import shared_model as sm
        cards = {f"1{i:04d}": {"name": f"c{i}", "cost": 1,
                                "class_id": 1, "type": 1,
                                "atk": 3, "hp": 3,
                                "keywords": [],
                                "effects_v2": {"branches": [],
                                               "keywords": []}}
                 for i in range(60)}
        # 牌型先驗含清場：分類路徑在整合中實際跑
        cards["10000"] = dict(AOE, id="10000")
        db = types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(24, np.float32))
        deck = [f"1{i % 60:04d}" for i in range(40)]
        match = {"deck_ids_a": deck, "deck_ids_b": deck,
                 "a_is_first": True, "seed": 7}

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10
            return logits, np.zeros(len(states))

        out = sm.play_model_games_batched(
            [match], cards, db, evaluator, batch_size=1,
            collect_training=True)
        self.assertTrue(out["samples"])
        for _state, _pi, target, _act in out["samples"]:
            self.assertTrue(-1.0 <= target <= 1.0)
        self.assertIn("opp_model_bonus_avg", out["metrics"])
        self.assertIsNotNone(out["metrics"]["opp_model_bonus_avg"])


if __name__ == "__main__":
    unittest.main()
