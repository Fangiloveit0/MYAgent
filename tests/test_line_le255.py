# -*- coding: utf-8 -*-
"""線LE255 算斬殺＋跨回合斬殺規劃（Nai 明示）。

本回合：場攻/疾馳/直傷/進化超進化/策動/守護/無視守護/
PP 約束，clone 精確搜尋證明斬殺線；編碼閒置維斬殺距離；
獎勵把握/錯過。跨回合：7費打7、8費再打8 型，扣對手
牌型預估回復（已知構築逐卡剩餘/PP、未知職業先驗），
推進/錯過窗口獎懲。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from lethal import (assess_two_turn_action, estimate_opponent_heal,
                    find_lethal_line, lethal_estimate,
                    maybe_lethal_line, two_turn_lethal_plan)
from reward_system import value_target


def _fol(name, atk, hp, kw=(), cost=2):
    f = Follower({"name": name, "type": "follower", "cost": cost,
                  "atk": atk, "hp": hp, "keywords": list(kw),
                  "effects_v2": {"branches": []}})
    f.can_attack = True; f.can_face = True
    f.entered_this_turn = False
    return f


def _card(name, cost, atk=0, hp=1, kw=(), ctype="follower",
          branches=None, effects=None):
    c = {"name": name, "type": ctype, "cost": cost, "atk": atk,
         "hp": hp, "keywords": list(kw),
         "effects_v2": {"branches": branches or []}}
    if effects:
        c["effects"] = effects
    return c


def _env(hp=(20, 10), turn=8, pp=10):
    e = SVHeadlessEnv([], [], seed=255)
    e.hands = [[], []]; e.boards = [[], []]
    e.active = 0; e.hp = list(hp); e.turn = turn
    e.cur_pp = [pp, pp]; e.max_pp = [pp, pp]
    e.ep = [2, 2]; e.sep = [2, 2]
    e.decks = [[_card("抽", 1) for _ in range(20)],
               [_card("抽", 1) for _ in range(20)]]
    return e


def _direct(name, cost, dmg):
    return _card(name, cost, ctype="spell", branches=[{
        "trigger": "fanfare", "condition_type": "none",
        "actions": [{"action_type": "dmg_face", "value": dmg,
                     "target": "opp_leader"}]}])


class TestImmediateLethal(unittest.TestCase):
    def test_board_face_lethal(self):
        e = _env(hp=(20, 7))
        e.boards = [[_fol("a", 4, 4), _fol("b", 3, 3)], []]
        est = lethal_estimate(e)
        self.assertEqual(est["potential"], 7 + 3)  # +進化2
        self.assertTrue(est["is_lethal_estimate"])
        line = find_lethal_line(e)
        self.assertIsNotNone(line)
        for a in line:
            self.assertTrue(e.step(a))
        self.assertTrue(e.done and e.winner == 0)

    def test_ward_blocks_and_ignore_ward(self):
        e = _env(hp=(20, 5))
        e.boards = [[_fol("a", 5, 5)], [_fol("w", 1, 3, ["ward"])]]
        self.assertIsNone(find_lethal_line(e))
        e.boards[0][0].ignore_ward = True
        self.assertIsNotNone(find_lethal_line(e))

    def test_rush_clears_ward_storm_finishes(self):
        e = _env(hp=(20, 4), pp=5)
        e.boards = [[], [_fol("w", 1, 2, ["ward"])]]
        e.hands[0] = [_card("突", 2, 2, 2, ["rush"]),
                      _card("疾", 3, 4, 4, ["storm"])]
        line = find_lethal_line(e)
        self.assertIsNotNone(line)
        for a in line:
            e.step(a)
        self.assertTrue(e.done and e.winner == 0)

    def test_hand_storm_direct_pp_constraint(self):
        e = _env(hp=(20, 9), pp=5)
        e.hands[0] = [_card("疾", 4, 5, 5, ["storm"]),
                      _direct("直傷", 4, 4)]
        # PP5 只能打一張，合計 9 打不出
        self.assertIsNone(maybe_lethal_line(e))
        e.cur_pp[0] = 8
        self.assertIsNotNone(maybe_lethal_line(e))

    def test_evolve_bonus_lethal(self):
        e = _env(hp=(20, 7), turn=5)
        e.sep = [0, 0]
        e.boards = [[_fol("a", 5, 5)], []]
        est = lethal_estimate(e)
        self.assertEqual(est["evo_bonus"], 2)
        line = find_lethal_line(e)
        self.assertIn(117, line)  # 進化第1格

    def test_super_evolve_bonus_lethal(self):
        e = _env(hp=(20, 8), turn=7)
        e.ep = [0, 0]
        e.boards = [[_fol("a", 5, 5)], []]
        self.assertEqual(lethal_estimate(e)["evo_bonus"], 3)
        self.assertIn(122, find_lethal_line(e))

    def test_engage_direct_lethal(self):
        e = _env(hp=(20, 3))
        amulet = _card("護符", 1, ctype="amulet", branches=[{
            "trigger": "act", "act_cost": 1,
            "actions": [{"action_type": "dmg_face", "value": 3,
                         "target": "opp_leader"}]}])
        e.amulet_entities = [[{"card": amulet, "countdown": None}],
                             []]
        self.assertIsNotNone(find_lethal_line(e))

    def test_no_lethal_when_short(self):
        e = _env(hp=(20, 20))
        e.boards = [[_fol("a", 3, 3)], []]
        self.assertIsNone(maybe_lethal_line(e))

    def test_encoding_lethal_dims(self):
        e = _env(hp=(20, 5))
        e.boards = [[_fol("a", 5, 5)], [_fol("b", 10, 5)]]
        from module_1_database import CardDatabase
        db = CardDatabase.__new__(CardDatabase)
        g, hand, my_b, opp_b = e.encode_structured_state(db)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(my_b.shape, (5, 24))
        self.assertGreaterEqual(float(my_b[0, 16]), 1.0)
        self.assertGreaterEqual(float(my_b[0, 17]), 0.0)
        # 敵方場攻威脅 10+進化 對我血20
        self.assertGreater(float(opp_b[0, 16]), 0.4)
        self.assertLess(float(opp_b[0, 17]), 0.0)

    def test_reward_lethal_adjust(self):
        base = value_target(0, 0, 0.0, 10)
        bonus = value_target(0, 0, 0.0, 10, lethal_adjust=0.10)
        # 錯過斬殺後仍贏：target 明顯低於把握斬殺勝局
        miss = value_target(0, 0, 0.0, 10, lethal_adjust=-0.15)
        self.assertGreaterEqual(bonus, base)
        self.assertLess(miss, base)
        # 夾上限不翻轉
        self.assertLessEqual(
            value_target(1, 0, 0.0, 10, lethal_adjust=99), 1.0)

    def test_greedy_policy_picks_lethal(self):
        from shared_model import make_model_greedy_policy
        e = _env(hp=(20, 4))
        e.boards = [[_fol("a", 4, 4)], []]
        def evaluator(states):
            raise AssertionError("斬殺線應跳過模型推論")
        policy = make_model_greedy_policy(None, evaluator)
        self.assertEqual(policy(e, 0), 127)  # 攻擊主戰者


class TestTwoTurnLethal(unittest.TestCase):
    def _seven_eight(self, opp_hp):
        # Nai 例：7費打7攻、8費再打8
        e = _env(hp=(20, opp_hp), turn=7, pp=7)
        e.max_pp = [7, 7]; e.cur_pp = [7, 7]
        e.hands[0] = [_card("七攻", 7, 7, 7, ["storm"]),
                      _card("八攻", 8, 8, 8, ["storm"])]
        e.ep = [0, 0]; e.sep = [0, 0]  # 純驗 7+8 本身
        return e

    def test_seven_then_eight(self):
        e = self._seven_eight(14)
        plan = two_turn_lethal_plan(e, opp_class=2)  # 回復先驗1
        self.assertEqual(plan["damage_this_turn"], 7)
        self.assertGreaterEqual(plan["damage_next_turn"], 8)
        self.assertTrue(plan["feasible"])  # 15 >= 14+1
        e2 = self._seven_eight(15)
        plan2 = two_turn_lethal_plan(e2, opp_class=2)
        self.assertFalse(plan2["feasible"])  # 15 < 15+1回復

    def test_setup_follower_next_turn(self):
        e = _env(hp=(20, 11), turn=7, pp=7)
        e.max_pp = [7, 7]; e.ep = [0, 0]; e.sep = [0, 0]
        e.hands[0] = [_card("鋪場七攻", 7, 7, 7),
                      _direct("直傷", 5, 5)]
        plan = two_turn_lethal_plan(e, opp_class=2)
        self.assertTrue(plan["feasible"])
        self.assertIn("鋪場七攻", plan["setup_names"])

    def test_heal_known_deck_remaining_and_pp(self):
        e = _env(hp=(20, 14), turn=7, pp=7)
        e.max_pp = [7, 7]; e.extra_pp_used[1] = True
        heal_card = _card("回復", 3, ctype="spell", branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "heal", "value": 4,
                         "target": "my_leader"}]}])
        deck = [dict(heal_card) for _ in range(3)] + \
            [_card(f"填充{i}", 2) for i in range(37)]
        est = estimate_opponent_heal(e, 1, deck_cards=deck)
        # 下回合 PP8 最多打2張回復=8
        self.assertEqual(est["max_possible"], 8)
        self.assertGreater(est["expected"], 0)
        # 已見2張後剩1張
        e.entered_name_counts[1]["回復"] = 2
        est2 = estimate_opponent_heal(e, 1, deck_cards=deck)
        self.assertEqual(est2["max_possible"], 4)

    def test_heal_class_prior_haven_higher(self):
        e = _env()
        haven = estimate_opponent_heal(e, 1, opp_class=6)
        sword = estimate_opponent_heal(e, 1, opp_class=2)
        self.assertGreater(haven["expected"], sword["expected"])

    def test_assess_progress_and_miss(self):
        e = self._seven_eight(14)
        # 打出七攻疾馳（手牌0無目標動作0）推進
        progress = assess_two_turn_action(
            e, 0, opp_class=2)
        self.assertTrue(progress["progress"])
        self.assertGreater(progress["adjust"], 0)
        # 直接結束回合錯過窗口
        miss = assess_two_turn_action(e, 158, opp_class=2)
        self.assertTrue(miss["miss"])
        self.assertLess(miss["adjust"], 0)


if __name__ == "__main__":
    unittest.main()
