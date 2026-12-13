# -*- coding: utf-8 -*-
"""Step71：賽菲巫入神的實驗體同名進場歷史計數。"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from compile_effects_llm import compile_with_local_heuristic  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import build_token_stat_map, lookup_token  # noqa: E402


EXPERIMENT_TEXT = (
    "當這張卡片進入戰場時，如果本次對戰中自己已進入戰場的"
    "其他『入神的實驗體』張數為5以上，則會使這張卡片+3/+3。"
    "【突進】"
)


def _compiled():
    return compile_with_local_heuristic(
        EXPERIMENT_TEXT, card_name="入神的實驗體")


def _experiment_card():
    compiled = _compiled()
    return {
        "id": "experiment",
        "name": "入神的實驗體",
        "type": "follower",
        "cost": 2,
        "atk": 2,
        "hp": 2,
        "life": 2,
        "keywords": list(compiled["keywords"]),
        "effects_v2": compiled,
    }


def _env():
    env = SVHeadlessEnv([], [])
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.active = 0
    env.turn = 5
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _play_experiment(env, side=0):
    env.active = side
    env.hands[side] = [_experiment_card()]
    env.cur_pp[side] = 10
    env.step(0)
    return env.boards[side][-1]


def _summon_experiment(env, side=0):
    """以 summon_follower 具名 token 路徑召喚實驗體。"""
    card = {
        "id": "summoner", "name": "召喚法術", "type": "spell",
        "cost": 1, "atk": 0, "hp": 0, "keywords": [],
        "effects_v2": {"branches": [{
            "trigger": "fanfare", "condition_type": "none",
            "condition_threshold": 0, "actions": [{
                "action_type": "summon_follower", "value": 0,
                "secondary_value": 1, "hp_value": 0,
                "token_name": "入神的實驗體", "target": "",
                "keyword": ""}]}]},
    }
    env.active = side
    env.hands[side] = [card]
    env.cur_pp[side] = 10
    env.step(0)
    return env.boards[side][-1]


class TestExperimentCompiler(unittest.TestCase):
    def test_history_condition_is_not_dropped(self):
        compiled = _compiled()
        self.assertFalse(compiled["needs_llm"])
        self.assertIn("rush", compiled["keywords"])
        self.assertEqual(len(compiled["branches"]), 1)
        branch = compiled["branches"][0]
        # 「進入戰場時」不是入場曲：被召喚也應觸發。
        self.assertEqual(branch["trigger"], "self_entered")
        self.assertEqual(branch["condition_type"], "threshold")
        self.assertEqual(branch["condition_threshold"], 5)
        self.assertEqual(
            branch["condition_metric"],
            "my_other_same_name_entered_count")
        self.assertEqual(branch["condition_op"], ">=")
        self.assertEqual(
            branch["condition_card_name"], "入神的實驗體")
        self.assertEqual(branch["actions"][0]["action_type"],
                         "buff_self")
        self.assertEqual(branch["actions"][0]["value"], 3)
        self.assertEqual(branch["actions"][0]["secondary_value"], 3)


class TestExperimentHistory(unittest.TestCase):
    def test_first_five_stay_two_two_sixth_becomes_five_five(self):
        env = _env()
        for number in range(1, 8):
            follower = _play_experiment(env)
            expected = (2, 2) if number <= 5 else (5, 5)
            self.assertEqual(
                (follower.atk, follower.hp), expected,
                f"第{number}張")
            self.assertTrue(follower.can_attack)   # 突進
            self.assertFalse(follower.can_face)
            # 已離場仍是本場歷史，不可只數目前場上。
            env.boards[0].clear()
        self.assertEqual(
            env.entered_name_counts[0]["入神的實驗體"], 7)

    def test_current_copy_does_not_count_as_other(self):
        env = _env()
        env.entered_name_counts[0]["入神的實驗體"] = 4
        follower = _play_experiment(env)
        # 進場前其他同名只有 4 張；含自身共 5 張也不觸發。
        self.assertEqual((follower.atk, follower.hp), (2, 2))

        env = _env()
        env.entered_name_counts[0]["入神的實驗體"] = 5
        follower = _play_experiment(env)
        self.assertEqual((follower.atk, follower.hp), (5, 5))

    def test_opponent_history_does_not_count_for_me(self):
        env = _env()
        env.entered_name_counts[1]["入神的實驗體"] = 9
        follower = _play_experiment(env, side=0)
        self.assertEqual((follower.atk, follower.hp), (2, 2))
        self.assertEqual(
            env.entered_name_counts[0]["入神的實驗體"], 1)

    def test_clone_preserves_history_without_aliasing(self):
        env = _env()
        for _ in range(5):
            _play_experiment(env)
            env.boards[0].clear()
        clone = env.clone()
        follower = _play_experiment(clone)
        self.assertEqual((follower.atk, follower.hp), (5, 5))
        self.assertEqual(
            clone.entered_name_counts[0]["入神的實驗體"], 6)
        self.assertEqual(
            env.entered_name_counts[0]["入神的實驗體"], 5)


class TestSummonedExperiment(unittest.TestCase):
    def test_named_token_keeps_stats_rush_and_effect(self):
        hit = lookup_token("入神的實驗體")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                         (2, 2, 2))
        self.assertIn("rush", hit["keywords"])
        self.assertEqual(
            hit["effects_v2"]["branches"][0]["trigger"],
            "self_entered")

    def test_summoned_copies_count_and_sixth_buffs(self):
        env = _env()
        for number in range(1, 7):
            follower = _summon_experiment(env)
            expected = (2, 2) if number <= 5 else (5, 5)
            self.assertEqual(
                (follower.atk, follower.hp), expected,
                f"召喚第{number}張")
            self.assertTrue(follower.can_attack)
            self.assertFalse(follower.can_face)
            env.boards[0].clear()

    def test_card_pool_token_effects_survive_stat_map(self):
        card = _experiment_card()
        card["keywords"] = []  # 常駐關鍵字只在 effects_v2
        stat_map, ambiguous = build_token_stat_map([card])
        self.assertEqual(ambiguous, [])
        hit = lookup_token("入神的實驗體", stat_map)
        self.assertIn("rush", hit["keywords"])
        self.assertEqual(
            hit["effects_v2"]["branches"][0][
                "condition_card_name"],
            "入神的實驗體")


class TestOtherEntryPaths(unittest.TestCase):
    def test_copy_is_a_new_entry(self):
        env = _env()
        env.entered_name_counts[0]["入神的實驗體"] = 5
        original = Follower(_experiment_card())
        original.entered_recorded = True
        env.boards[0] = [original]
        copy_card = {
            "id": "copy", "name": "複製法術", "type": "spell",
            "cost": 1, "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "condition_threshold": 0, "actions": [{
                    "action_type": "copy_follower", "value": 1,
                    "target": "chosen_my_follower",
                    "keyword": ""}]}]},
        }
        env.execute_compiled_branches(
            copy_card, trigger="fanfare", owner=0, chosen_my=0)
        self.assertEqual(len(env.boards[0]), 2)
        copied = env.boards[0][-1]
        self.assertEqual((copied.atk, copied.hp), (5, 5))
        self.assertEqual(
            env.entered_name_counts[0]["入神的實驗體"], 6)




class TestOpeningMulligan(unittest.TestCase):
    def _plain_card(self, card_id, cost):
        return {
            "id": card_id, "name": card_id, "type": "follower",
            "cost": cost, "atk": 1, "hp": 1, "keywords": [],
            "effects_v2": {"branches": []},
        }

    def test_both_mulligan_then_first_player_draws_fifth(self):
        # 雙方牌組皆 20 張 1 費 + 20 張 9 費；留換後起手
        # 前 4 張應以低費為主，先攻再抽第 5 張。
        import random
        random.seed(71)
        deck0 = ([self._plain_card(f"a-low-{i}", 1)
                  for i in range(20)]
                 + [self._plain_card(f"a-high-{i}", 9)
                    for i in range(20)])
        deck1 = ([self._plain_card(f"b-low-{i}", 1)
                  for i in range(20)]
                 + [self._plain_card(f"b-high-{i}", 9)
                    for i in range(20)])
        # Step74：開局洗牌改 env.rng（seed 決定性），明示 seed
        env = SVHeadlessEnv(deck0, deck1, seed=71)
        self.assertEqual([len(env.hands[0]), len(env.hands[1])],
                         [5, 4])
        self.assertEqual([len(env.decks[0]), len(env.decks[1])],
                         [35, 36])
        # 留換確實執行（此種子雙方皆有換牌）；替代牌仍可能
        # 抽到高費，故不保證留換後全低費。第 5 張是留換後
        # 回合抽牌，不受留換策略限制。
        self.assertGreater(env.mulligan_replaced[0], 0)
        self.assertGreater(env.mulligan_replaced[1], 0)
        # 卡片總量守恆：換掉的牌洗回牌庫，沒有消失/複製。
        for side, prefix in ((0, "a"), (1, "b")):
            ids = [c["id"] for c in env.hands[side] + env.decks[side]]
            self.assertEqual(len(ids), 40)
            self.assertEqual(len(set(ids)), 40)
            self.assertTrue(all(i.startswith(prefix) for i in ids))

    def test_replaced_cards_not_immediately_redrawn(self):
        env = _env()
        env.hands[0] = [self._plain_card(f"high-{i}", 9)
                        for i in range(4)]
        env.decks[0] = [self._plain_card(f"low-{i}", 1)
                        for i in range(36)]
        replaced = env._perform_opening_mulligan(0)
        # 策略保底保留最低費一張，其餘 3 張 9 費換掉；
        # 替代牌來自剩餘牌庫，不會是剛換掉的 high-*。
        self.assertEqual(len(replaced), 3)
        hand_ids = [c["id"] for c in env.hands[0]]
        self.assertEqual(
            sum(i.startswith("low-") for i in hand_ids), 3)
        self.assertEqual(
            sum(i.startswith("high-") for i in hand_ids), 1)
        # 換掉的 3 張已洗回牌庫，總量守恆。
        all_ids = hand_ids + [c["id"] for c in env.decks[0]]
        self.assertEqual(len(all_ids), 40)
        self.assertEqual(len(set(all_ids)), 40)

    def test_second_player_strategy_may_keep_five_cost(self):
        # 後攻 Bonus PP：曲線已足時可留一張 5 費；先攻同手牌
        # 則換掉 5 費。驗證留換策略有吃先後手差異。
        from mulligan import mulligan_replace_indices
        hand = [self._plain_card("one", 1),
                self._plain_card("two", 2),
                self._plain_card("three", 3),
                self._plain_card("five", 5)]
        deck = hand + [self._plain_card(f"fill-{i}", 2)
                       for i in range(36)]
        self.assertIn(3, mulligan_replace_indices(
            hand, deck, is_second=False))
        self.assertNotIn(3, mulligan_replace_indices(
            hand, deck, is_second=True))


if __name__ == "__main__":
    unittest.main()
