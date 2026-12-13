# -*- coding: utf-8 -*-
"""Step99 D1:條件與數值機制(board_count_diff / hp_lead /
strike_vs_follower + mark_vanish / last_shuffled_count),
讓 Step 100 可以寫入 10811110、10851130、10704110、
10932120 四張卡。測試在本環境不執行,留待本機驗證。

Step 100 草稿寫法見本檔 DRAFT_*(與 validator / sim 測試共用):
- 10811110 昔日的天秤‧馬龍:destroy_follower +
  target random_opp_follower + target_count_source board_count_diff
- 10851130 俏麗惡魔‧莉蜜兒:threshold + condition_metric hp_lead
  + condition_op ">" + condition_threshold 0 → 召喚蝙蝠 2 張
  (fanfare 與 evolve 各一分支)
- 10704110 特別註記目標‧赫萊哈妮:strike + strike_vs_follower →
  gain_keyword barrier(self)+ mark_vanish(attacker)
  (謝幕曲紋章官方未定義,本組不做,不在草稿內)
- 10932120 高潔的哲學家:shuffle_hand_to_deck value 99(全部)
  → draw value 1 + value_source last_shuffled_count
"""
import os
import sys
import types
import typing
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

from compile_effects_llm import (  # noqa: E402
    ActionType, ConditionType, ValueSource,
    validate_override_effects)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


# --- Step 100 草稿(本檔同步驗證) ---
# 10811110 昔日的天秤‧馬龍(cost 7 從者 6/6):【入場曲】隨機破壞
# X 張敵方戰場上的從者卡。X=敵方戰場從者數 - 己方戰場從者數
# (官網 Q&A:敵 5、己 0 時 X=4,即出牌者已在場上計 1)。
DRAFT_MARLON = {
    "target_mode": "none", "keywords": [],
    "branches": [{
        "trigger": "fanfare",
        "condition_type": "none",
        "actions": [{"action_type": "destroy_follower",
                     "target": "random_opp_follower",
                     "target_count_source": "board_count_diff"}]}]}
# 10851130 俏麗惡魔‧莉蜜兒(cost 2 從者 1/1):【入場曲】如果自己
# 主戰者的生命值大於敵方主戰者,召喚 2 張『蝙蝠』;【進化時】同文。
DRAFT_LIMIEL_SUMMON = {
    "action_type": "summon_follower", "value": 1, "hp_value": 1,
    "secondary_value": 2, "token_name": "蝙蝠", "side": "my"}
DRAFT_LIMIEL = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "condition_type": "threshold",
         "condition_metric": "hp_lead", "condition_op": ">",
         "condition_threshold": 0,
         "actions": [dict(DRAFT_LIMIEL_SUMMON)]},
        {"trigger": "evolve", "condition_type": "threshold",
         "condition_metric": "hp_lead", "condition_op": ">",
         "condition_threshold": 0,
         "actions": [dict(DRAFT_LIMIEL_SUMMON)]}]}
# 10704110 特別註記目標‧赫萊哈妮(cost 6 從者 1/4):【攻擊時】
# 如果對從者卡進行攻擊,使這張卡片獲得【障壁】,使交戰對象獲得
# 「無法攻擊從者或主戰者」與「自己的回合結束時,使這張卡片消失」。
# 謝幕曲紋章官方未定義,不在草稿內。
DRAFT_HELHANI = {
    "target_mode": "none", "keywords": [],
    "branches": [{
        "trigger": "strike",
        "condition_type": "strike_vs_follower",
        "actions": [{"action_type": "gain_keyword",
                     "keyword": "barrier", "target": "self"},
                    {"action_type": "mark_vanish",
                     "target": "attacker"}]}]}
# 10932120 高潔的哲學家(cost 3 從者 2/3):【入場曲】使自己手牌
# 中全部的卡片返回牌堆中,由牌堆抽 X 張,X=因這張卡片而返回牌堆
# 的卡片張數。出牌時此卡已離手,洗的是其餘手牌(不含自身)。
DRAFT_PHILOSOPHER = {
    "target_mode": "none", "keywords": [],
    "branches": [{
        "trigger": "fanfare",
        "condition_type": "none",
        "actions": [{"action_type": "shuffle_hand_to_deck",
                     "value": 99},
                    {"action_type": "draw", "value": 1,
                     "value_source": "last_shuffled_count"}]}]}


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=99)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _follower(name, atk=2, hp=2):
    return Follower(_card(name, atk=atk, hp=hp), summon_sick=False)


class TestStep99D1Validator(unittest.TestCase):
    def test_four_drafts_validate(self):
        for label, draft in (
                ("10811110", DRAFT_MARLON),
                ("10851130", DRAFT_LIMIEL),
                ("10704110", DRAFT_HELHANI),
                ("10932120", DRAFT_PHILOSOPHER)):
            self.assertTrue(validate_override_effects(draft, label))

    def test_new_enum_members_present(self):
        self.assertIn("board_count_diff", typing.get_args(ValueSource))
        self.assertIn("hp_lead", typing.get_args(ValueSource))
        self.assertIn("last_shuffled_count",
                      typing.get_args(ValueSource))
        self.assertIn("strike_vs_follower",
                      typing.get_args(ConditionType))
        self.assertIn("mark_vanish", typing.get_args(ActionType))

    def test_bat_token_stats(self):
        # Step99 D1 補表:蝙蝠 1費1/1(10852110/10653110 同文)
        hit = lookup_token("蝙蝠")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                         (1, 1, 1))


class TestStep99D1BoardCountDiff(unittest.TestCase):
    def test_metric_clamps_at_zero(self):
        env = _env()
        env.boards[0] = [_follower("己1"), _follower("己2"),
                         _follower("己3")]
        env.boards[1] = [_follower("敵1"), _follower("敵2")]
        # 敵 2 - 己 3 = -1 → 夾取 0
        self.assertEqual(env._metric("board_count_diff", 0), 0)
        env.boards[1] = [_follower(f"敵{i}") for i in range(5)]
        # 敵 5 - 己 3 = 2
        self.assertEqual(env._metric("board_count_diff", 0), 2)

    def test_fanfare_destroys_x_random(self):
        env = _env()
        env.boards[1] = [_follower(f"敵從者{i}", atk=2, hp=2)
                         for i in range(3)]
        marlon = _card("昔日的天秤‧馬龍", atk=6, hp=6, cost=7,
                       branches=DRAFT_MARLON["branches"])
        env.hands[0] = [marlon]
        env.step(0)  # 打出馬龍:敵 3 - 己 1(馬龍已在場)= 2
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "昔日的天秤‧馬龍")
        self.assertEqual(len(env.boards[1]), 1)

    def test_x_le_zero_destroys_nothing(self):
        env = _env()
        env.boards[0] = [_follower("己方從者", atk=2, hp=2)]
        env.boards[1] = [_follower("敵方從者", atk=2, hp=2)]
        marlon = _card("昔日的天秤‧馬龍", atk=6, hp=6, cost=7,
                       branches=DRAFT_MARLON["branches"])
        env.hands[0] = [marlon]
        env.step(0)  # 敵 1 - 己 2(馬龍+既有)= -1 → 0,不破壞
        self.assertEqual(len(env.boards[1]), 1)
        self.assertEqual(env.boards[1][0].name, "敵方從者")

    def test_equal_boards_no_destroy(self):
        env = _env()
        env.boards[1] = [_follower("敵方從者", atk=2, hp=2)]
        marlon = _card("昔日的天秤‧馬龍", atk=6, hp=6, cost=7,
                       branches=DRAFT_MARLON["branches"])
        env.hands[0] = [marlon]
        env.step(0)  # 敵 1 - 己 1(馬龍)= 0,不破壞
        self.assertEqual(len(env.boards[1]), 1)


class TestStep99D1HpLead(unittest.TestCase):
    def test_metric_hp_lead(self):
        env = _env()
        env.hp = [15, 12]
        self.assertEqual(env._metric("hp_lead", 0), 3)
        self.assertEqual(env._metric("hp_lead", 1), -3)
        env.hp = [12, 12]
        self.assertEqual(env._metric("hp_lead", 0), 0)
        env.hp = [10, 18]
        self.assertEqual(env._metric("hp_lead", 0), -8)

    def test_threshold_condition_semantics(self):
        env = _env()
        br = {"condition_type": "threshold",
              "condition_metric": "hp_lead", "condition_op": ">",
              "condition_threshold": 0}
        env.hp = [15, 12]
        self.assertTrue(env._condition_met(br, 0, {}))
        env.hp = [12, 12]  # 平手不發動
        self.assertFalse(env._condition_met(br, 0, {}))
        env.hp = [10, 18]  # 落後不發動
        self.assertFalse(env._condition_met(br, 0, {}))

    def test_fanfare_summons_bats_when_leading(self):
        env = _env()
        env.hp = [15, 12]
        limiel = _card("俏麗惡魔‧莉蜜兒", atk=1, hp=1, cost=2,
                       branches=DRAFT_LIMIEL["branches"])
        env.hands[0] = [limiel]
        env.step(0)
        names = [f.name for f in env.boards[0]]
        self.assertEqual(names.count("蝙蝠"), 2)
        bats = [f for f in env.boards[0] if f.name == "蝙蝠"]
        for bat in bats:
            self.assertEqual((bat.atk, bat.hp), (1, 1))
            self.assertEqual(bat.card_data.get("cost"), 1)

    def test_fanfare_no_bats_when_tied(self):
        env = _env()
        env.hp = [12, 12]
        limiel = _card("俏麗惡魔‧莉蜜兒", atk=1, hp=1, cost=2,
                       branches=DRAFT_LIMIEL["branches"])
        env.hands[0] = [limiel]
        env.step(0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["俏麗惡魔‧莉蜜兒"])

    def test_evolve_branch_same_condition(self):
        env = _env()
        env.hp = [15, 12]
        limiel_f = _follower("俏麗惡魔‧莉蜜兒", atk=1, hp=1)
        limiel_f.card_data = _card(
            "俏麗惡魔‧莉蜜兒", atk=1, hp=1, cost=2,
            branches=DRAFT_LIMIEL["branches"])
        env.boards[0] = [limiel_f]
        env.execute_compiled_branches(
            limiel_f.card_data, "evolve", owner=0,
            self_follower=limiel_f)
        names = [f.name for f in env.boards[0]]
        self.assertEqual(names.count("蝙蝠"), 2)
        # 落後時進化亦不召喚
        env2 = _env()
        env2.hp = [10, 18]
        limiel_f2 = _follower("俏麗惡魔‧莉蜜兒", atk=1, hp=1)
        limiel_f2.card_data = _card(
            "俏麗惡魔‧莉蜜兒", atk=1, hp=1, cost=2,
            branches=DRAFT_LIMIEL["branches"])
        env2.boards[0] = [limiel_f2]
        env2.execute_compiled_branches(
            limiel_f2.card_data, "evolve", owner=0,
            self_follower=limiel_f2)
        self.assertEqual([f.name for f in env2.boards[0]],
                         ["俏麗惡魔‧莉蜜兒"])


class TestStep99D1StrikeVsFollower(unittest.TestCase):
    def test_condition_direct(self):
        env = _env()
        br = {"condition_type": "strike_vs_follower"}
        self.assertTrue(env._condition_met(
            br, 0, {}, strike_vs_follower=True))
        self.assertFalse(env._condition_met(
            br, 0, {}, strike_vs_follower=False))
        # 非 strike 脈絡(None)不臆測發動
        self.assertFalse(env._condition_met(br, 0, {}))

    def test_attack_follower_grants_barrier_and_marks(self):
        env = _env()
        helhani = Follower(
            _card("特別註記目標‧赫萊哈妮", atk=1, hp=4, cost=6,
                  branches=DRAFT_HELHANI["branches"]),
            summon_sick=False)
        # Step106C：防禦者取 0 攻——障壁會吸收首次傷害並消失
        # （_damage_follower Step70 語意，test_step70 已釘住）；
        # 若防禦者 2 攻反擊，會在同場戰鬥中耗掉剛授予的障壁
        # （赫萊哈妮 hp 不變、barrier 變 False），無法驗證授予。
        defender = _follower("敵方從者", atk=0, hp=2)
        env.boards[0] = [helhani]
        env.boards[1] = [defender]
        env.step(127 + 0 * 6 + 1)  # 攻擊敵方戰場第 1 張從者
        self.assertTrue(helhani.barrier)
        self.assertTrue(defender.cannot_attack)
        self.assertTrue(defender.vanish_at_own_turn_end)
        # 戰鬥仍結算:赫萊哈妮 1 攻打 2 血防禦者,雙方皆存活;
        # 防禦者 0 攻無反擊傷害,赫萊哈妮 hp 不變、障壁保留
        self.assertEqual(defender.hp, 1)
        self.assertEqual(helhani.hp, 4)

    def test_attack_leader_no_trigger(self):
        env = _env()
        helhani = Follower(
            _card("特別註記目標‧赫萊哈妮", atk=1, hp=4, cost=6,
                  branches=DRAFT_HELHANI["branches"]),
            summon_sick=False)
        env.boards[0] = [helhani]
        env.boards[1] = [_follower("敵方從者", atk=2, hp=2)]
        env.step(127 + 0 * 6 + 0)  # 攻擊敵方主戰者
        self.assertFalse(helhani.barrier)
        self.assertFalse(env.boards[1][0].cannot_attack)
        self.assertFalse(
            env.boards[1][0].vanish_at_own_turn_end)
        self.assertEqual(env.hp[1], 19)  # 1 攻打臉照常結算

    def test_marked_survives_attacker_turn_end(self):
        env = _env()
        helhani = Follower(
            _card("特別註記目標‧赫萊哈妮", atk=1, hp=4, cost=6,
                  branches=DRAFT_HELHANI["branches"]),
            summon_sick=False)
        defender = _follower("敵方從者", atk=2, hp=2)
        env.boards[0] = [helhani]
        env.boards[1] = [defender]
        env.step(127 + 0 * 6 + 1)
        env.step(158)  # 攻擊者回合結束:被標記者不消失
        self.assertEqual(len(env.boards[1]), 1)
        self.assertTrue(env.boards[1][0].cannot_attack)
        self.assertTrue(env.boards[1][0].vanish_at_own_turn_end)
        # 被標記者在其自己回合無法攻擊(legal mask 全 0)
        mask = env.get_legal_mask()
        self.assertEqual(mask[127:133].sum(), 0.0)

    def test_marked_vanishes_at_own_turn_end(self):
        env = _env()
        helhani = Follower(
            _card("特別註記目標‧赫萊哈妮", atk=1, hp=4, cost=6,
                  branches=DRAFT_HELHANI["branches"]),
            summon_sick=False)
        defender = _follower("敵方從者", atk=2, hp=2)
        env.boards[0] = [helhani]
        env.boards[1] = [defender]
        env.step(127 + 0 * 6 + 1)
        env.step(158)  # 攻擊者回合結束
        self.assertEqual(env.active, 1)
        grave_before = env.graveyard[1]
        env.step(158)  # 被標記者持有者回合結束:消失
        self.assertEqual(env.boards[1], [])
        # 放逐:不進墓地(非破壞,不觸發謝幕曲)
        self.assertEqual(env.graveyard[1], grave_before)


class TestStep99D1LastShuffledCount(unittest.TestCase):
    def test_shuffle_then_draw_same_count(self):
        env = _env()
        philo = _card("高潔的哲學家", atk=2, hp=3, cost=3,
                      branches=DRAFT_PHILOSOPHER["branches"])
        env.hands[0] = [philo,
                        _card("手牌A", atk=1, hp=1, cost=1),
                        _card("手牌B", atk=1, hp=1, cost=2),
                        _card("手牌C", atk=1, hp=1, cost=3)]
        deck_before = len(env.decks[0])
        env.step(0)  # 打出哲學家:其餘 3 張洗回,再抽 3 張
        self.assertEqual(env.last_shuffled_count[0], 3)
        self.assertEqual(len(env.hands[0]), 3)
        self.assertEqual(len(env.decks[0]), deck_before)
        self.assertEqual(len(env.boards[0]), 1)

    def test_empty_hand_draws_nothing(self):
        env = _env()
        philo = _card("高潔的哲學家", atk=2, hp=3, cost=3,
                      branches=DRAFT_PHILOSOPHER["branches"])
        env.hands[0] = [philo]  # 出牌後手牌為空
        env.step(0)
        self.assertEqual(env.last_shuffled_count[0], 0)
        self.assertEqual(env.hands[0], [])

    def test_partial_shuffle_counts_actual(self):
        env = _env()
        spell = _card("洗牌法術", cost=1, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "shuffle_hand_to_deck",
                         "value": 2}]}])
        spell["type"] = "spell"
        env.hands[0] = [_card(f"手牌{i}", atk=1, hp=1, cost=i + 1)
                        for i in range(4)]
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        self.assertEqual(env.last_shuffled_count[0], 2)
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(env._metric("last_shuffled_count", 0), 2)

    def test_draw_reads_last_shuffled_via_value_source(self):
        env = _env()
        env.last_shuffled_count[0] = 2
        spell = _card("抽牌法術", cost=1, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "draw", "value": 1,
                         "value_source": "last_shuffled_count"}]}])
        spell["type"] = "spell"
        env.hands[0] = []
        deck_before = len(env.decks[0])
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(len(env.decks[0]), deck_before - 2)


if __name__ == "__main__":
    unittest.main()
