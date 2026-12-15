# -*- coding: utf-8 -*-
"""Step103A2：單張手牌指定機制——手牌從者 buff（10853110）與手牌
單張魔力增幅（10931120）。

新增 action：buff_hand_follower_single（指定 1 張自己手牌從者
+value/+secondary）、spellboost_hand_single（指定 1 張自己手牌
擁有【魔力增幅時】的卡片，發動 value 次魔力增幅：該卡
spellboost_count +value，且僅其 hand_spellboost 分支觸發 value
次）。新增 target：chosen_my_hand_follower、chosen_my_hand_spellboost。

手牌指定無 ACTION_SIZE 槽位（t_idx 只編戰場目標），故 sim 以啟發式
近似玩家選擇：buff 取攻血合計最高（次高印刷費用）、增幅取印刷費用
最高（次高攻血合計），全同取手牌中最前者；無符合卡時不發動。
測試在本環境不執行，留待本機驗證。
"""
import json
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
    ActionType, TargetType, validate_override_effects)
from config import ACTION_SIZE, GLOBAL_DIM  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


# --- Step103A2 更新後的 2 筆覆寫 effects（與 effect_overrides.json 同步） ---
# 10853110 誠實的詛咒師‧絲姞（official_cht）：入場曲指定 1 張敵方
# 從者 -0/-3；進化時指定 1 張自己手牌中的從者卡 +3/+0。
EFFECTS_SUZY = {
    "target_mode": "opp_follower", "keywords": [], "evo_keywords": [],
    "branches": [
        {"trigger": "fanfare", "condition_type": "none", "actions": [
            {"action_type": "buff_follower",
             "target": "chosen_opp_follower", "value": 0,
             "secondary_value": -3}]},
        {"trigger": "evolve", "condition_type": "none", "actions": [
            {"action_type": "buff_hand_follower_single",
             "target": "chosen_my_hand_follower", "value": 3,
             "secondary_value": 0}]},
    ]}
# 10931120 造鑰之靈（official_cht）：入場曲指定 1 張敵方從者 7 傷、
# 敵方主戰者 4 傷；進化時指定 1 張自己手牌中擁有【魔力增幅時】的
# 卡片，使其發動 4 次魔力增幅。
EFFECTS_KEY = {
    "target_mode": "opp_follower", "keywords": [], "evo_keywords": [],
    "branches": [
        {"trigger": "fanfare", "condition_type": "none", "actions": [
            {"action_type": "dmg_follower",
             "target": "chosen_opp_follower", "value": 7},
            {"action_type": "dmg_face", "target": "opp_leader",
             "value": 4}]},
        {"trigger": "evolve", "condition_type": "none", "actions": [
            {"action_type": "spellboost_hand_single",
             "target": "chosen_my_hand_spellboost", "value": 4}]},
    ]}

_UPDATED = (
    ("10853110", EFFECTS_SUZY),
    ("10931120", EFFECTS_KEY),
)


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _suzy_card():
    return _card("誠實的詛咒師‧絲姞", atk=3, hp=3, cost=4,
                 target="opp_follower", effects_v2=EFFECTS_SUZY)


def _key_card():
    return _card("造鑰之靈", atk=4, hp=3, cost=7,
                 target="opp_follower", effects_v2=EFFECTS_KEY)


def _sb_card(name, cost, atk=0, hp=0, threshold=None):
    """擁有【魔力增幅時】的手牌卡：每次增幅 cost_reduce_self 1
    且 gain_faith 1（計數用，證明觸發次數；Step136 起證據為場上護符攜帶數，不再作自由計數器）；threshold 給定時
    另加一條 spellboost 計數門檻分支。"""
    branches = [
        {"trigger": "hand_spellboost", "condition_type": "none",
         "actions": [{"action_type": "cost_reduce_self", "value": 1}]},
        {"trigger": "hand_spellboost", "condition_type": "none",
         "actions": [{"action_type": "gain_faith", "value": 1}]},
    ]
    if threshold is not None:
        branches.append(
            {"trigger": "hand_spellboost",
             "condition_type": "spellboost",
             "condition_threshold": threshold,
             "actions": [{"action_type": "gain_faith",
                          "value": 10}]})
    return _card(name, atk=atk, hp=hp, cost=cost, type="spell",
                 branches=branches)


def _env():
    env = SVHeadlessEnv([], [], seed=99)
    env.hands = [[], []]
    env.decks = [[_card("deck%d" % i) for i in range(20)],
                 [_card("oppdeck%d" % i) for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.faith_count = [0, 0]
    return env


class TestStep103A2ContractAndValidator(unittest.TestCase):
    def test_contract_unchanged(self):
        # 核心契約：ACTION_SIZE=160、GLOBAL_DIM=18 不動。
        self.assertEqual(ACTION_SIZE, 160)
        self.assertEqual(GLOBAL_DIM, 18)

    def test_new_enum_members_exist(self):
        actions = typing.get_args(ActionType)
        for name in ("buff_hand_follower_single",
                     "spellboost_hand_single"):
            self.assertIn(name, actions)
        targets = typing.get_args(TargetType)
        for name in ("chosen_my_hand_follower",
                     "chosen_my_hand_spellboost"):
            self.assertIn(name, targets)

    def test_two_updated_effects_validate(self):
        for _cid, effects in _UPDATED:
            self.assertTrue(validate_override_effects(effects, _cid))

    def test_overrides_json_matches(self):
        path = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2",
                            "effect_overrides.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        by_id = {}
        for entry in data["overrides"]:
            for cid in entry.get("card_ids", []):
                by_id[str(cid)] = entry
        for cid, effects in _UPDATED:
            entry = by_id[cid]
            self.assertEqual(entry["effects"], effects)
            # [近似] 已解除
            self.assertNotIn("[近似]", entry.get("reading_notes", ""))
            self.assertEqual(entry.get("mode"), "replace")


class TestStep103A2BuffHandSingle(unittest.TestCase):
    def test_buff_single_only_best_hand_follower(self):
        # 只 buff 攻血合計最高的手牌從者，其餘手牌不動。
        env = _env()
        big = _card("大從者", atk=5, hp=5, cost=5)
        small = _card("小從者", atk=2, hp=2, cost=2)
        spell = _card("法術", atk=0, hp=0, cost=1, type="spell")
        opp_big = _card("敵大從者", atk=6, hp=6, cost=6)
        env.hands[0] = [small, spell, big]
        env.hands[1] = [opp_big]
        env.execute_compiled_branches(
            _suzy_card(), trigger="evolve", owner=0)
        self.assertEqual((big["atk"], big["hp"]), (8, 5))
        self.assertEqual((small["atk"], small["hp"]), (2, 2))
        self.assertEqual((spell["atk"], spell["hp"]), (0, 0))
        self.assertEqual((opp_big["atk"], opp_big["hp"]), (6, 6))

    def test_buff_single_tie_breaks_by_cost(self):
        # 攻血合計相同時取印刷費用較高者。
        env = _env()
        cheap = _card("廉價從者", atk=3, hp=3, cost=2)
        pricey = _card("高費從者", atk=3, hp=3, cost=5)
        env.hands[0] = [cheap, pricey]
        env.execute_compiled_branches(
            _suzy_card(), trigger="evolve", owner=0)
        self.assertEqual((pricey["atk"], pricey["hp"]), (6, 3))
        self.assertEqual((cheap["atk"], cheap["hp"]), (3, 3))

    def test_buff_single_no_follower_noop(self):
        # 手牌無從者（只有法術/護符）時不發動、不報錯。
        env = _env()
        spell = _card("法術", atk=0, hp=0, cost=1, type="spell")
        amulet = _card("護符", atk=0, hp=0, cost=2, type="amulet")
        env.hands[0] = [spell, amulet]
        env.execute_compiled_branches(
            _suzy_card(), trigger="evolve", owner=0)
        self.assertEqual(len(env.hands[0]), 2)

    def test_buff_single_empty_hand_noop(self):
        env = _env()
        env.hands[0] = []
        env.execute_compiled_branches(
            _suzy_card(), trigger="evolve", owner=0)
        self.assertEqual(env.hands[0], [])


def _hand_card(env, name):
    """Step106 B：依名稱取手牌最新 dict。sim 的單張增幅
    （_apply_spellboost_to_hand_card）以複本取代手牌槽位（與全
    體版同例，避免改到牌堆共用參照），故增幅後須從 env.hands
    讀取；測試原先持有的舊參照看不到 spellboost_count /
    cost_reduction。"""
    for c in env.hands[0]:
        if c.get("name") == name:
            return c
    raise AssertionError("hand card missing: %s" % name)


class TestStep103A2SpellboostHandSingle(unittest.TestCase):
    def test_spellboost_single_only_chosen_card(self):
        # 只增幅費用最高的【魔力增幅時】卡 4 次；其餘手牌計數
        # 與觸發皆不受影響（全體版 spellboost_hand 會全部 +4）。
        env = _env()
        plain = _card("普通從者", atk=2, hp=2, cost=3)
        cheap_sb = _sb_card("廉價增幅卡", cost=2)
        big_sb = _sb_card("高費增幅卡", cost=5)
        env.hands[0] = [plain, cheap_sb, big_sb]
        env.execute_compiled_branches(
            _key_card(), trigger="evolve", owner=0)
        big = _hand_card(env, "高費增幅卡")
        cheap = _hand_card(env, "廉價增幅卡")
        plain_c = _hand_card(env, "普通從者")
        self.assertEqual(big.get("spellboost_count"), 4)
        self.assertEqual(big.get("cost_reduction"), 4)
        self.assertEqual(env.faith_count[0], 4)
        self.assertEqual(cheap.get("spellboost_count", 0), 0)
        self.assertEqual(cheap.get("cost_reduction", 0), 0)
        self.assertEqual(plain_c.get("spellboost_count", 0), 0)

    def test_spellboost_single_effect_fires_four_times(self):
        # 【魔力增幅時】效果確實觸發 4 次：cost_reduce_self 累積
        # 4（非只加數字），gain_faith 計數亦為 4。
        env = _env()
        sb = _sb_card("增幅卡", cost=3)
        env.hands[0] = [sb]
        env.execute_compiled_branches(
            _key_card(), trigger="evolve", owner=0)
        sb = _hand_card(env, "增幅卡")
        self.assertEqual(sb.get("spellboost_count"), 4)
        self.assertEqual(sb.get("cost_reduction"), 4)
        self.assertEqual(env.faith_count[0], 4)

    def test_spellboost_single_threshold_sees_new_count(self):
        # 計數先加滿再逐次觸發：門檻 4 的分支在 4 次觸發中皆
        # 讀到新計數 4，額外效果發動 4 次（gain_faith +40）。
        env = _env()
        sb = _sb_card("門檻增幅卡", cost=3, threshold=4)
        env.hands[0] = [sb]
        env.execute_compiled_branches(
            _key_card(), trigger="evolve", owner=0)
        sb = _hand_card(env, "門檻增幅卡")
        self.assertEqual(sb.get("spellboost_count"), 4)
        # 4 次基礎觸發（+1x4）+ 門檻分支 1 次（+10）=14；
        # 線JZ255 Nai定版：信仰值無累計上限，不夾 10
        self.assertEqual(env.faith_count[0], 14)

    def test_spellboost_single_no_target_noop(self):
        # 手牌無【魔力增幅時】卡時不發動、不報錯。
        env = _env()
        plain = _card("普通從者", atk=2, hp=2, cost=3)
        spell = _card("普通法術", atk=0, hp=0, cost=1, type="spell")
        env.hands[0] = [plain, spell]
        env.execute_compiled_branches(
            _key_card(), trigger="evolve", owner=0)
        self.assertEqual(plain.get("spellboost_count", 0), 0)
        self.assertEqual(spell.get("spellboost_count", 0), 0)
        self.assertEqual(env.faith_count[0], 0)


if __name__ == "__main__":
    unittest.main()
