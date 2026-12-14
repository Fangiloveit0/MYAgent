# -*- coding: utf-8 -*-
"""Step91：schema/sim 擴充（double_attack 可授予、手牌消失、
融合消費合計、copy_to_hand 登記 _last_added_hand），
讓 Step 90 未寫成的 4 張卡可以寫。測試在本環境不執行，留待本機驗證。"""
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

from compile_effects_llm import validate_override_effects  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


# --- Step 92 待寫入 effect_overrides.json 的 4 張草稿（本檔同步驗證） ---
# 90034350 宏大的回歸：指定1張自己戰場上的從者卡，使其獲得
# 「1回合中可進行2次攻擊」。
DRAFT_GRAND_RETURN = {
    "target_mode": "my_follower", "keywords": [],
    "branches": [{
        "trigger": "fanfare",
        "actions": [{"action_type": "gain_keyword",
                     "keyword": "double_attack",
                     "target": "chosen_my_follower",
                     "duration": "until_end_of_turn"}]}]}
# 90061140 地害之兔：進場時隨機使1張自己手牌中消費最低的卡片消失，
# 使這張卡片進化；謝幕曲給予敵方的主戰者2點傷害。
DRAFT_RABBIT = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare",
         "actions": [
             {"action_type": "banish_hand", "value": 1},
             {"action_type": "evolve_follower", "target": "self"}]},
        {"trigger": "last_words",
         "actions": [{"action_type": "dmg_face", "value": 2,
                      "target": "opp_leader"}]}]}
# 90072110 進攻的創造物：融合創造物卡片，依融合卡片消費之合計變身
# （1→α、2→β、3以上→γ）；突進。
DRAFT_ATTACK_ARTIFACT = {
    "target_mode": "none", "keywords": ["rush"],
    "fusion_target": "創造物",
    "branches": [
        {"trigger": "fanfare", "condition_type": "threshold",
         "condition_metric": "self_fusion_cost_sum",
         "condition_op": "==", "condition_threshold": 1,
         "actions": [{"action_type": "transform_follower",
                      "token_name": "破滅的創造物α", "value": 3,
                      "hp_value": 5, "target": "self"}]},
        {"trigger": "fanfare", "condition_type": "threshold",
         "condition_metric": "self_fusion_cost_sum",
         "condition_op": "==", "condition_threshold": 2,
         "actions": [{"action_type": "transform_follower",
                      "token_name": "破滅的創造物β", "value": 4,
                      "hp_value": 4, "target": "self"}]},
        {"trigger": "fanfare", "condition_type": "threshold",
         "condition_metric": "self_fusion_cost_sum",
         "condition_op": ">=", "condition_threshold": 3,
         "actions": [{"action_type": "transform_follower",
                      "token_name": "破滅的創造物γ", "value": 5,
                      "hp_value": 3, "target": "self"}]}]}
# 90074320 天斧的深淵：指定1張自己戰場上原始消費5以上的從者卡，
# 將1張與其同名的卡片以非公開形式增加到手牌中，使其消費-3。
DRAFT_AXE_ABYSS = {
    "target_mode": "my_follower", "keywords": [],
    "branches": [{
        "trigger": "fanfare",
        "actions": [
            {"action_type": "copy_to_hand",
             "target": "chosen_my_follower",
             "filter_cost_min": 5},
            {"action_type": "cost_reduce_hand", "value": 3,
             "target": "just_added_hand"}]}]}


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=91)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env



def _fuse_then_play(env):
    """融合自選後打出：重現舊測試的融合選擇（具名每種一張、
    已登記種類不重融；無具名只融第一張合格素材），再 step(0)。"""
    hand = env.hands[env.active]
    if hand:
        v2 = hand[0].get("effects_v2") or {}
        names = v2.get("fusion_target_names") or []
        if isinstance(names, str):
            names = [names]
        seen = set(hand[0].get("fused_kinds") or [])
        while True:
            j = next((k for k in range(1, len(hand))
                      if env._fusion_legal(env.active, 0, k)
                      and (not names or hand[k].get("name")
                           not in seen)), None)
            if j is None:
                break
            seen.add(hand[j].get("name"))
            assert env.step(165 + j)
            if not names:
                break
    return env.step(0)


class TestValidatorAcceptsStep91(unittest.TestCase):
    def test_four_drafts_validate(self):
        for label, draft in (
                ("90034350", DRAFT_GRAND_RETURN),
                ("90061140", DRAFT_RABBIT),
                ("90072110", DRAFT_ATTACK_ARTIFACT),
                ("90074320", DRAFT_AXE_ABYSS)):
            self.assertTrue(validate_override_effects(draft, label))

    def test_destroyed_token_stats(self):
        # Step91 靜態表補破滅的創造物α/β/γ：身材與回合結束效果。
        # Step99B／102：α 另有手牌融合分支（official_cht 90073110
        # 官方原文：融合種類數為 2 時變身為卓絕的創造物Ω），故
        # α 為 2 分支（hand_fusion＋end_of_turn），β/γ 仍為
        # 1 分支（end_of_turn）；與 effect_overrides.json
        # 90073110 覆寫及 token_stats.py 靜態表一致。
        expected_triggers = {
            "破滅的創造物α": ["hand_fusion", "end_of_turn"],
            "破滅的創造物β": ["end_of_turn"],
            "破滅的創造物γ": ["end_of_turn"],
        }
        for name, atk, hp in (("破滅的創造物α", 3, 5),
                              ("破滅的創造物β", 4, 4),
                              ("破滅的創造物γ", 5, 3)):
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                             (atk, hp, 5), name)
            branches = hit["effects_v2"]["branches"]
            self.assertEqual([b["trigger"] for b in branches],
                             expected_triggers[name], name)


class TestDoubleAttackGrant(unittest.TestCase):
    def test_gain_keyword_double_attack_then_expire(self):
        env = _env()
        target = Follower(_card("目標從者", atk=3, hp=3),
                          summon_sick=False)
        env.boards[0] = [target]
        spell = _card("宏大的回歸", cost=1, branches=[
            DRAFT_GRAND_RETURN["branches"][0]])
        spell["type"] = "spell"
        env.execute_compiled_branches(
            spell, "fanfare", owner=0, chosen_my=0)
        self.assertTrue(target.double_attack)
        self.assertEqual(target.attack_count, 2)
        # 本回合結束到期：還原為 1 次攻擊
        target.remove_temp_effects()
        self.assertFalse(target.double_attack)
        self.assertEqual(target.attack_count, 1)

    def test_innate_keywords_double_attack(self):
        f = Follower(_card("雙擊從者", atk=2, hp=2,
                           keywords=["double_attack"]),
                     summon_sick=False)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)

    def test_temp_double_attack_keeps_innate_attack_count_3(self):
        f = Follower(_card("武皇從者", atk=2, hp=2), summon_sick=False)
        f.attack_count = 3
        f.apply_keyword("double_attack", "until_end_of_turn")
        self.assertEqual(f.attack_count, 3)
        f.remove_temp_effects()
        self.assertEqual(f.attack_count, 3)


class TestBanishHand(unittest.TestCase):
    def test_banish_lowest_cost_no_graveyard_no_discarded(self):
        env = _env()
        rabbit = _card("地害之兔", atk=1, hp=1, cost=2,
                       branches=DRAFT_RABBIT["branches"])
        cheap = _card("一費卡", atk=1, hp=1, cost=1)
        mid = _card("三費卡", atk=1, hp=1, cost=3)
        pricey = _card("五費卡", atk=1, hp=1, cost=5)
        env.hands[0] = [rabbit, pricey, cheap, mid]
        _fuse_then_play(env)  # 打出地害之兔
        names = [c["name"] for c in env.hands[0]]
        self.assertEqual(sorted(names), ["三費卡", "五費卡"])
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.graveyard_cards[0], [])
        # 進化 +2/+2
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual((env.boards[0][0].atk,
                          env.boards[0][0].hp), (3, 3))


class TestFusionCostSum(unittest.TestCase):
    def test_fuse_action_accumulates_cost_sum(self):
        env = _env()
        env.hands[0] = [_card("一費", atk=1, hp=1, cost=1),
                        _card("二費", atk=1, hp=1, cost=2),
                        _card("五費", atk=1, hp=1, cost=5)]
        fuse_card = _card("融合卡", cost=1, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "fuse", "value": 2}]}])
        env.execute_compiled_branches(fuse_card, "fanfare", owner=0)
        self.assertEqual(env.fusion_count[0], 2)
        self.assertEqual(env.fusion_cost_sum[0], 3)
        self.assertEqual([c["name"] for c in env.hands[0]], ["五費"])
        self.assertEqual(env.graveyard[0], 2)

    def test_attack_artifact_transforms_by_fused_cost(self):
        cases = [(1, "破滅的創造物α", 3, 5),
                 (2, "破滅的創造物β", 4, 4),
                 (3, "破滅的創造物γ", 5, 3)]
        for mat_cost, want_name, want_atk, want_hp in cases:
            env = _env()
            art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                        keywords=["rush"],
                        branches=DRAFT_ATTACK_ARTIFACT["branches"])
            art["effects_v2"]["fusion_target"] = "創造物"
            mat = _card("古老的創造物", atk=1, hp=1, cost=mat_cost)
            env.hands[0] = [art, mat]
            _fuse_then_play(env)  # 打出進攻的創造物，自動融合 1 張素材
            self.assertEqual(env.fusion_cost_sum[0], mat_cost)
            self.assertEqual(len(env.boards[0]), 1)
            got = env.boards[0][0]
            self.assertEqual(got.name, want_name)
            self.assertEqual((got.atk, got.hp), (want_atk, want_hp))
            # 變身後帶回合結束效果
            triggers = [b.get("trigger") for b in
                        got.card_data["effects_v2"]["branches"]]
            self.assertIn("end_of_turn", triggers)

    def test_attack_artifact_unfused_stays(self):
        env = _env()
        art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                    keywords=["rush"],
                    branches=DRAFT_ATTACK_ARTIFACT["branches"])
        art["effects_v2"]["fusion_target"] = "創造物"
        env.hands[0] = [art]
        _fuse_then_play(env)
        self.assertEqual(env.fusion_cost_sum[0], 0)
        self.assertEqual(env.boards[0][0].name, "進攻的創造物")
        self.assertEqual((env.boards[0][0].atk,
                          env.boards[0][0].hp), (5, 1))


class TestCopyToHandRegistersLastAdded(unittest.TestCase):
    def test_cost_reduce_hits_only_the_copy(self):
        env = _env()
        target = Follower(_card("目標從者", atk=2, hp=2, cost=5),
                          summon_sick=False)
        env.boards[0] = [target]
        other = _card("其他五費", atk=1, hp=1, cost=5)
        cheap = _card("一費卡", atk=1, hp=1, cost=1)
        env.hands[0] = [other, cheap]
        spell = _card("天斧的深淵", cost=0,
                      branches=DRAFT_AXE_ABYSS["branches"])
        spell["type"] = "spell"
        env.execute_compiled_branches(
            spell, "fanfare", owner=0, chosen_my=0)
        self.assertEqual(len(env.hands[0]), 3)
        self.assertEqual(env._last_added_hand[0]["name"], "目標從者")
        by_name = {}
        for c in env.hands[0]:
            by_name.setdefault(c["name"], []).append(c)
        self.assertEqual(len(by_name["目標從者"]), 1)
        self.assertEqual(env._effective_cost(by_name["目標從者"][0]),
                         2)
        self.assertEqual(env._effective_cost(by_name["其他五費"][0]),
                         5)


if __name__ == "__main__":
    unittest.main()
