# -*- coding: utf-8 -*-
"""Step99B：融合相關機制（fusion-kind-count、in-hand fusion
transform + unusable、faith random X/Y/Z split）。

測試在本環境不執行，留待本機驗證（與 test_step91 相同做法）。

Step 100 草稿（本檔同步驗證，寫入 effect_overrides.json 時以此為準）：
- 90073110 破滅的創造物α：見 DRAFT_ALPHA_90073110。
- 90071210 未來之核：見 DRAFT_FUTURE_CORE_90071210。
- 90071220 過往之核：見 DRAFT_PAST_CORE_90071220。
- 90034330 天晶的深淵：見 DRAFT_SKY_ABYSS_90034330。

已知限制（sim 近似，見各測試註記）：
- 自動融合（step）每次只融 1 張素材：α 的種類數==2 在單次
  出牌中不可達，需未來多素材自動融合擴充；種類 metric 與變身
  action 本身以 fuse action 累積／直接執行 hand_fusion 證明。
- transform_self_in_hand 只改寫執行中卡片 dict，不改已在場的
  Follower 實例欄位：僅用於出牌前（hand_fusion）與手牌素材
  （hand_fused_as_material），場上變身仍用 transform_follower。
- transform_follower 換新模板：變身後新形態不帶舊卡片級融合
  記錄（Step91 前例）；局級 fusion_count/cost_sum 保留。
"""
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


# --- Step 100 待寫入 effect_overrides.json 的草稿（本檔同步驗證） ---
# 90073110 破滅的創造物α：【融合】β或γ；融合種類為 2 時變身為
# 卓絕的創造物Ω；自己回合結束時回復主戰者 3。
DRAFT_ALPHA_90073110 = {
    "target_mode": "none", "keywords": [],
    "fusion_target": "破滅的創造物",
    "branches": [
        {"trigger": "hand_fusion",
         "condition_type": "threshold",
         "condition_metric": "self_fusion_kind_count",
         "condition_op": "==", "condition_threshold": 2,
         "actions": [{"action_type": "transform_self_in_hand",
                      "token_name": "卓絕的創造物Ω", "value": 10,
                      "hp_value": 10, "target": "self"}]},
        {"trigger": "end_of_turn", "condition_type": "none",
         "actions": [{"action_type": "heal", "value": 3,
                      "target": "my_leader"}]}]}
# 90071210 未來之核：【融合】創造物‧護符卡；被當作融合素材時
# 變身為『進攻的創造物』（留在手牌）；無法使用這張卡片。
DRAFT_FUTURE_CORE_90071210 = {
    "target_mode": "none", "keywords": [],
    "unusable": True,
    "fusion_target": "創造物‧護符卡",
    "branches": [
        {"trigger": "hand_fused_as_material",
         "condition_type": "none",
         "actions": [{"action_type": "transform_self_in_hand",
                      "token_name": "進攻的創造物", "value": 5,
                      "hp_value": 1, "target": "self"}]}]}
# 90071220 過往之核：同上，變身為『堡壘的創造物』。
DRAFT_PAST_CORE_90071220 = {
    "target_mode": "none", "keywords": [],
    "unusable": True,
    "fusion_target": "創造物‧護符卡",
    "branches": [
        {"trigger": "hand_fused_as_material",
         "condition_type": "none",
         "actions": [{"action_type": "transform_self_in_hand",
                      "token_name": "堡壘的創造物", "value": 1,
                      "hp_value": 5, "target": "self"}]}]}
# 90034330 天晶的深淵：召喚 1 張『天晶的魔手』，使其 +X/+X；
# 回復主戰者 Y；敵主戰者受 Z 傷；X+Y+Z 隨機拆分，合計=信仰值。
DRAFT_SKY_ABYSS_90034330 = {
    "target_mode": "none", "keywords": [],
    "branches": [{
        "trigger": "fanfare",
        "actions": [
            {"action_type": "summon_follower",
             "token_name": "天晶的魔手", "value": 1, "hp_value": 1,
             "secondary_value": 1},
            {"action_type": "faith_random_split",
             "target": "just_summoned"}]}]}
# 進攻的創造物 fanfare 變身分支（Step92 前例，核變身測試共用）。
DRAFT_ATTACK_ARTIFACT_BRANCHES = [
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
                  "hp_value": 3, "target": "self"}]}]
# 測試專用：fanfare 融合 2 張後，種類數==2 即變身為 Ω
# （證明 metric 可在一次出牌內累積並閘控變身；α 本身因自動
# 融合只融 1 張，單次出牌達不到 2，需未來擴充）。
DRAFT_FUSE_TRIAL_BRANCHES = [
    {"trigger": "fanfare", "condition_type": "none",
     "actions": [{"action_type": "fuse", "value": 2}]},
    {"trigger": "fanfare", "condition_type": "threshold",
     "condition_metric": "self_fusion_kind_count",
     "condition_op": "==", "condition_threshold": 2,
     "actions": [{"action_type": "transform_follower",
                  "token_name": "卓絕的創造物Ω", "value": 10,
                  "hp_value": 10, "target": "self"}]}]


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _core_card(draft, name, target_name, atk, hp):
    """核卡（未來/過往之核）：護符、創造物特徵（tribes 14）。"""
    card = _card(name, atk=atk, hp=hp,
                 branches=draft["branches"], type="amulet", cost=1,
                 tribes=[14])
    card["effects_v2"]["unusable"] = draft["unusable"]
    card["effects_v2"]["fusion_target"] = draft["fusion_target"]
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


def _alpha_card():
    card = _card("破滅的創造物α", atk=3, hp=5, cost=5,
                 branches=DRAFT_ALPHA_90073110["branches"])
    card["effects_v2"]["fusion_target"] = \
        DRAFT_ALPHA_90073110["fusion_target"]
    return card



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


class TestStep99BValidator(unittest.TestCase):
    def test_four_drafts_validate(self):
        for label, draft in (
                ("90073110", DRAFT_ALPHA_90073110),
                ("90071210", DRAFT_FUTURE_CORE_90071210),
                ("90071220", DRAFT_PAST_CORE_90071220),
                ("90034330", DRAFT_SKY_ABYSS_90034330)):
            self.assertTrue(validate_override_effects(draft, label))

    def test_unusable_is_known_top_field(self):
        # 未登錄的頂層欄位仍須被擋下（validator 白名單有效）
        bad = dict(DRAFT_FUTURE_CORE_90071210)
        bad["unusable_typo"] = True
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "typo")

    def test_unknown_trigger_and_action_rejected(self):
        bad = {"target_mode": "none", "keywords": [], "branches": [
            {"trigger": "hand_fusion_typo", "actions": []}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "trigger")
        bad2 = {"target_mode": "none", "keywords": [], "branches": [
            {"trigger": "fanfare", "actions": [
                {"action_type": "faith_random_splitt"}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad2, "action")


class TestStep99BFusionKindCount(unittest.TestCase):
    def test_auto_fusion_records_one_kind(self):
        env = _env()
        alpha = _alpha_card()
        beta = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        env.hands[0] = [alpha, beta]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(env.fusion_cost_sum[0], 5)
        got = env.boards[0][0]
        self.assertEqual(got.name, "破滅的創造物α")
        self.assertEqual((got.atk, got.hp), (3, 5))
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物β"])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=got.card_data), 1)
        # 素材 β 進墓地（未變身素材的既有行為不變）
        self.assertEqual([c["name"] for c in env.graveyard_cards[0]],
                         ["破滅的創造物β"])

    def test_no_material_kind_count_zero_stays(self):
        env = _env()
        env.hands[0] = [_alpha_card()]
        self.assertTrue(_fuse_then_play(env))
        got = env.boards[0][0]
        self.assertEqual(got.name, "破滅的創造物α")
        self.assertEqual(got.card_data.get("fused_kinds", []), [])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=got.card_data), 0)

    def test_fuse_action_dedupes_same_name(self):
        # 兩張同名 β：種類只計 1（fuse action 取費用最低者，
        # 兩張皆 5 費，穩定取手牌順序前兩張）。
        env = _env()
        trial = _card("融合試驗體", atk=2, hp=2, cost=1,
                      branches=[DRAFT_FUSE_TRIAL_BRANCHES[0]])
        beta1 = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        beta2 = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        env.hands[0] = [trial, beta1, beta2]
        self.assertTrue(_fuse_then_play(env))
        got = env.boards[0][0]
        self.assertEqual(got.name, "融合試驗體")
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物β"])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=got.card_data), 1)
        self.assertEqual(env.fusion_count[0], 2)
        self.assertEqual(env.fusion_cost_sum[0], 10)

    def test_fuse_action_two_kinds_then_transform(self):
        # β + γ：種類 2，fanfare 門檻分支變身為 Ω。
        env = _env()
        trial = _card("融合試驗體", atk=2, hp=2, cost=1,
                      branches=DRAFT_FUSE_TRIAL_BRANCHES)
        beta = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        gamma = _card("破滅的創造物γ", atk=5, hp=3, cost=5)
        env.hands[0] = [trial, beta, gamma]
        self.assertTrue(_fuse_then_play(env))
        got = env.boards[0][0]
        self.assertEqual(got.name, "卓絕的創造物Ω")
        self.assertEqual((got.atk, got.hp), (10, 10))
        # 融合記錄在原卡 dict 上（fuse action 蓋在執行中卡片）；
        # transform_follower 換新模板，場上新形態不帶舊記錄
        # （Step91 前例：局級 fusion_count/cost_sum 保留）。
        self.assertEqual(trial.get("fused_kinds"),
                         ["破滅的創造物β", "破滅的創造物γ"])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=trial), 2)
        self.assertNotIn("fused_kinds", got.card_data)
        # 變身為 Ω 後帶其入場曲效果（token_stats 靜態表）
        triggers = [b.get("trigger") for b in
                    got.card_data["effects_v2"]["branches"]]
        self.assertIn("fanfare", triggers)

    def test_fuse_action_one_kind_no_transform(self):
        env = _env()
        trial = _card("融合試驗體", atk=2, hp=2, cost=1,
                      branches=DRAFT_FUSE_TRIAL_BRANCHES)
        beta1 = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        beta2 = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        env.hands[0] = [trial, beta1, beta2]
        self.assertTrue(_fuse_then_play(env))
        got = env.boards[0][0]
        self.assertEqual(got.name, "融合試驗體")
        self.assertEqual((got.atk, got.hp), (2, 2))

    def test_hand_fusion_transform_direct(self):
        # 直接執行 hand_fusion：預先登記兩種，α 變身為 Ω；
        # 融合記錄跟隨新形態。
        env = _env()
        alpha = _alpha_card()
        alpha["fused_kinds"] = ["破滅的創造物β", "破滅的創造物γ"]
        env.execute_compiled_branches(alpha, "hand_fusion", owner=0)
        self.assertEqual(alpha["name"], "卓絕的創造物Ω")
        self.assertEqual((alpha["atk"], alpha["hp"]), (10, 10))
        self.assertEqual(alpha["cost"], 10)
        self.assertEqual(alpha["fused_kinds"],
                         ["破滅的創造物β", "破滅的創造物γ"])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=alpha), 2)

    def test_hand_fusion_one_kind_no_transform(self):
        env = _env()
        alpha = _alpha_card()
        alpha["fused_kinds"] = ["破滅的創造物β"]
        env.execute_compiled_branches(alpha, "hand_fusion", owner=0)
        self.assertEqual(alpha["name"], "破滅的創造物α")
        self.assertEqual((alpha["atk"], alpha["hp"]), (3, 5))

    def test_kind_count_survives_clone(self):
        env = _env()
        alpha = _alpha_card()
        beta = _card("破滅的創造物β", atk=4, hp=4, cost=5)
        env.hands[0] = [alpha, beta]
        _fuse_then_play(env)
        clone = env.clone()
        self.assertEqual(
            clone.boards[0][0].card_data.get("fused_kinds"),
            ["破滅的創造物β"])
        self.assertEqual(clone._metric(
            "self_fusion_kind_count", 0,
            card=clone.boards[0][0].card_data), 1)
        self.assertEqual(
            env.boards[0][0].clone().card_data.get("fused_kinds"),
            ["破滅的創造物β"])


class TestStep99BInHandFusionTransform(unittest.TestCase):
    def test_future_core_transforms_and_stays_in_hand(self):
        env = _env()
        art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                    keywords=["rush"],
                    branches=DRAFT_ATTACK_ARTIFACT_BRANCHES)
        art["effects_v2"]["fusion_target"] = "創造物"
        core = _core_card(DRAFT_FUTURE_CORE_90071210, "未來之核",
                          "進攻的創造物", 5, 1)
        env.hands[0] = [art, core]
        self.assertTrue(_fuse_then_play(env))
        # 融合目標：費用合計 1 → 變身為破滅 α
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "破滅的創造物α")
        self.assertEqual((env.boards[0][0].atk,
                          env.boards[0][0].hp), (3, 5))
        # 素材核變身為進攻的創造物留在手牌，不進墓地
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["進攻的創造物"])
        self.assertEqual(env.graveyard_cards[0], [])
        new = env.hands[0][0]
        self.assertEqual((new["atk"], new["hp"], new["cost"]),
                         (5, 1, 3))
        self.assertIn("rush", new.get("keywords") or [])
        self.assertEqual(new["effects_v2"].get("fusion_target"),
                         "創造物")
        # 融合照算（素材 1 費，局級計數保留）；目標卡變身為 α
        # 時 transform_follower 換新模板，卡片級融合記錄不跟隨
        # 新形態（Step91 前例），故只驗局級計數。
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(env.fusion_cost_sum[0], 1)
        self.assertNotIn("fused_kinds",
                         env.boards[0][0].card_data)
        # 變身後的新卡不繼承融合記錄
        self.assertNotIn("fused_kinds", new)

    def test_transformed_card_still_playable_and_fusable(self):
        env = _env()
        art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                    keywords=["rush"],
                    branches=DRAFT_ATTACK_ARTIFACT_BRANCHES)
        art["effects_v2"]["fusion_target"] = "創造物"
        core = _core_card(DRAFT_FUTURE_CORE_90071210, "未來之核",
                          "進攻的創造物", 5, 1)
        env.hands[0] = [art, core]
        _fuse_then_play(env)
        # 打出變身後的新卡：無素材可融，維持進攻的創造物
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual([f.name for f in env.boards[0]],
                         ["破滅的創造物α", "進攻的創造物"])
        self.assertEqual(env.cur_pp[0], 4)

    def test_past_core_transforms_to_castle(self):
        env = _env()
        art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                    keywords=["rush"],
                    branches=DRAFT_ATTACK_ARTIFACT_BRANCHES)
        art["effects_v2"]["fusion_target"] = "創造物"
        core = _core_card(DRAFT_PAST_CORE_90071220, "過往之核",
                          "堡壘的創造物", 1, 5)
        env.hands[0] = [art, core]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["堡壘的創造物"])
        new = env.hands[0][0]
        self.assertEqual((new["atk"], new["hp"], new["cost"]),
                         (1, 5, 3))
        self.assertIn("ward", new.get("keywords") or [])
        self.assertEqual(env.graveyard_cards[0], [])


class TestStep99BUnusable(unittest.TestCase):
    def test_legal_mask_excludes_unusable(self):
        env = _env()
        core = _core_card(DRAFT_FUTURE_CORE_90071210, "未來之核",
                          "進攻的創造物", 5, 1)
        plain = _card("普通從者", atk=2, hp=2, cost=1)
        env.hands[0] = [core, plain]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 0.0)
        self.assertEqual(mask[13], 1.0)

    def test_top_level_unusable_flag_also_excluded(self):
        env = _env()
        core = _card("未來之核", atk=0, hp=0, type="amulet", cost=1,
                     tribes=[14], unusable=True)
        env.hands[0] = [core]
        self.assertEqual(env.get_legal_mask()[0], 0.0)

    def test_step_on_unusable_is_illegal_noop(self):
        env = _env()
        core = _core_card(DRAFT_FUTURE_CORE_90071210, "未來之核",
                          "進攻的創造物", 5, 1)
        plain = _card("普通從者", atk=2, hp=2, cost=1)
        env.hands[0] = [core, plain]
        self.assertFalse(_fuse_then_play(env))
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["未來之核", "普通從者"])
        self.assertEqual(env.cur_pp[0], 10)
        self.assertEqual(env.boards[0], [])

    def test_unusable_not_consumed_without_fusion(self):
        # 沒有融合目標時，核留在手牌（不被其他出牌消耗），
        # 且打出手牌後仍不可打出。
        env = _env()
        core = _core_card(DRAFT_FUTURE_CORE_90071210, "未來之核",
                          "進攻的創造物", 5, 1)
        plain = _card("普通從者", atk=2, hp=2, cost=1)
        env.hands[0] = [plain, core]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["未來之核"])
        self.assertFalse(_fuse_then_play(env))


class TestStep99BFaithRandomSplit(unittest.TestCase):
    def _spell_env(self, faith):
        env = _env()
        spell = _card("天晶的深淵", cost=6,
                      branches=DRAFT_SKY_ABYSS_90034330["branches"])
        spell["type"] = "spell"
        env.hands[0] = [spell]
        env.hp = [10, 20]
        env.faith_count = [faith, 0]
        return env

    def _split_parts(self, env, hp0_before, hp1_before):
        got = env.boards[0][0]
        x = got.atk - 1  # 魔手基礎 1 攻
        self.assertEqual(got.hp - 1, x)  # +X/+X 攻血同增
        y = env.hp[0] - hp0_before
        z = hp1_before - env.hp[1]
        return x, y, z

    def test_split_sums_to_faith(self):
        env = self._spell_env(7)
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "天晶的魔手")
        x, y, z = self._split_parts(env, 10, 20)
        self.assertTrue(all(v >= 0 for v in (x, y, z)))
        self.assertEqual(x + y + z, 7)
        # 信仰值不消耗（原文未寫消耗）
        self.assertEqual(env.faith_count[0], 7)

    def test_split_zero_faith_is_noop(self):
        env = self._spell_env(0)
        self.assertTrue(_fuse_then_play(env))
        got = env.boards[0][0]
        self.assertEqual((got.atk, got.hp), (1, 1))
        self.assertEqual(env.hp, [10, 20])
        self.assertEqual(env.faith_count[0], 0)

    def test_split_board_full_still_heals_and_damages(self):
        env = self._spell_env(5)
        env.boards[0] = [Follower(_card(f"守{i}", atk=1, hp=1),
                                  summon_sick=False)
                         for i in range(5)]
        self.assertTrue(_fuse_then_play(env))
        # 召喚失敗（滿場），無剛召喚者可增益；回復+傷害合計仍=5
        self.assertEqual(len(env.boards[0]), 5)
        y = env.hp[0] - 10
        z = 20 - env.hp[1]
        self.assertTrue(all(v >= 0 for v in (y, z)))
        self.assertEqual(y + z, 5)

    def test_split_deterministic_same_seed(self):
        env1 = self._spell_env(7)
        env2 = self._spell_env(7)
        env1.step(0)
        env2.step(0)
        self.assertEqual(
            (env1.boards[0][0].atk, env1.hp[0], env1.hp[1]),
            (env2.boards[0][0].atk, env2.hp[0], env2.hp[1]))

    def test_split_large_faith(self):
        env = self._spell_env(30)
        env.hp = [1, 20]  # 回復有上限 20：Y 可能溢出
        self.assertTrue(_fuse_then_play(env))
        got = env.boards[0][0]
        x = got.atk - 1
        z = 20 - env.hp[1]
        self.assertTrue(all(v >= 0 for v in (x, z)))
        self.assertLessEqual(x + z, 30)
        # 以 X、Z 反推 Y，驗證回復觸頂仍正確
        y = 30 - x - z
        self.assertEqual(env.hp[0], min(20, 1 + y))
        self.assertEqual(env.hp[1], 20 - z)


class TestStep99BTokenStats(unittest.TestCase):
    def test_omega_stats_and_fanfare(self):
        hit = lookup_token("卓絕的創造物Ω")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                         (10, 10, 10))
        for kw in ("rush", "ward", "light_rune"):
            self.assertIn(kw, hit["keywords"])
        branches = hit["effects_v2"]["branches"]
        self.assertEqual(len(branches), 1)
        self.assertEqual(branches[0]["trigger"], "fanfare")
        acts = {a["action_type"]: a["value"]
                for a in branches[0]["actions"]}
        self.assertEqual(acts.get("dmg_all_opp"), 5)
        self.assertEqual(acts.get("heal"), 5)

    def test_attack_and_castle_stats(self):
        for name, atk, hp, kw in (("進攻的創造物", 5, 1, "rush"),
                                  ("堡壘的創造物", 1, 5, "ward")):
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                             (atk, hp, 3), name)
            self.assertIn(kw, hit["keywords"], name)
            self.assertEqual(hit["effects_v2"].get("fusion_target"),
                             "創造物", name)
            self.assertEqual(len(
                hit["effects_v2"]["branches"]), 3, name)

    def test_sky_hand_stats(self):
        hit = lookup_token("天晶的魔手")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                         (1, 1, 1))
        self.assertIn("rush", hit["keywords"])

    def test_alpha_token_has_fusion_branches(self):
        hit = lookup_token("破滅的創造物α")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["effects_v2"].get("fusion_target"),
                         "破滅的創造物")
        by_trigger = {b.get("trigger"): b
                      for b in hit["effects_v2"]["branches"]}
        self.assertEqual(
            by_trigger["hand_fusion"]["condition_metric"],
            "self_fusion_kind_count")
        self.assertEqual(
            by_trigger["hand_fusion"]["condition_threshold"], 2)
        act = by_trigger["hand_fusion"]["actions"][0]
        self.assertEqual(act["action_type"], "transform_self_in_hand")
        self.assertEqual(act["token_name"], "卓絕的創造物Ω")
        self.assertIn("end_of_turn", by_trigger)


if __name__ == "__main__":
    unittest.main()
