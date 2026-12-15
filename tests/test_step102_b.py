# -*- coding: utf-8 -*-
"""Step102B：多素材自動融合（90073110 破滅的創造物α）＋
fusion_target 精確匹配（fusion_target_names）。

測試在本環境不執行，留待本機驗證（與 test_step91／test_step99_b
相同做法）。

Step102B 改動（見 module_2_simulator.py）：
- 新增 _fusion_material_ok：fusion_target_names 具名清單優先，
  精確卡名相符才可當素材（α 自身不再被誤判）；無清單者維持
  舊制（「卡片」／「護符卡」／「特徵‧類型」／_trait_ok）。
- step() 出牌自動融合：具名清單者單次出牌可融多張不同種類
  素材（每種至多 1 張；跨回合已登記種類不再重融）；無清單者
  維持只融第 1 張。hand_fusion 在全部素材融完後只觸發一次，
  fusion_cost_sum 按實際融合張數逐張累計。
- token_stats.py／effect_overrides.json：α 補
  fusion_target_names=["破滅的創造物β", "破滅的創造物γ"]；
  compile_effects_llm.py：_OVERRIDE_TOP_FIELDS 補同欄位。

已知殘留限制（見 90073110 reading_notes）：
- 出牌費用按變身前 α 計 5 費（Ω 官方費用 10 費；實戰融合在
  手牌中先變身、再以 Ω 10 費打出，sim 出牌時才融合變身故少
  扣 5 費；legal mask 亦按 α 5 費計價，完整修正需 mask 預判
  變身後費用，待協調員決議）。以下測試以 cur_pp==5 釘住現況。
"""
import json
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


# --- 90073110 破滅的創造物α：Step102B 版草稿（與
# effect_overrides.json 寫入內容一致，含 fusion_target_names） ---
DRAFT_ALPHA_90073110_STEP102B = {
    "target_mode": "none", "keywords": [],
    "fusion_target": "破滅的創造物",
    "fusion_target_names": ["破滅的創造物β", "破滅的創造物γ"],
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
# 90072110 進攻的創造物 fanfare 變身分支（Step91／99B 前例）。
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


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=102)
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
                 branches=DRAFT_ALPHA_90073110_STEP102B["branches"])
    card["effects_v2"]["fusion_target"] = \
        DRAFT_ALPHA_90073110_STEP102B["fusion_target"]
    card["effects_v2"]["fusion_target_names"] = list(
        DRAFT_ALPHA_90073110_STEP102B["fusion_target_names"])
    return card


def _beta_card():
    return _card("破滅的創造物β", atk=4, hp=4, cost=5)


def _gamma_card():
    return _card("破滅的創造物γ", atk=5, hp=3, cost=5)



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


class TestStep102BValidator(unittest.TestCase):
    def test_alpha_draft_validates(self):
        self.assertTrue(validate_override_effects(
            DRAFT_ALPHA_90073110_STEP102B, "90073110"))

    def test_all_overrides_validate(self):
        # Step98 教訓：全 395 筆以真實 validator 重跑，0 錯誤。
        #（Step 103 補 10622310 威武行軍後由 394 筆增為 395 筆。）
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data["overrides"]), 474)  # Step124 +3，線A254 +6，線JO/JP/JQ255 指定修復、線JS1 基本卡稽核 +8、線JS3 +5
        for entry in data["overrides"]:
            self.assertTrue(validate_override_effects(
                entry["effects"], str(entry["card_ids"])))
        alpha = [e for e in data["overrides"]
                 if e["card_ids"] == [90073110]][0]
        self.assertEqual(alpha["effects"]["fusion_target_names"],
                         ["破滅的創造物β", "破滅的創造物γ"])

    def test_unknown_top_field_still_rejected(self):
        bad = dict(DRAFT_ALPHA_90073110_STEP102B)
        bad["fusion_target_namez"] = ["破滅的創造物β"]
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "typo")


class TestMultiMaterialAutoFusion(unittest.TestCase):
    def test_single_play_fuses_beta_and_gamma_transforms_to_omega(self):
        # 核心案例：單次出牌融 β+γ 兩種，種類數==2，出牌前變身為 Ω。
        env = _env()
        env.hp = [10, 20]
        env.boards[1] = [Follower(_card("敵從者", atk=2, hp=5),
                                  summon_sick=False)]
        env.hands[0] = [_alpha_card(), _beta_card(), _gamma_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 2)
        self.assertEqual(env.fusion_cost_sum[0], 10)
        self.assertEqual([c["name"] for c in env.graveyard_cards[0]],
                         ["破滅的創造物β", "破滅的創造物γ"])
        self.assertEqual(env.hands[0], [])
        got = env.boards[0][0]
        self.assertEqual(got.name, "卓絕的創造物Ω")
        self.assertEqual((got.atk, got.hp), (10, 10))
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物β", "破滅的創造物γ"])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=got.card_data), 2)
        # Ω 入場曲照常發動：敵 5 血從者受 5 傷死亡，我方回復 5。
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[0], 15)
        # Step111D：出牌費用按變身後 Ω 計 10 費（原 [近似] 已修復），
        # 10 PP 開局打出後 cur_pp==0。
        self.assertEqual(env.cur_pp[0], 0)

    def test_single_kind_beta_no_transform(self):
        env = _env()
        env.hands[0] = [_alpha_card(), _beta_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(env.fusion_cost_sum[0], 5)
        got = env.boards[0][0]
        self.assertEqual(got.name, "破滅的創造物α")
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物β"])
        self.assertEqual(env._metric(
            "self_fusion_kind_count", 0, card=got.card_data), 1)

    def test_single_kind_gamma_no_transform(self):
        env = _env()
        env.hands[0] = [_alpha_card(), _gamma_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 1)
        got = env.boards[0][0]
        self.assertEqual(got.name, "破滅的創造物α")
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物γ"])

    def test_alpha_itself_not_material(self):
        # 手牌另有 α 複本＋β＋γ：只融 β/γ，α 複本留在手牌。
        env = _env()
        env.hands[0] = [_alpha_card(), _alpha_card(),
                        _beta_card(), _gamma_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 2)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["破滅的創造物α"])
        self.assertEqual(env.boards[0][0].name, "卓絕的創造物Ω")

    def test_alpha_copy_only_no_fusion(self):
        # 手牌只有另一張 α：舊制子字串比對會誤融它；新制完全不融。
        env = _env()
        env.hands[0] = [_alpha_card(), _alpha_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 0)
        self.assertEqual(env.fusion_cost_sum[0], 0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["破滅的創造物α"])
        got = env.boards[0][0]
        self.assertEqual(got.name, "破滅的創造物α")
        self.assertEqual(got.card_data.get("fused_kinds", []), [])

    def test_cross_turn_accumulation_still_transforms(self):
        # 上回合已融 β（fused_kinds 跨回合累積，官方 Q&A 證實），
        # 本回合再融 γ 即變身；本回合只融 1 張。
        env = _env()
        alpha = _alpha_card()
        alpha["fused_kinds"] = ["破滅的創造物β"]
        env.hands[0] = [alpha, _gamma_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(env.fusion_cost_sum[0], 5)
        got = env.boards[0][0]
        self.assertEqual(got.name, "卓絕的創造物Ω")
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物β", "破滅的創造物γ"])

    def test_already_counted_kind_not_refused(self):
        # 已登記 β，手牌另有 β＋γ：β 不重融（只燒手牌），只融 γ。
        env = _env()
        alpha = _alpha_card()
        alpha["fused_kinds"] = ["破滅的創造物β"]
        env.hands[0] = [alpha, _beta_card(), _gamma_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(env.fusion_cost_sum[0], 5)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["破滅的創造物β"])
        self.assertEqual(env.boards[0][0].name, "卓絕的創造物Ω")

    def test_duplicate_same_kind_fused_once(self):
        # 兩張 β＋一張 γ：每種至多融 1 張，第二張 β 留手牌。
        env = _env()
        env.hands[0] = [_alpha_card(), _beta_card(),
                        _beta_card(), _gamma_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 2)
        self.assertEqual(env.fusion_cost_sum[0], 10)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["破滅的創造物β"])
        self.assertEqual(env.boards[0][0].name, "卓絕的創造物Ω")

    def test_material_order_independent(self):
        # γ 在手牌中排在 β 之前：仍融兩種，種類數==2 變身。
        env = _env()
        env.hands[0] = [_alpha_card(), _gamma_card(), _beta_card()]
        self.assertTrue(_fuse_then_play(env))
        self.assertEqual(env.fusion_count[0], 2)
        got = env.boards[0][0]
        self.assertEqual(got.name, "卓絕的創造物Ω")
        self.assertEqual(got.card_data.get("fused_kinds"),
                         ["破滅的創造物γ", "破滅的創造物β"])


class TestAttackArtifactUnchanged(unittest.TestCase):
    def test_tiers_by_single_material_cost(self):
        # 0/1/2/>=3 變身行為不變（單素材，與 test_step91 同案例）。
        cases = [(0, "進攻的創造物", 5, 1),
                 (1, "破滅的創造物α", 3, 5),
                 (2, "破滅的創造物β", 4, 4),
                 (3, "破滅的創造物γ", 5, 3),
                 (5, "破滅的創造物γ", 5, 3)]
        for mat_cost, want_name, want_atk, want_hp in cases:
            env = _env()
            art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                        keywords=["rush"],
                        branches=DRAFT_ATTACK_ARTIFACT_BRANCHES)
            art["effects_v2"]["fusion_target"] = "創造物"
            mat = _card("古老的創造物", atk=1, hp=1, cost=mat_cost)
            env.hands[0] = [art, mat]
            _fuse_then_play(env)
            self.assertEqual(env.fusion_cost_sum[0], mat_cost)
            got = env.boards[0][0]
            self.assertEqual(got.name, want_name)
            self.assertEqual((got.atk, got.hp), (want_atk, want_hp))

    def test_unfused_stays(self):
        env = _env()
        art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                    keywords=["rush"],
                    branches=DRAFT_ATTACK_ARTIFACT_BRANCHES)
        art["effects_v2"]["fusion_target"] = "創造物"
        env.hands[0] = [art]
        _fuse_then_play(env)
        self.assertEqual(env.fusion_cost_sum[0], 0)
        self.assertEqual(env.boards[0][0].name, "進攻的創造物")

    def test_fuses_only_first_material(self):
        # 無 fusion_target_names 者維持只融第 1 張：手牌有 1 費
        # 與 2 費兩張創造物，只融第 1 張，合計 1→α（不是 3→γ）。
        env = _env()
        art = _card("進攻的創造物", atk=5, hp=1, cost=3,
                    keywords=["rush"],
                    branches=DRAFT_ATTACK_ARTIFACT_BRANCHES)
        art["effects_v2"]["fusion_target"] = "創造物"
        mat1 = _card("古老的創造物", atk=3, hp=1, cost=1)
        mat2 = _card("絢爛的創造物", atk=2, hp=2, cost=2)
        env.hands[0] = [art, mat1, mat2]
        _fuse_then_play(env)
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(env.fusion_cost_sum[0], 1)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["絢爛的創造物"])
        self.assertEqual(env.boards[0][0].name, "破滅的創造物α")


class TestTokenStatsAlphaNames(unittest.TestCase):
    def test_alpha_token_has_fusion_target_names(self):
        hit = lookup_token("破滅的創造物α")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["effects_v2"].get("fusion_target"),
                         "破滅的創造物")
        self.assertEqual(
            hit["effects_v2"].get("fusion_target_names"),
            ["破滅的創造物β", "破滅的創造物γ"])

    def test_other_fusion_tokens_unchanged(self):
        # 進攻／堡壘：fusion_target 維持「創造物」，無具名清單；
        # β／γ 本身無融合，無 fusion_target。
        for name in ("進攻的創造物", "堡壘的創造物"):
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertEqual(hit["effects_v2"].get("fusion_target"),
                             "創造物", name)
            self.assertNotIn("fusion_target_names",
                             hit["effects_v2"], name)
        for name in ("破滅的創造物β", "破滅的創造物γ"):
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertNotIn("fusion_target",
                             hit["effects_v2"], name)


if __name__ == "__main__":
    unittest.main()
