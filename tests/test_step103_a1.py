# -*- coding: utf-8 -*-
"""Step103 A1：triple_attack / cannot_attack 可授予關鍵字。

10654110 枯渴的神魔‧阿爾梅斯：超進化時獲得「1回合中可進行3次攻擊」
（gain_keyword triple_attack + until_end_of_turn 授予自身）。
10821120 寡言的暗殺者‧夏莉：進化時指定1張敵方從者，到敵方回合
結束為止使其獲得「無法攻擊從者或主戰者」（gain_keyword
cannot_attack + until_end_of_opponent_turn；sim 以
temp_keywords_opp_end 記錄，只在目標持有者回合結束時到期）。
測試在本環境不執行，留待本機驗證。"""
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


# --- Step103 A1 的 2 筆新版 effects（與內嵌的 _PATCH_ENTRIES 同文，同步驗證） ---
DRAFT_ALMES_EFFECTS = {
    "branches": [
        {"actions": [{"action_type": "destroy_follower",
                      "target": "entered_follower"}],
         "condition_type": "none", "trigger": "clash"},
        {"actions": [{"action_type": "gain_keyword",
                      "duration": "until_end_of_turn",
                      "keyword": "triple_attack", "target": "self"}],
         "condition_type": "none", "trigger": "super_evolve"}],
    "cannot_be_destroyed_by_effects": True,
    "evo_keywords": [],
    "keywords": ["light_rune"],
    "light_rune": True,
    "target_mode": "none"}
DRAFT_SHAYLIE_EFFECTS = {
    "branches": [
        {"actions": [{"action_type": "gain_keyword",
                      "duration": "until_end_of_opponent_turn",
                      "keyword": "cannot_attack",
                      "target": "chosen_opp_follower"}],
         "condition_type": "none", "trigger": "evolve"}],
    "evo_keywords": [],
    "keywords": ["ambush"],
    "target_mode": "none"}


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=103)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


# Step106 B：patch_a1.json 是 Step 103 工作目錄的草稿，從未進
# repo（tests/../patch_a1.json 不存在），測試不再讀檔；patch 的
# 2 筆期望資料內嵌於此（effects 與上方 DRAFT_* 逐字相同、
# reading_notes 與 mode 逐字取自已合併的 effect_overrides.json，
# 兩份文字仍由 test_patch_effects_match_drafts 交叉比對）。
_PATCH_ENTRIES = [{'card_ids': [10654110],
  'mode': 'replace',
  'reading_notes': '[已解除近似] '
                   '逐段理解：常駐聖光符文（光芒符文，light_rune）且不會被效果破壞（cannot_be_destroyed_by_effects）；交戰時消滅與這張卡片交戰的從者（clash '
                   '+ entered_follower，沿用 10854120 前例）。超進化時：使這張卡片獲得「1回合中可進行3次攻擊」——Step103 A1 以 '
                   'gain_keyword + keyword=triple_attack + target=self + '
                   'duration=until_end_of_turn 授予自身，回合結束到期、attack_count 由 3 還原為 1（sim '
                   'remove_temp_effects）；超進化動作已設 can_attack，故超進化當回合可攻擊 3 次。官方原文：official_cht/ja '
                   '10654110。[Step101 重核]evo_keywords 依 compile_effects_llm.py:454 清為 '
                   '[]：本卡進化文與本體文相同、無進化文專屬常駐關鍵字（STEP100 90034120 前例）；sim _apply_evo_form '
                   '重授無效果，故行為不變。',
  'effects': {'branches': [{'actions': [{'action_type': 'destroy_follower',
                                         'target': 'entered_follower'}],
                            'condition_type': 'none',
                            'trigger': 'clash'},
                           {'actions': [{'action_type': 'gain_keyword',
                                         'duration': 'until_end_of_turn',
                                         'keyword': 'triple_attack',
                                         'target': 'self'}],
                            'condition_type': 'none',
                            'trigger': 'super_evolve'}],
              'cannot_be_destroyed_by_effects': True,
              'evo_keywords': [],
              'keywords': ['light_rune'],
              'light_rune': True,
              'target_mode': 'none'}},
 {'card_ids': [10821120],
  'mode': 'replace',
  'reading_notes': '[已解除近似] 潛行已寫。進化時：指定1張敵方戰場上的從者卡，到敵方的回合結束為止使其獲得「無法攻擊從者或主戰者」——Step103 A1 以 '
                   'gain_keyword + keyword=cannot_attack + target=chosen_opp_follower + '
                   'duration=until_end_of_opponent_turn 寫入；sim 以 temp_keywords_opp_end '
                   '記錄，只在目標持有者回合結束時到期（進化當回合結束不清，否則敵方回合仍可攻擊；超進化時 evolve 分支亦觸發）。無指定索引時 sim '
                   '以最佳目標（攻+血最高）近似玩家選擇。官方原文：official_cht/ja 10821120。',
  'effects': {'branches': [{'actions': [{'action_type': 'gain_keyword',
                                         'duration': 'until_end_of_opponent_turn',
                                         'keyword': 'cannot_attack',
                                         'target': 'chosen_opp_follower'}],
                            'condition_type': 'none',
                            'trigger': 'evolve'}],
              'evo_keywords': [],
              'keywords': ['ambush'],
              'target_mode': 'none'}}]


def _patch_entries():
    return _PATCH_ENTRIES


class TestValidatorAcceptsStep103A1(unittest.TestCase):
    def test_patch_entries_validate(self):
        entries = _patch_entries()
        self.assertEqual([e["card_ids"] for e in entries],
                         [[10654110], [10821120]])
        for e in entries:
            self.assertTrue(validate_override_effects(
                e["effects"], str(e["card_ids"])))
            self.assertEqual(e["mode"], "replace")
            self.assertNotIn("[近似]", e["reading_notes"])

    def test_patch_effects_match_drafts(self):
        entries = {e["card_ids"][0]: e for e in _patch_entries()}
        self.assertEqual(entries[10654110]["effects"],
                         DRAFT_ALMES_EFFECTS)
        self.assertEqual(entries[10821120]["effects"],
                         DRAFT_SHAYLIE_EFFECTS)

    def test_unknown_keyword_still_rejected(self):
        bad = {"branches": [{"trigger": "fanfare", "actions": [
            {"action_type": "gain_keyword", "keyword": "quad_attack",
             "target": "self"}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad keyword")

    def test_all_overrides_validate(self):
        path = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2",
                            "effect_overrides.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        overrides = data["overrides"]
        # Step 103 補 10622310 威武行軍後由 394 筆增為 395 筆。
        self.assertEqual(len(overrides), 474)  # Step124 +3，線A254 +6，線JO/JP/JQ255 指定修復、線JS1 基本卡稽核 +8、線JS3 +5
        for e in overrides:
            self.assertTrue(validate_override_effects(
                e["effects"], str(e.get("card_ids"))))
        by_id = {tuple(e["card_ids"]): e for e in overrides}
        self.assertEqual(by_id[(10654110,)]["effects"],
                         DRAFT_ALMES_EFFECTS)
        self.assertEqual(by_id[(10821120,)]["effects"],
                         DRAFT_SHAYLIE_EFFECTS)


class TestTripleAttackGrant(unittest.TestCase):
    def test_gain_keyword_triple_attack_then_expire(self):
        f = Follower(_card("測試從者", atk=3, hp=3), summon_sick=False)
        self.assertEqual(f.attack_count, 1)
        f.apply_keyword("triple_attack", "until_end_of_turn")
        self.assertTrue(f.triple_attack)
        self.assertEqual(f.attack_count, 3)
        self.assertIn("triple_attack", f.temp_keywords)
        # 本回合結束到期：還原為 1 次攻擊（Step91 double_attack 同類 bug）
        f.remove_temp_effects()
        self.assertFalse(f.triple_attack)
        self.assertEqual(f.attack_count, 1)

    def test_innate_keywords_triple_attack(self):
        f = Follower(_card("三擊從者", atk=2, hp=2,
                           keywords=["triple_attack"]),
                     summon_sick=False)
        self.assertTrue(f.triple_attack)
        self.assertEqual(f.attack_count, 3)

    def test_temp_triple_attack_keeps_innate_attack_count_3(self):
        # 天生 3 次攻擊以卡片資料 attack_count=3 表達（與實卡
        # 10924120 武皇的轉變‧貝爾鐵佐同例）；直接改屬性會繞過
        # 卡片資料，sim 到期還原時讀不到天生次數。
        f = Follower(_card("武皇從者", atk=2, hp=2, attack_count=3),
                     summon_sick=False)
        self.assertEqual(f.attack_count, 3)
        f.apply_keyword("triple_attack", "until_end_of_turn")
        self.assertEqual(f.attack_count, 3)
        f.remove_temp_effects()
        self.assertEqual(f.attack_count, 3)

    def test_remove_keyword_triple_with_double_left(self):
        f = Follower(_card("雙擊從者", atk=2, hp=2), summon_sick=False)
        f.apply_keyword("double_attack")  # 永久授予
        f.apply_keyword("triple_attack", "until_end_of_turn")
        self.assertEqual(f.attack_count, 3)
        f.remove_temp_effects()
        self.assertFalse(f.triple_attack)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)

    def test_both_temp_expire_same_turn_order_free(self):
        f = Follower(_card("測試從者", atk=2, hp=2), summon_sick=False)
        f.apply_keyword("double_attack", "until_end_of_turn")
        f.apply_keyword("triple_attack", "until_end_of_turn")
        self.assertEqual(f.attack_count, 3)
        f.remove_temp_effects()
        self.assertFalse(f.double_attack)
        self.assertFalse(f.triple_attack)
        self.assertEqual(f.attack_count, 1)

    def test_super_evolve_grants_triple_attack_and_attacks_3_times(self):
        env = _env()
        # Step107 B：3 次打臉共 24 傷（8×3），對手 20 血會被斬殺；
        # 斬殺當步 step() 末即置 done=True，隨後的 step(158) 會被
        # validate_action 以「對局已結束」擋下成 no-op，到期邏輯
        # 根本沒跑（此即本輪 line 254 失敗的根因，sim 到期邏輯
        # 本身無錯，見同檔 test_gain_keyword_triple_attack_then_expire）。
        # 設 30 血使對局在回合結束時仍存活，到期才可被驗證。
        env.hp[1] = 30
        almes = _card("枯渴的神魔‧阿爾梅斯", atk=5, hp=5, cost=7,
                      keywords=["light_rune"],
                      branches=DRAFT_ALMES_EFFECTS["branches"])
        almes["effects_v2"]["keywords"] = ["light_rune"]
        f = Follower(almes, summon_sick=False)
        env.boards[0] = [f]
        self.assertEqual(env.get_legal_mask()[122], 1.0)  # 超進化合法
        env.step(122)  # 超進化第 1 張從者
        self.assertTrue(f.super_evolved)
        self.assertTrue(f.triple_attack)
        self.assertEqual(f.attack_count, 3)
        # 超進化 +3/+3：atk 5→8，故每擊 8 傷（非 5 傷）
        self.assertEqual(f.atk, 8)
        self.assertTrue(f.can_attack)
        # 同回合打臉 3 次（127 = 第 1 張從者打臉）
        for _ in range(3):
            self.assertEqual(env.get_legal_mask()[127], 1.0)
            env.step(127)
        self.assertEqual(f.attacks_used, 3)
        self.assertFalse(f.can_attack)
        self.assertEqual(env.hp[1], 30 - 8 * 3)  # 超進化 +3 攻：8 傷 ×3
        # 回合結束到期：下回合還原為 1 次攻擊
        # （assertTrue 釘住 step(158) 真有執行：對局已結束時
        # validate_action 會擋下成 no-op，到期斷言將誤判為 sim 錯）
        self.assertTrue(env.step(158))
        self.assertFalse(f.triple_attack)
        self.assertEqual(f.attack_count, 1)


class TestCannotAttackUntilOppTurnEnd(unittest.TestCase):
    def test_apply_keyword_opp_duration_expiry(self):
        f = Follower(_card("敵從者", atk=4, hp=4), summon_sick=False)
        f.apply_keyword("cannot_attack", "until_end_of_opponent_turn")
        self.assertTrue(f.cannot_attack)
        self.assertIn("cannot_attack", f.temp_keywords_opp_end)
        # 非持有者回合結束不清（until_end_of_turn 會誤清，此為關鍵差異）
        f.remove_temp_effects()
        self.assertTrue(f.cannot_attack)
        # 持有者回合結束才到期
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.cannot_attack)
        self.assertEqual(f.temp_keywords_opp_end, [])

    def test_until_end_of_turn_still_expires_any_turn_end(self):
        f = Follower(_card("敵從者", atk=4, hp=4), summon_sick=False)
        f.apply_keyword("cannot_attack", "until_end_of_turn")
        f.remove_temp_effects()
        self.assertFalse(f.cannot_attack)

    def test_silence_clears_opp_grant(self):
        f = Follower(_card("敵從者", atk=4, hp=4), summon_sick=False)
        f.apply_keyword("cannot_attack", "until_end_of_opponent_turn")
        f.silence()
        self.assertFalse(f.cannot_attack)
        self.assertEqual(f.temp_keywords_opp_end, [])

    def test_clone_keeps_opp_grant_and_triple(self):
        f = Follower(_card("測試從者", atk=2, hp=2), summon_sick=False)
        f.apply_keyword("cannot_attack", "until_end_of_opponent_turn")
        f.apply_keyword("triple_attack", "until_end_of_turn")
        g = f.clone()
        self.assertTrue(g.cannot_attack)
        self.assertTrue(g.triple_attack)
        self.assertEqual(g.attack_count, 3)
        self.assertEqual(g.temp_keywords_opp_end, ["cannot_attack"])
        self.assertEqual(g.temp_keywords, ["triple_attack"])

    def test_evolve_grants_cannot_attack_until_opp_turn_end(self):
        env = _env()
        shaylie = _card("寡言的暗殺者‧夏莉", atk=3, hp=3, cost=3,
                        keywords=["ambush"],
                        branches=DRAFT_SHAYLIE_EFFECTS["branches"])
        shaylie["effects_v2"]["keywords"] = ["ambush"]
        foe = Follower(_card("敵方大從者", atk=6, hp=6),
                       summon_sick=False)
        env.boards[0] = [Follower(shaylie, summon_sick=False)]
        env.boards[1] = [foe]
        self.assertEqual(env.get_legal_mask()[117], 1.0)  # 進化合法
        env.step(117)  # 進化第 1 張從者
        self.assertTrue(foe.cannot_attack)
        self.assertIn("cannot_attack", foe.temp_keywords_opp_end)
        # 我方回合結束：授予不清，敵方回合仍無法攻擊
        env.step(158)
        self.assertTrue(foe.cannot_attack)
        self.assertEqual(env.active, 1)
        # 敵方回合的攻擊動作不在 legal mask 內（127 = 第 1 張從者打臉、
        # 128 = 打我方第 1 張從者）
        self.assertEqual(env.get_legal_mask()[127], 0.0)
        self.assertEqual(env.get_legal_mask()[128], 0.0)
        # 敵方回合結束：到期恢復
        env.step(158)
        self.assertFalse(foe.cannot_attack)
        self.assertEqual(foe.temp_keywords_opp_end, [])


if __name__ == "__main__":
    unittest.main()
