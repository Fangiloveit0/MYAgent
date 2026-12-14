# -*- coding: utf-8 -*-
"""Step102C：token_stats.py 缺陷修正（Step101 §1）。

3 項修正（妖精 rush、神聖獵鷹 rush→storm、蝙蝠 drain）＋7 項新增
條目（伊萬里的小鬼、古老的創造物、絢爛的創造物、懸絲人偶、
守護者巨像、怨靈、費心的雜役），全部身材／費用／關鍵字皆以
official_cht/ja 核對。另覆蓋 _token_template／_generated_card
的關鍵字去重行為：覆寫層 keyword 與查表關鍵字重複時不重複授予
（故 Step101 批次 A 的 32 筆補位欄位予以保留，見報告）。

測試在本環境不執行，留待本機驗證。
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

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


def _act(action_type, value=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": 0, "keyword": "", "target": ""}
    act.update(extra)
    return act


def _branch(trigger, actions, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0, "actions": actions}
    br.update(extra)
    return br


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower",
          branches=None, **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False,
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
    class TestLookupToken102C(unittest.TestCase):
        """10 筆 token 查表：身材／費用／關鍵字皆與 official_cht/ja 一致。"""
    
        def test_fairy_rush(self):
            # 90011110，1費1/1【突進】；修正前 keywords []。
            hit = lookup_token("妖精")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (1, 1, 1))
            self.assertEqual(hit["keywords"], ["rush"])
    
        def test_holy_falcon_storm(self):
            # 90061110，3費2/2【疾馳】；修正前 keywords ["rush"]。
            hit = lookup_token("神聖獵鷹")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (2, 2, 3))
            self.assertEqual(hit["keywords"], ["storm"])
    
        def test_bat_drain(self):
            # 90051120，1費1/1【吸血】；修正前 keywords []。
            hit = lookup_token("蝙蝠")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (1, 1, 1))
            self.assertEqual(hit["keywords"], ["drain"])
    
        def test_imari_ogre(self):
            # 90074140，2費3/3【突進】；新增條目。
            hit = lookup_token("伊萬里的小鬼")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (3, 3, 2))
            self.assertEqual(hit["keywords"], ["rush"])
    
        def test_ancient_artifact(self):
            # 90071140，1費3/1【突進】；新增條目。
            hit = lookup_token("古老的創造物")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (3, 1, 1))
            self.assertEqual(hit["keywords"], ["rush"])
    
        def test_radiant_artifact(self):
            # 90071160，3費2/2【疾馳】；新增條目。
            hit = lookup_token("絢爛的創造物")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (2, 2, 3))
            self.assertEqual(hit["keywords"], ["storm"])
    
        def test_puppet(self):
            # 90071110，0費1/1【突進】；新增條目。官方全檔僅此一筆
            # 同名條目，無同名衝突；費用 0 為官方載明，非 None。
            hit = lookup_token("懸絲人偶")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (1, 1, 0))
            self.assertEqual(hit["keywords"], ["rush"])
    
        def test_guardian_golem(self):
            # 90031120，3費3/3【守護】；新增條目。
            hit = lookup_token("守護者巨像")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (3, 3, 3))
            self.assertEqual(hit["keywords"], ["ward"])
    
        def test_ghost(self):
            # 90051130，1費1/1【疾馳】；新增條目。離場消失效果
            # 不在本次範圍，條目只補身材與關鍵字。
            hit = lookup_token("怨靈")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (1, 1, 1))
            self.assertEqual(hit["keywords"], ["storm"])
    
        def test_attendant(self):
            # 11031110，3費3/3【守護】；新增條目。非 is_token 真卡，
            # 為 11033110 召喚對象；入場曲／護符策動效果本次不寫。
            hit = lookup_token("費心的雜役")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                (3, 3, 3))
            self.assertEqual(hit["keywords"], ["ward"])
    
        def test_out_of_scope_tokens_not_in_table(self):
            # 神域的物證（護符）不在 token 身材表範圍，查表須為
            # None。泥塵巨像 Step136 已補表（1費2/2，召喚真理
            # 召喚；Nai 指正）。
            self.assertIsNone(lookup_token("神域的物證"))
            hit = lookup_token("泥塵巨像")
            self.assertIsNotNone(hit)
            self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                             (2, 2, 1))

    class TestTokenTemplateDedup102C(unittest.TestCase):
        """覆寫層 keyword 與查表關鍵字重複時不重複授予。"""
    
        def test_summon_explicit_stats_dup_keyword(self):
            # 明文身材路徑（value/hp_value 非零）：妖精 1/1，
            # 覆寫層 keyword=rush 與查表 ["rush"] 重複，只授予一次。
            env = _env()
            act = _act("summon_follower", value=1, hp_value=1,
                token_name="妖精", keyword="rush")
            tpl = env._token_template(act, 1, "rush", "衍生物")
            self.assertEqual((tpl["atk"], tpl["hp"]), (1, 1))
            self.assertEqual(tpl["keywords"], ["rush"])
            f = Follower(tpl, summon_sick=True)
            self.assertTrue(f.can_attack)
            self.assertFalse(f.can_face)  # 突進可打從者、不可打臉
    
        def test_summon_table_stats_dup_keyword(self):
            # 查表身材路徑（value/hp_value 皆 0）：神聖獵鷹 2/2，
            # 費用 3，覆寫層 keyword=storm 與查表 ["storm"] 重複。
            env = _env()
            act = _act("summon_follower", value=0, hp_value=0,
                token_name="神聖獵鷹", keyword="storm")
            tpl = env._token_template(act, 0, "storm", "衍生物")
            self.assertEqual((tpl["atk"], tpl["hp"], tpl["cost"]),
                (2, 2, 3))
            self.assertEqual(tpl["keywords"], ["storm"])
            f = Follower(tpl, summon_sick=True)
            self.assertTrue(f.can_attack)
            self.assertTrue(f.can_face)  # 疾馳可打臉
    
        def test_transform_dup_keyword(self):
            # 變身路徑：怨靈 1/1，覆寫層 keyword=storm 與查表重複。
            env = _env()
            act = _act("transform_follower", value=1, hp_value=1,
                token_name="怨靈", keyword="storm")
            tpl = env._token_template(act, 1, "storm", "變身衍生物")
            self.assertEqual((tpl["atk"], tpl["hp"]), (1, 1))
            self.assertEqual(tpl["keywords"], ["storm"])
    
        def test_generated_card_dup_keyword(self):
            # 加入手牌路徑：蝙蝠 1/1，覆寫層 keyword=drain 與查表重複。
            env = _env()
            act = _act("add_to_hand", token_name="蝙蝠", keyword="drain")
            gen = env._generated_card(act)
            self.assertEqual((gen["atk"], gen["hp"], gen["cost"]),
                (1, 1, 1))
            self.assertEqual(gen["keywords"], ["drain"])
            self.assertEqual(gen["effects_v2"]["keywords"], ["drain"])
    
        def test_generated_card_explicit_stats_dup_keyword(self):
            # 加入手牌＋明文身材路徑：古老的創造物 3/1，
            # 覆寫層 keyword=rush 與查表重複。
            env = _env()
            act = _act("add_to_hand", secondary_value=3, hp_value=1,
                token_name="古老的創造物", keyword="rush")
            gen = env._generated_card(act)
            self.assertEqual((gen["atk"], gen["hp"]), (3, 1))
            self.assertEqual(gen["keywords"], ["rush"])
    
    
    class TestSummonEndToEnd102C(unittest.TestCase):
        """env 層級：保留覆寫層補位 keyword 時，召喚體關鍵字正確且唯一。"""
    
        def test_summon_guardian_golem_with_override_keyword(self):
            env = _env()
            helper = _card("召喚者", branches=[
                _branch("fanfare", [_act(
                    "summon_follower", value=3, hp_value=3,
                    token_name="守護者巨像", keyword="ward")])])
            env.execute_compiled_branches(helper, trigger="fanfare",
                    owner=0)
            self.assertEqual(len(env.boards[0]), 1)
            f = env.boards[0][0]
            self.assertEqual((f.atk, f.hp), (3, 3))
            self.assertTrue(f.ward)
            self.assertEqual(f.card_data["keywords"], ["ward"])
    
        def test_summon_fairy_with_override_keyword(self):
            env = _env()
            helper = _card("召喚者", branches=[
                _branch("fanfare", [_act(
                    "summon_follower", value=1, hp_value=1,
                    token_name="妖精", keyword="rush")])])
            env.execute_compiled_branches(helper, trigger="fanfare",
                    owner=0)
            self.assertEqual(len(env.boards[0]), 1)
            f = env.boards[0][0]
            self.assertEqual((f.atk, f.hp), (1, 1))
            self.assertEqual(f.card_data["keywords"], ["rush"])
            self.assertTrue(f.can_attack)
            self.assertFalse(f.can_face)
    
    
    if __name__ == "__main__":
        unittest.main()
