# -*- coding: utf-8 -*-
"""Step104 第 3 組：11 張 fallback/demo 種子卡補齊四欄。

驗證對象：module_1_database.create_starter_seed 的 seeds（ids
101101、101201、101202、101301、101302、101303、101401、101501、
101601、101701、101702）。這些卡不在官方原文內，僅供 fallback
meta 牌組與無爬蟲時的種子卡池使用。

預期填值（見 module_1_database.create_starter_seed 註解）：
- card_set_id=0（int）：無所屬真實卡包；數字最小、排序最舊，
  不進最新 6 彈編譯範圍；不用 10000（會虛增基礎彈張數）、
  不用 "fallback" 字串（validator 會另報非數字彈號警告）。
- is_token=False：可組牌 demo 卡，非衍生物。
- deck_enabled_num=3：官網預設值，fallback 牌組實際以 x3 使用。
- card_image_hash=""：無官網卡圖、無真實 hash，不編造。
  注意：data_validation 把空字串視為缺漏，因此 11 張的
  card_image_hash 警告會保留（誠實值，非未修）；本檔以測試
  明確釘住此殘留，勿以假 hash「修掉」警告。

測試不跑 create_starter_seed（會寫檔），改以 AST 讀取種子定義
為準；下游語意另以 module_1 的純函式與 data_validation 核對。
"""
import ast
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

from data_validation import validate_card_pool  # noqa: E402
from module_1_database import deck_copy_cap, is_deck_card  # noqa: E402

MODULE_1_PATH = os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2", "module_1_database.py")

EXPECTED_IDS = ["101101", "101201", "101202", "101301", "101302",
                "101303", "101401", "101501", "101601", "101701",
                "101702"]
EXPECTED_NAMES = {
    "101101": "迅捷劍士", "101201": "疾馳海盜", "101202": "戰術過牌",
    "101301": "烈焰魔彈", "101302": "龍之啟示", "101303": "鋼鐵守護者",
    "101401": "突進騎士", "101501": "致命暗殺者", "101601": "連擊妖精使",
    "101701": "終焉霸主龍", "101702": "創造物核心",
}


def _load_seeds():
    """以 AST 讀取 create_starter_seed 內的 seeds 字面量（不執行）。"""
    with open(MODULE_1_PATH, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) \
                and node.name == "create_starter_seed":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) \
                        and len(stmt.targets) == 1 \
                        and isinstance(stmt.targets[0], ast.Name) \
                        and stmt.targets[0].id == "seeds":
                    return ast.literal_eval(stmt.value)
    raise AssertionError("在 module_1_database 找不到 seeds 定義")


class TestFallbackSeedsFourFields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds = _load_seeds()
        cls.by_id = {s["id"]: s for s in cls.seeds}

    def test_seed_count_and_ids(self):
        self.assertEqual(len(self.seeds), 11)
        self.assertEqual(sorted(self.by_id), sorted(EXPECTED_IDS))
        for cid, name in EXPECTED_NAMES.items():
            self.assertEqual(self.by_id[cid]["name"], name)

    def test_four_fields_present_with_expected_values(self):
        for cid in EXPECTED_IDS:
            card = self.by_id[cid]
            for field in ("card_set_id", "is_token",
                          "deck_enabled_num", "card_image_hash"):
                self.assertIn(field, card, f"{cid} 缺 {field}")
            # card_set_id 為 int 0（非字串、非真實彈號）
            self.assertIsInstance(card["card_set_id"], int)
            self.assertEqual(card["card_set_id"], 0)
            # 非衍生物、可組牌
            self.assertIs(card["is_token"], False)
            # 官網預設值，與 fallback 牌組 x3 用法一致
            self.assertEqual(card["deck_enabled_num"], 3)
            # 無官網卡圖，誠實空字串（不編造 hash）
            self.assertEqual(card["card_image_hash"], "")

    def test_existing_fields_untouched(self):
        """既有欄位不得因補欄而被改動（抽查全部 11 張的型別/身材）。"""
        for cid in EXPECTED_IDS:
            card = self.by_id[cid]
            self.assertIsInstance(card["class_id"], int)
            self.assertIsInstance(card["cost"], int)
            self.assertIn(card["type"], ("follower", "spell", "amulet"))
            self.assertIsInstance(card["keywords"], list)
            self.assertIsInstance(card["effects"], dict)
            self.assertTrue(card["raw_text"])

    def test_deck_semantics(self):
        """下游語意：11 張皆可組牌、同名上限 3（與牌組 x3 一致）。"""
        for cid in EXPECTED_IDS:
            card = self.by_id[cid]
            self.assertTrue(is_deck_card(card), f"{cid} 應可組牌")
            self.assertEqual(deck_copy_cap(card), 3)

    def test_validator_clears_three_fields(self):
        """data_validation：card_set_id / is_token /
        deck_enabled_num 不再有缺漏警告，且不引入新警告
        （非數字彈號、衍生物可組牌、非衍生物禁組牌皆無）。"""
        result = validate_card_pool(
            {s["id"]: dict(s) for s in self.seeds})
        warnings = result["warnings"]
        for field in ("card_set_id", "is_token", "deck_enabled_num"):
            missing = [w for w in warnings
                       if w.get("field") == field
                       and w.get("code") == "missing_field"]
            self.assertEqual(missing, [], f"{field} 仍有缺漏警告")
        bad_codes = {"non_numeric_card_set_id", "token_deck_enabled",
                     "non_token_deck_disabled", "deck_enabled_high"}
        self.assertEqual(
            [w for w in warnings if w.get("code") in bad_codes], [])

    def test_validator_image_hash_warning_remains_by_design(self):
        """card_image_hash="" 仍被 validator 視為缺漏（空字串計為
        缺漏）：11 張警告保留是已知且有意的結果，見模組註解。
        若未來要清掉，須改 validator 的空字串處理，不可編造 hash。
        """
        result = validate_card_pool(
            {s["id"]: dict(s) for s in self.seeds})
        missing = [w for w in result["warnings"]
                   if w.get("field") == "card_image_hash"
                   and w.get("code") == "missing_field"]
        self.assertEqual(len(missing), 11)
        self.assertEqual(sorted(w["card_id"] for w in missing),
                         sorted(EXPECTED_IDS))


if __name__ == "__main__":
    unittest.main()
