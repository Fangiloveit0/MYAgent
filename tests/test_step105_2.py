# -*- coding: utf-8 -*-
"""Step105 第 2 組：11 張 fallback 種子卡四欄修復未生效的根因修復。

問題：Step 104 只在 create_starter_seed 的 seeds 字面量補了四欄，
但該函式僅在卡池為空時執行；crawl 的 cards_to_write 只寫入爬到的
官方卡 id，已存在於 cards.json 的 11 張舊種子記錄（Step 104 合併
前寫入、無四欄）永遠不會被重寫；parse_raw_card 只處理爬蟲 raw，
也不經過種子卡。data_validation 的判定本身無誤（card_set_id=0、
is_token=False、deck_enabled_num=3 皆不判缺），所以修法不在判定處，
而在產出 cards.json 的 crawl 路徑上補 backfill。

修法：module_1_database.backfill_starter_seed_fields（純函式）+
crawl_via_playwright 最終 save 之前呼叫。只補缺鍵或 None 的欄位，
絕不覆寫已有實值；card_image_hash 補 ""（無真實 hash，不編造），
validator 仍會將空字串計為缺漏，此 11 個警告為有意保留。

測試不跑 create_starter_seed / crawl（會寫檔），以舊形狀的種子
記錄 dict 直接驗證 backfill 純函式與 validator 的組合行為，
並以 AST 確認 crawl 確實在最終 save 之前呼叫 backfill。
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
from module_1_database import (  # noqa: E402
    _STARTER_SEED_FALLBACK_FIELDS, _STARTER_SEED_IDS,
    backfill_starter_seed_fields)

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
# Step 104 合併前寫入的舊形狀：無四欄（重現本機 cards.json 內
# 11 張種子記錄的狀態，亦即驗證報告仍報 44 個警告的原因）。
STALE_SEEDS = {
    "101101": {"id": "101101", "name": "迅捷劍士", "class_id": 2,
               "cost": 1, "atk": 1, "hp": 1, "type": "follower",
               "target": "none", "keywords": ["storm"], "effects": {},
               "raw_text": "疾馳", "phash": ""},
    "101201": {"id": "101201", "name": "疾馳海盜", "class_id": 2,
               "cost": 2, "atk": 3, "hp": 1, "type": "follower",
               "target": "none", "keywords": ["storm"], "effects": {},
               "raw_text": "疾馳", "phash": ""},
    "101202": {"id": "101202", "name": "戰術過牌", "class_id": 0,
               "cost": 2, "atk": 0, "hp": 0, "type": "spell",
               "target": "none", "keywords": [], "effects": {"draw": 2},
               "raw_text": "抽取2張卡片。", "phash": ""},
    "101301": {"id": "101301", "name": "烈焰魔彈", "class_id": 3,
               "cost": 3, "atk": 0, "hp": 0, "type": "spell",
               "target": "opp_follower", "keywords": [],
               "effects": {"dmg_follower": 3},
               "raw_text": "給予1個敵方從者3點傷害。", "phash": ""},
    "101302": {"id": "101302", "name": "龍之啟示", "class_id": 4,
               "cost": 3, "atk": 0, "hp": 0, "type": "spell",
               "target": "none", "keywords": [],
               "effects": {"ramp": 1},
               "raw_text": "使自己的PP最大值+1。", "phash": ""},
    "101303": {"id": "101303", "name": "鋼鐵守護者", "class_id": 6,
               "cost": 3, "atk": 2, "hp": 4, "type": "follower",
               "target": "none", "keywords": ["ward"],
               "effects": {"heal": 2},
               "raw_text": "守護 入場曲 回復自己的主戰者2點生命值。",
               "phash": ""},
    "101401": {"id": "101401", "name": "突進騎士", "class_id": 2,
               "cost": 4, "atk": 4, "hp": 3, "type": "follower",
               "target": "none", "keywords": ["rush"], "effects": {},
               "raw_text": "突進", "phash": ""},
    "101501": {"id": "101501", "name": "致命暗殺者", "class_id": 5,
               "cost": 3, "atk": 2, "hp": 3, "type": "follower",
               "target": "none", "keywords": ["bane", "rush"],
               "effects": {}, "raw_text": "突進 必殺", "phash": ""},
    "101601": {"id": "101601", "name": "連擊妖精使", "class_id": 1,
               "cost": 2, "atk": 2, "hp": 2, "type": "follower",
               "target": "my_follower", "keywords": [],
               "effects": {"buff_atk": 2, "buff_hp": 1},
               "raw_text": "入場曲 給予1個自己的從者+2/+1。",
               "phash": ""},
    "101701": {"id": "101701", "name": "終焉霸主龍", "class_id": 4,
               "cost": 7, "atk": 6, "hp": 6, "type": "follower",
               "target": "none", "keywords": ["storm", "ward"],
               "effects": {"dmg_face": 2, "sevo_face": 2},
               "raw_text": "疾馳 守護 入場曲 給予敵方主戰者2點傷害。"
                           "超進化時 給予敵方主戰者2點傷害。",
               "phash": ""},
    "101702": {"id": "101702", "name": "創造物核心", "class_id": 7,
               "cost": 5, "atk": 4, "hp": 5, "type": "follower",
               "target": "opp_follower", "keywords": ["ward"],
               "effects": {"dmg_follower": 4, "draw": 1},
               "raw_text": "守護 入場曲 給予1個敵方從者4點傷害。"
                           "抽取1張卡片。", "phash": ""},
}
# 官方卡對照：四欄齊全，backfill 不得碰、validator 不得報缺漏。
OFFICIAL_CARDS = {
    "10131320": {"id": "10131320", "name": "暴風噴射", "class_id": 3,
                 "cost": 1, "atk": 0, "hp": 0, "type": "spell",
                 "target": "opp_follower", "keywords": [],
                 "effects": {}, "raw_text": "給予1個敵方從者2點傷害。",
                 "card_set_id": 10001, "is_token": False,
                 "deck_enabled_num": 3, "card_image_hash": "a1b2c3",
                 "phash": ""},
    "10831310": {"id": "10831310", "name": "暴風噴射", "class_id": 3,
                 "cost": 1, "atk": 0, "hp": 0, "type": "spell",
                 "target": "opp_follower", "keywords": [],
                 "effects": {}, "raw_text": "給予1個敵方從者2點傷害。",
                 "card_set_id": 10008, "is_token": False,
                 "deck_enabled_num": 3, "card_image_hash": "d4e5f6",
                 "phash": ""},
}


def _stale_pool():
    """舊形狀 11 張種子 + 2 張官方卡的深拷貝（就地修改用）。"""
    pool = {}
    for cid, card in list(STALE_SEEDS.items()) \
            + list(OFFICIAL_CARDS.items()):
        pool[cid] = dict(card)
        pool[cid]["keywords"] = list(card["keywords"])
        pool[cid]["effects"] = dict(card["effects"])
    return pool


def _load_seed_literals():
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


class TestBackfillStarterSeedFields(unittest.TestCase):
    def test_fills_four_fields_on_all_stale_seeds(self):
        """舊形狀 11 張：四欄補齊為預期值，回傳修復張數 11。"""
        pool = _stale_pool()
        repaired = backfill_starter_seed_fields(pool)
        self.assertEqual(repaired, 11)
        for cid in EXPECTED_IDS:
            card = pool[cid]
            self.assertEqual(card["card_set_id"], 0)
            self.assertIs(card["is_token"], False)
            self.assertEqual(card["deck_enabled_num"], 3)
            self.assertEqual(card["card_image_hash"], "")

    def test_never_overwrites_existing_values(self):
        """已有實值（即使與預設不同）絕不覆寫，回傳 0。"""
        pool = {"101101": dict(STALE_SEEDS["101101"],
                               card_set_id=10001, is_token=True,
                               deck_enabled_num=0,
                               card_image_hash="deadbeef")}
        repaired = backfill_starter_seed_fields(pool)
        self.assertEqual(repaired, 0)
        card = pool["101101"]
        self.assertEqual(card["card_set_id"], 10001)
        self.assertIs(card["is_token"], True)
        self.assertEqual(card["deck_enabled_num"], 0)
        self.assertEqual(card["card_image_hash"], "deadbeef")

    def test_none_counts_as_missing(self):
        """值為 None 視同缺漏，應補上預設值。"""
        pool = {"101202": dict(STALE_SEEDS["101202"],
                               card_set_id=None, is_token=None,
                               deck_enabled_num=None,
                               card_image_hash=None)}
        repaired = backfill_starter_seed_fields(pool)
        self.assertEqual(repaired, 1)
        card = pool["101202"]
        self.assertEqual(card["card_set_id"], 0)
        self.assertIs(card["is_token"], False)
        self.assertEqual(card["deck_enabled_num"], 3)
        self.assertEqual(card["card_image_hash"], "")

    def test_partial_repair_only_fills_missing_keys(self):
        """已有 card_set_id=0、缺其餘三欄：只補缺的三欄，仍計修復。"""
        pool = {"101301": dict(STALE_SEEDS["101301"], card_set_id=0)}
        repaired = backfill_starter_seed_fields(pool)
        self.assertEqual(repaired, 1)
        card = pool["101301"]
        self.assertEqual(card["card_set_id"], 0)
        self.assertIs(card["is_token"], False)
        self.assertEqual(card["deck_enabled_num"], 3)
        self.assertEqual(card["card_image_hash"], "")

    def test_ignores_non_seed_and_non_dict_cards(self):
        """官方卡（四欄齊全或缺欄）與非 dict 記錄皆不碰。"""
        pool = _stale_pool()
        pool["10131320"] = dict(OFFICIAL_CARDS["10131320"])
        del pool["10131320"]["card_set_id"]
        del pool["10131320"]["is_token"]
        pool["99999999"] = "not-a-dict"
        repaired = backfill_starter_seed_fields(pool)
        self.assertEqual(repaired, 11)
        self.assertNotIn("card_set_id", pool["10131320"])
        self.assertNotIn("is_token", pool["10131320"])
        self.assertEqual(pool["99999999"], "not-a-dict")

    def test_returns_zero_for_empty_or_non_dict(self):
        self.assertEqual(backfill_starter_seed_fields({}), 0)
        self.assertEqual(backfill_starter_seed_fields(None), 0)
        self.assertEqual(backfill_starter_seed_fields([]), 0)

    def test_existing_seed_fields_untouched(self):
        """補欄不得改動既有欄位（抽查全部 11 張的身材/文字）。"""
        pool = _stale_pool()
        backfill_starter_seed_fields(pool)
        for cid in EXPECTED_IDS:
            card = pool[cid]
            self.assertEqual(card["name"], EXPECTED_NAMES[cid])
            self.assertIsInstance(card["class_id"], int)
            self.assertIsInstance(card["cost"], int)
            self.assertIn(card["type"], ("follower", "spell", "amulet"))
            self.assertIsInstance(card["keywords"], list)
            self.assertIsInstance(card["effects"], dict)
            self.assertTrue(card["raw_text"])

    def test_seed_literal_matches_backfill_defaults(self):
        """種子字面量與 backfill 預設值不得漂移（兩處同一組值）。"""
        seeds = _load_seed_literals()
        self.assertEqual(sorted(_STARTER_SEED_IDS),
                         sorted(EXPECTED_IDS))
        self.assertEqual(len(seeds), 11)
        for seed in seeds:
            for field, value in \
                    _STARTER_SEED_FALLBACK_FIELDS.items():
                self.assertIn(field, seed, f"{seed['id']} 缺 {field}")
                self.assertEqual(seed[field], value,
                                 f"{seed['id']} {field} 與 backfill 不一致")


class TestBackfillValidatorOutcome(unittest.TestCase):
    def _backfilled_pool(self):
        pool = _stale_pool()
        backfill_starter_seed_fields(pool)
        return pool

    def test_validator_clears_three_fields_after_backfill(self):
        """補欄後：card_set_id / is_token / deck_enabled_num
        不再有缺漏警告，且不引入新警告（非數字彈號、衍生物
        可組牌、非衍生物禁組牌、deck_enabled 過高皆無）。"""
        result = validate_card_pool(self._backfilled_pool())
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
        缺漏）：補欄後 11 張警告保留是已知且有意的結果，見模組註解。
        若未來要清掉，須改 validator 的空字串處理，不可編造 hash。
        """
        result = validate_card_pool(self._backfilled_pool())
        missing = [w for w in result["warnings"]
                   if w.get("field") == "card_image_hash"
                   and w.get("code") == "missing_field"]
        self.assertEqual(len(missing), 11)
        self.assertEqual(sorted(w["card_id"] for w in missing),
                         sorted(EXPECTED_IDS))

    def test_validator_flags_stale_pool_before_backfill(self):
        """對照：補欄前舊形狀卡池，四欄各缺 11 張（重現 44 警告）。"""
        result = validate_card_pool(_stale_pool())
        for field in ("card_set_id", "is_token", "deck_enabled_num",
                      "card_image_hash"):
            missing = [w for w in result["warnings"]
                       if w.get("field") == field
                       and w.get("code") == "missing_field"]
            self.assertEqual(len(missing), 11, f"{field} 應缺 11 張")


class TestCrawlWiresBackfillBeforeSave(unittest.TestCase):
    def test_crawl_calls_backfill_before_final_save(self):
        """AST 確認：crawl_via_playwright 在最終 self.save()
        之前呼叫 backfill_starter_seed_fields(self.cards)，
        修復才會隨本次 crawl 落檔、compile 驗證才見效。"""
        with open(MODULE_1_PATH, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        crawl = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) \
                    and node.name == "crawl_via_playwright":
                crawl = node
                break
        self.assertIsNotNone(crawl, "找不到 crawl_via_playwright")
        backfill_lines = []
        save_lines = []
        for node in ast.walk(crawl):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) \
                    and func.id == "backfill_starter_seed_fields":
                backfill_lines.append(node.lineno)
            if isinstance(func, ast.Attribute) \
                    and func.attr == "save" \
                    and isinstance(func.value, ast.Name) \
                    and func.value.id == "self":
                save_lines.append(node.lineno)
        self.assertEqual(len(backfill_lines), 1,
                         "crawl 內應恰好呼叫一次 backfill")
        self.assertTrue(save_lines, "crawl 內應有 self.save()")
        self.assertLess(backfill_lines[0], max(save_lines),
                        "backfill 必須在最終 save 之前呼叫")


if __name__ == "__main__":
    unittest.main()
