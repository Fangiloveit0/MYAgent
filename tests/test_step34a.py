"""Step34 子任務 A 測試：語料/編譯規則擴充 + 最新 6 彈篩選。

涵蓋：合成語料 222 例靜默誤解析 0/過度標記 0、Step34A 新句式
語意（全體增減益/敵方關鍵字/trigger/EP-SEP/檢索/棄洗全部/
門檻/守衛 gap）、sim gain_ep/gain_sep 上限、卡包篩選
（card_set_id 最新 6 彈、skipped_old_pack 保留身材關鍵字且
needs_llm=False、rotation/矛盾/unknown、token 連動、
--all-packs 重編舊彈、覆蓋率範圍）、核心契約不變。
執行：python3 tests/test_step34a.py（在 step34/ 目錄下）
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
for _m in ("cv2", "httpx", "imagehash", "rapidocr_onnxruntime"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")

    class _BM:
        def __init__(self, **k):
            self.__dict__.update(k)

        def model_dump(self):
            return dict(self.__dict__)

    _stub.BaseModel = _BM
    _stub.Field = lambda default=None, default_factory=None, description="": \
        default_factory() if default_factory else default
    sys.modules["pydantic"] = _stub

import compile_effects_llm as compiler  # noqa: E402
from compile_effects_llm import (  # noqa: E402
    apply_skipped_old_pack, batch_compile_database,
    compile_with_local_heuristic as C, effects_coverage,
    select_compile_scope)
from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM, MAX_BOARD, MAX_HAND  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402

L, R = "\u3010", "\u3011"


def acts(comp):
    return [a for b in comp["branches"] for a in b["actions"]]


def first(comp):
    return acts(comp)[0]


def mkcard(cid, set_id=None, text="入場曲 抽1張牌。", **kw):
    c = {"id": str(cid), "name": f"卡{cid}", "type": "follower",
         "cost": 2, "atk": 2, "hp": 3, "target": "none",
         "keywords": [], "effects": {}, "raw_text": text,
         "skill_text": text}
    if set_id is not None:
        c["card_set_id"] = set_id
    c.update(kw)
    return c


class TestCorpus(unittest.TestCase):
    def test_corpus_no_silent_no_over(self):
        with open(os.path.join(ROOT, "effects_inventory",
                               "corpus.json"), encoding="utf-8") as f:
            entries = json.load(f)["entries"]
        self.assertEqual(len(entries), 332)
        self.assertEqual(len({e["id"] for e in entries}), 332)
        silent = over = needs = 0
        for e in entries:
            flagged = C(e["text"])["needs_llm"]
            needs += flagged
            silent += e["expect_flag"] and not flagged
            over += not e["expect_flag"] and flagged
        self.assertEqual((needs, silent, over), (53, 0, 0))  # Step72


class TestNewPatterns(unittest.TestCase):
    def test_random_no_side_single_any(self):
        a = acts(C("給予隨機1個從者3點傷害。"))
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["target"], "random_follower")

    def test_all_buff_debuff_targets(self):
        cases = {
            "敵方全體從者獲得-2/-2。": ("buff_follower", -2, "all_opp_followers"),
            "所有從者獲得+1/+1。": ("buff_follower", 1, "all_followers"),
            "自己的其他從者獲得+1/+1。": ("buff_all_ally", 1, "all_other_my_followers"),  # Step70 排除自身
            "給予1個敵方從者+2/+2。": ("buff_follower", 2, "chosen_opp_follower"),
            "1個自己的從者獲得-2/-2。": ("buff_follower", -2, "chosen_my_follower"),
        }
        for text, (atype, val, tgt) in cases.items():
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual((first(comp)["action_type"],
                              first(comp)["value"],
                              first(comp)["target"]), (atype, val, tgt), text)

    def test_keyword_enemy_and_removal(self):
        comp = C(f"給予1個敵方從者{L}守護{R}。")
        self.assertEqual(comp["keywords"], [])
        self.assertEqual((first(comp)["target"],
                          first(comp)["keyword"]),
                         ("chosen_opp_follower", "ward"))
        comp = C(f"給予1個自己的從者{L}突進{R}與{L}吸血{R}。")
        self.assertEqual(comp["keywords"], [])
        self.assertEqual([a["keyword"] for a in acts(comp)],
                         ["rush", "drain"])
        comp = C(f"移除1個敵方從者的{L}守護{R}，抽1張牌。")
        self.assertFalse(comp["needs_llm"])  # Step70 remove_keyword
        self.assertIn("remove_keyword",
                      [a["action_type"] for a in acts(comp)])
        self.assertEqual(comp["keywords"], [])

    def test_triggers(self):
        self.assertEqual(C("此從者被破壞時，抽1張牌。")
                         ["branches"][0]["trigger"], "last_words")
        self.assertEqual(C("攻擊敵方主戰者時，抽1張牌。")
                         ["branches"][0]["trigger"], "strike")
        self.assertEqual(C("對手的回合結束時，抽1張牌。")
                         ["branches"][0]["trigger"], "opp_end_of_turn")
        # Step70：三種 trigger 已建模
        for text, trig in (("受到傷害時，抽1張牌。", "follower_damaged"),
                           ("使用法術時，抽1張牌。", "spell_played"),
                           ("自己的從者進場時，抽1張牌。",
                            "ally_follower_entered")):
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(comp["branches"][0]["trigger"], trig, text)

    def test_guards_flag_compound_unknown(self):
        # Step70：護符破壞/攻血過濾/不會被能力破壞/多指定已支援
        for text in ("破壞1個敵方護符，抽1張牌。",
                     "給予1個生命值為2以下的敵方從者3點傷害，抽1張牌。",
                     "不會被能力破壞，抽1張牌。",
                     "破壞2個敵方從者。"):
            self.assertFalse(C(text)["needs_llm"], text)
        # 真未知仍標記且安全抑制
        comp = C("入場曲 若自己的牌堆中沒有重複的卡，抽2張牌。")
        self.assertTrue(comp["needs_llm"])
        self.assertEqual(comp["branches"][0]["condition_type"],
                         "unsupported")

    def test_tutor_and_add_variants(self):
        a = first(C("從自己的牌組中隨機將1張費用為2的從者加入手牌。"))
        self.assertEqual((a["action_type"], a["source"], a["filter_cost"]),
                         ("tutor", "deck", 2))
        a = first(C("將1張妖精加入手牌。"))
        self.assertEqual((a["action_type"], a["token_name"],
                          a["secondary_value"]), ("add_to_hand", "妖精", 1))
        self.assertFalse(C("將1張妖精加入手牌。")["needs_llm"])

    def test_discard_all_before_draw_order(self):
        comp = C("捨棄所有手牌，抽3張牌。")
        self.assertEqual([a["action_type"] for a in acts(comp)],
                         ["discard_hand", "draw"])
        self.assertEqual(first(comp)["value"], 9)

    def test_conditions_and_var(self):
        br = C("入場曲 若敵方生命值為10以下，給予敵方主戰者3點傷害。")["branches"][0]
        self.assertEqual((br["condition_metric"], br["condition_op"]),
                         ("opp_hp", "<="))
        br = C("入場曲 若自己的場上沒有從者，抽2張牌。")["branches"][0]
        self.assertEqual((br["condition_metric"], br["condition_op"],
                          br["condition_threshold"]), ("my_board", "==", 0))
        a = first(C("給予敵方主戰者等同於自己墓地卡片數量的傷害。"))
        self.assertEqual(a["value_source"], "my_graveyard")

    def test_ep_sep_compile_and_sim_cap(self):
        self.assertEqual(first(C("回復1點EP。"))["action_type"], "gain_ep")
        self.assertEqual(first(C("獲得1點SEP。"))["action_type"], "gain_sep")
        e = SVHeadlessEnv.__new__(SVHeadlessEnv)
        e.turn, e.active = 3, 0
        e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
        e.ep, e.sep = [1, 2], [2, 2]
        e.extra_pp_used = [False, False]
        e.combo_count, e.earth_sigils = [0, 0], [0, 0]
        e.graveyard, e.has_super_evolved = [0, 0], [False, False]
        e.hands = [[], []]
        e.decks = [[mkcard(f"d{i}") for i in range(5)],
                   [mkcard(f"e{i}") for i in range(5)]]
        e.boards = [[], []]
        e.done, e.winner = False, -1
        e.last_illegal_action, e.illegal_count = None, 0
        e._ensure_state()
        card = mkcard("x", text="回復2點EP。獲得1點SEP。")
        card["effects_v2"] = C(card["raw_text"])
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual((e.ep[0], e.sep[0]), (2, 2))

    def test_contract_unchanged(self):
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM, ITEM_DIM), (160, 18, 16))
        self.assertEqual((MAX_HAND, MAX_BOARD), (9, 5))


class TestPackScope(unittest.TestCase):
    def _pool(self, n_sets=8):
        return {str(i): mkcard(i, set_id=10000 + i)
                for i in range(1, n_sets + 1)}

    def test_latest_six_by_card_set_id(self):
        scope = select_compile_scope(self._pool())
        self.assertEqual(scope["method"], "card_set_id")
        self.assertEqual(scope["selected_set_ids"],
                         ["10008", "10007", "10006",
                          "10005", "10004", "10003"])
        self.assertEqual(scope["skipped_ids"], {"1", "2"})

    def test_all_packs_and_custom_n(self):
        self.assertEqual(select_compile_scope(self._pool(), 0)
                         ["skipped_ids"], set())
        self.assertEqual(len(select_compile_scope(self._pool(), 3)
                             ["compile_ids"]), 3)

    def test_skipped_preserves_body_keywords_not_needs_llm(self):
        card = mkcard(1, set_id=10001, text=f"{L}守護{R}入場曲 抽1張牌。",
                      keywords=["ward"], atk=4, hp=5, cost=6,
                      needs_llm=True)
        apply_skipped_old_pack(card)
        self.assertTrue(card["skipped_old_pack"])
        self.assertFalse(card["needs_llm"])
        self.assertFalse(card["effects_v2"]["needs_llm"])
        self.assertEqual(card["effects_v2"]["branches"], [])
        self.assertEqual((card["atk"], card["hp"], card["cost"],
                          card["keywords"]), (4, 5, 6, ["ward"]))
        self.assertEqual(card["effects"]["draw"], 0)

    def test_rotation_fallback_without_set_id(self):
        cards = {"1": mkcard(1, is_include_rotation=True),
                 "2": mkcard(2, is_include_rotation=False)}
        scope = select_compile_scope(cards)
        self.assertEqual(scope["method"], "is_include_rotation")
        self.assertEqual(scope["compile_ids"], {"1"})

    def test_no_info_compiles_all(self):
        scope = select_compile_scope({"1": mkcard(1), "2": mkcard(2)})
        self.assertEqual(scope["method"], "unknown_all")
        self.assertEqual(scope["skipped_ids"], set())

    def test_rotation_contradiction_fallback(self):
        cards = self._pool()
        for i, c in cards.items():
            c["is_include_rotation"] = i in ("1", "2")
        scope = select_compile_scope(cards)
        self.assertEqual(scope["method"],
                         "is_include_rotation_contradiction")
        self.assertEqual(scope["compile_ids"], {"1", "2"})

    def test_unknown_set_unknown_compiles(self):
        cards = self._pool()
        cards["99"] = mkcard(99)
        scope = select_compile_scope(cards)
        self.assertIn("99", scope["compile_ids"])
        self.assertIn("99", scope["unknown_ids"])

    def test_token_linked_to_latest_compiles(self):
        cards = self._pool()
        cards["8"]["related_card_ids"] = ["50"]
        cards["50"] = mkcard(50, set_id=10001, is_token=True)
        scope = select_compile_scope(cards)
        self.assertIn("50", scope["compile_ids"])

    def test_coverage_scope_excludes_old(self):
        cov = effects_coverage(self._pool())
        self.assertEqual(cov["skipped_old_pack"], 2)
        self.assertEqual(cov["with_text"], 6)
        self.assertEqual(cov["needs_llm"], 0)
        cov_all = effects_coverage(self._pool(), latest_packs=0)
        self.assertEqual((cov_all["skipped_old_pack"],
                          cov_all["with_text"]), (0, 8))


class TestBatchPackFilter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = os.path.join(self.tmp.name, "data")
        os.makedirs(self.data)
        self.cards_path = os.path.join(self.data, "cards.json")
        self.report_path = os.path.join(self.data, "needs_llm_report.txt")
        self._old = (compiler.CARDS_DB_PATH,
                     compiler.NEEDS_LLM_REPORT_PATH)
        compiler.CARDS_DB_PATH = self.cards_path
        compiler.NEEDS_LLM_REPORT_PATH = self.report_path

    def tearDown(self):
        (compiler.CARDS_DB_PATH,
         compiler.NEEDS_LLM_REPORT_PATH) = self._old
        self.tmp.cleanup()

    def _run(self, **kw):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            ok = batch_compile_database("local", "", 1, False, 25, **kw)
        return ok, buf.getvalue()

    def test_batch_skips_old_then_all_packs_recompiles(self):
        cards = {str(i): mkcard(i, set_id=10000 + i,
                                text=f"{L}守護{R}入場曲 抽1張牌。",
                                keywords=["ward"])
                 for i in range(1, 9)}
        with open(self.cards_path, "w", encoding="utf-8") as f:
            json.dump(cards, f, ensure_ascii=False)
        ok, out = self._run()
        self.assertTrue(ok)
        self.assertIn("舊彈跳過 2 張", out)
        db = json.load(open(self.cards_path, encoding="utf-8"))
        self.assertTrue(db["1"]["skipped_old_pack"])
        self.assertFalse(db["1"]["needs_llm"])
        self.assertEqual(db["1"]["effects_v2"]["branches"], [])
        self.assertEqual(db["1"]["keywords"], ["ward"])
        self.assertFalse(db["8"].get("skipped_old_pack", False))
        self.assertTrue(db["8"]["effects_v2"]["branches"])
        ok, _out = self._run(latest_packs=0)
        self.assertTrue(ok)
        db = json.load(open(self.cards_path, encoding="utf-8"))
        self.assertFalse(db["1"].get("skipped_old_pack", False))
        self.assertTrue(db["1"]["effects_v2"]["branches"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
