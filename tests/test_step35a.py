"""Step35 子任務 A 測試：本地自查 Step33-34 修正。

涵蓋：calibration 權重載入失敗中止/weights_path 透傳/
min_samples 下限 load 一致/unhashable game_id、explain
校準局數正值守衛、needs_llm 清單與 compile 篩選一致
（rotation 矛盾/推定入選列、unknown/舊彈 token 不列）、
process_single_card 空/非字串 raw_text 與 skill_text
fallback、EP/SEP 中文句式與 sim 下限、crawl 未安裝
playwright 不覆寫既有卡池/setup_all python 實跑檢查/
update.bat checkout 檢查與 compile --force。
執行：python3 tests/test_step35a.py（在 step35/ 目錄下）
"""
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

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

import calibration as cal  # noqa: E402
import compile_effects_llm as compiler  # noqa: E402
from compile_effects_llm import (  # noqa: E402
    compile_with_local_heuristic as C, format_needs_llm_report,
    needs_llm_entries, process_single_card)
from explain import format_win_prob  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def needs_card(cid, **kw):
    c = {"id": str(cid), "name": f"卡{cid}", "type": "follower",
         "cost": 2, "keywords": [], "raw_text": "未知效果。",
         "skill_text": "未知效果。", "needs_llm": True,
         "effects_v2": {"needs_llm": True,
                        "unparsed_segments": ["未知效果"]}}
    c.update(kw)
    return c


class TestCalibrationFixes(unittest.TestCase):
    def test_min_samples_floor_on_load_and_usable(self):
        weak = {"method": "platt", "params": {"a": 1.0, "b": 0.0},
                "n_samples": 5}
        # Step35A：min_samples=0 不再繞過 MIN_SAMPLES 下限
        self.assertFalse(cal.is_usable_calibration(weak, min_samples=0))
        self.assertFalse(cal._valid_calibration(weak, 0))
        strong = {**weak, "n_samples": cal.MIN_SAMPLES}
        self.assertTrue(cal.is_usable_calibration(strong, min_samples=0))

    def test_min_samples_none_does_not_crash(self):
        samples = [(0.5, 1, i % 30) for i in range(150)] + \
                  [(-0.5, 0, i % 30) for i in range(150)]
        self.assertIsNotNone(cal.fit_calibration(samples,
                                                 min_samples=None))
        self.assertIsNone(cal.calibration_reject_reason(
            samples, min_samples=None))
        self.assertIsNotNone(cal.calibration_reject_reason(
            samples[:10], min_samples="bad"))

    def test_unhashable_game_id_and_dict_sample(self):
        samples = [(0.5, 1, ["g", i % 30]) for i in range(150)] + \
                  [(-0.5, 0, ["g", i % 30]) for i in range(150)]
        self.assertIsNotNone(cal.fit_calibration(samples))
        # 無 0/1 鍵的 dict 樣本丟棄不 crash（KeyError）
        self.assertIn("樣本不足", cal.calibration_reject_reason(
            [{"a": 1}] * 10))

    def test_build_real_setup_load_failure_aborts(self):
        fake_brain = types.ModuleType("module_4_brain")

        class FakeNet:
            def to(self, device):
                return self

            def eval(self):
                return self

        fake_brain.SVAlphaNetV2 = FakeNet
        fake_brain._load_weights = lambda m, p, d: False
        fake_brain.build_random_decks = lambda db, num_decks=10: []
        fake_brain.load_archetype_decks = lambda db: (
            [[{"id": "1"}], [{"id": "2"}]], [])
        fake_brain.load_user_deck = lambda db: (None, [])
        fake_brain.make_torch_evaluator = lambda m, d: (lambda x: None)
        fake_torch = types.ModuleType("torch")
        fake_torch.device = lambda name: name
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: False)
        db = types.SimpleNamespace(cards={"1": {}})
        with tempfile.TemporaryDirectory() as d:
            weights = os.path.join(d, "custom.pt")
            with open(weights, "wb") as f:
                f.write(b"corrupt")
            with mock.patch.dict(sys.modules, {
                    "module_4_brain": fake_brain, "torch": fake_torch}):
                out = cal._build_real_setup(db, weights_path=weights)
        _db, decks, evaluator, path, error, digest = out
        self.assertIsNone(evaluator)
        self.assertEqual(path, weights)  # 自訂路徑透傳不被忽略
        self.assertIn("載入失敗", error)
        self.assertIsNone(digest)

    def test_explain_games_positive_guard(self):
        self.assertIn("自我對局60局", format_win_prob(
            55.0, calibrated=True, calibration_games=60))
        for bad in (-5, 0, "x", None):
            text = format_win_prob(55.0, calibrated=True,
                                   calibration_games=bad,
                                   calibration_n=bad)
            self.assertIn("（校準）", text, bad)
            self.assertNotIn("-5", text)


class TestNeedsLlmScope(unittest.TestCase):
    def test_rotation_contradiction_lists_rotation_not_skipped(self):
        cards = {}
        for s in range(1, 16):
            cards[str(1000 + s)] = needs_card(
                1000 + s, card_set_id=s,
                is_include_rotation=s in (1, 2))
        self.assertEqual([e["id"] for e in needs_llm_entries(cards)],
                         ["1001", "1002"])
        text = format_needs_llm_report(cards)
        self.assertIn("is_include_rotation_contradiction", text)
        self.assertNotIn("卡1015", text)

    def test_unknown_and_linked_old_token_not_listed(self):
        cards = {str(2000 + s): needs_card(2000 + s, card_set_id=s,
                                           needs_llm=False)
                 for s in range(10, 16)}
        cards["9999"] = needs_card(9999)  # 卡包不明：編譯但不列
        cards["8888"] = needs_card(  # 連結入編譯的舊彈 token 不列
            8888, card_set_id=1, is_token=True,
            original_card_id="2015")
        self.assertEqual(needs_llm_entries(cards), [])

    def test_rotation_inferred_without_set_listed(self):
        cards = {str(2000 + s): needs_card(2000 + s, card_set_id=s,
                                           needs_llm=False)
                 for s in range(10, 16)}
        cards["7777"] = needs_card(7777, is_include_rotation=True)
        self.assertEqual([e["id"] for e in needs_llm_entries(cards)],
                         ["7777"])

    def test_unknown_all_lists_all(self):
        # 全無 card_set_id/rotation：unknown_all 全列（不誤殺）
        cards = {"1": needs_card(1), "2": needs_card(2)}
        self.assertEqual([e["id"] for e in needs_llm_entries(cards)],
                         ["1", "2"])

    def test_set_limit_none_and_zero_list_all(self):
        cards = {"1": needs_card(1, card_set_id=1),
                 "2": needs_card(2, card_set_id=2)}
        self.assertEqual(len(needs_llm_entries(cards, set_limit=None)), 2)
        self.assertEqual(len(needs_llm_entries(cards, set_limit=0)), 2)


class TestProcessSingleCard(unittest.TestCase):
    def test_empty_raw_falls_back_to_skill_text(self):
        card = {"name": "a", "type": "spell", "cost": 1,
                "raw_text": "", "skill_text": "入場曲 抽取1張卡片。",
                "needs_llm": True, "keywords": []}
        _cid, out, err = process_single_card("1", dict(card),
                                             "local", "m")
        self.assertIsNone(err)
        self.assertFalse(out["needs_llm"])
        self.assertTrue(out["effects_v2"]["branches"])

    def test_none_and_non_str_raw_no_crash(self):
        for raw in (None, 123):
            card = {"name": "a", "type": "follower", "cost": 1,
                    "raw_text": raw, "needs_llm": True, "keywords": []}
            _cid, out, err = process_single_card("1", dict(card),
                                                 "local", "m")
            self.assertIsNone(err)
            self.assertFalse(out["needs_llm"])  # 殘留旗標清除
            self.assertEqual(out["effects_v2"]["branches"], [])


class TestEpSep(unittest.TestCase):
    def test_chinese_and_word_order_variants(self):
        cases = {"回復1點進化點。": "gain_ep",
                 "獲得1點超進化點。": "gain_sep",
                 "EP回復1點。": "gain_ep",
                 "SEP回復1點。": "gain_sep",
                 "回復SEP1點。": "gain_sep",
                 "回復1點SEP。": "gain_sep"}
        for text, want in cases.items():
            comp = C("入場曲 " + text)
            acts = [a for b in comp["branches"] for a in b["actions"]]
            self.assertEqual([a["action_type"] for a in acts], [want],
                             text)
            self.assertFalse(comp["needs_llm"], text)

    def test_sim_negative_value_floor_zero(self):
        e = SVHeadlessEnv.__new__(SVHeadlessEnv)
        e.turn, e.active = 3, 0
        e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
        e.ep, e.sep = [1, 2], [1, 2]
        e.extra_pp_used = [False, False]
        e.combo_count, e.earth_sigils = [0, 0], [0, 0]
        e.graveyard, e.has_super_evolved = [0, 0], [False, False]
        e.hands = [[], []]
        e.decks = [[], []]
        e.boards = [[], []]
        e.done, e.winner = False, -1
        e.last_illegal_action, e.illegal_count = None, 0
        e._ensure_state()
        card = {"id": "x", "name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [
                        {"action_type": "gain_ep", "value": -5},
                        {"action_type": "gain_sep", "value": -5}]}]}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual((e.ep[0], e.sep[0]), (0, 0))


class TestCrawlAndBats(unittest.TestCase):
    def test_crawl_no_playwright_keeps_existing_cards(self):
        db = object.__new__(CardDatabase)
        db.cards = {"1": {"name": "既有卡"}}
        seeded = []
        db.create_starter_seed = lambda: seeded.append(True)
        with mock.patch.dict(sys.modules, {"playwright": None,
                                           "playwright.sync_api": None}):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                result = db.crawl_via_playwright()
        self.assertFalse(result)
        self.assertEqual(seeded, [])  # 不覆寫既有 993 張卡池
        self.assertIn("保留既有卡片庫", out.getvalue())

    def test_crawl_no_playwright_seeds_when_empty(self):
        db = object.__new__(CardDatabase)
        db.cards = {}
        seeded = []
        db.create_starter_seed = lambda: seeded.append(True)
        with mock.patch.dict(sys.modules, {"playwright": None,
                                           "playwright.sync_api": None}):
            with contextlib.redirect_stdout(io.StringIO()):
                result = db.crawl_via_playwright()
        self.assertFalse(result)
        self.assertEqual(seeded, [True])

    def test_bat_fixes_and_crlf(self):
        for name in ("setup_all.bat", "update.bat"):
            with open(os.path.join(SRC, name), "rb") as f:
                raw = f.read()
            self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"), name)
        with open(os.path.join(SRC, "setup_all.bat"),
                  encoding="utf-8") as f:
            setup = f.read()
        self.assertIn("python --version", setup)
        with open(os.path.join(SRC, "update.bat"),
                  encoding="utf-8") as f:
            update = f.read()
        lines = [ln.strip() for ln in update.splitlines()]
        checkout = lines.index("git checkout main")
        self.assertTrue(any("if errorlevel 1" in ln
                            for ln in lines[checkout:checkout + 3]))
        self.assertIn(
            "python compile_effects_llm.py --provider local --force",
            lines)

    def test_needs_llm_report_gitignored(self):
        with open(os.path.join(ROOT, ".gitignore"),
                  encoding="utf-8") as f:
            self.assertIn("sv_ai_v2/data/needs_llm_report.txt", f.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
