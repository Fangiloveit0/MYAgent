# -*- coding: utf-8 -*-
"""Step82：cards.json 與官網中/日文卡文比對驗證。"""
import json
import os
import sys
import tempfile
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

from card_text_verify import (  # noqa: E402
    check_tag_cleaning, compare_cards, compare_detail_pages,
    extract_numbers, extract_official_raw, format_report,
    language_sanity, load_official_snapshot, merge_official_pages,
    normalize_for_compare, run_verify, save_official_snapshot,
    select_sample)
from module_1_database import clean_skill_text  # noqa: E402


def _official_entry(name, skill, evo_skill="", cost=2, atk=2,
                    life=2, evo_atk=4, evo_life=4, type_num=1,
                    class_num=1, set_id="10010"):
    return {
        "common": {
            "card_id": "x", "name": name, "cost": cost,
            "atk": atk, "life": life, "type": type_num,
            "class": class_num, "card_set_id": set_id,
            "skill_text": skill, "is_token": False,
            "is_include_rotation": True, "deck_enabled_num": 3,
        },
        "evo": {"atk": evo_atk, "life": evo_life,
                "skill_text": evo_skill},
    }


def _local_from_official(cid, entry, name_ja=""):
    common, evo = entry["common"], entry["evo"]
    card = {
        "id": cid, "name": common["name"],
        "cost": common["cost"], "atk": common["atk"],
        "hp": common["life"], "class_id": common["class"],
        "type": "follower", "card_set_id": common["card_set_id"],
        "is_token": False, "is_include_rotation": True,
        "deck_enabled_num": 3,
        "skill_text": clean_skill_text(common["skill_text"]),
        "raw_text": clean_skill_text(common["skill_text"]),
        "evo_skill_text": clean_skill_text(evo["skill_text"]),
        "evo_atk": evo["atk"], "evo_life": evo["life"],
    }
    if name_ja:
        card["name_ja"] = name_ja
    return card


def _fixture(n=6):
    """n 張中日對照 fixture（ja 含假名，通過語言健全性）。"""
    cht, ja, local = {}, {}, {}
    for i in range(n):
        cid = f"1000000{i}"
        cht[cid] = _official_entry(
            f"測試精靈{i}",
            "【入場曲】抽1張牌。獲得<color=Keyword>疾馳</color>。",
            evo_skill="【進化時】對敵方主戰者造成2點傷害。")
        cht[cid]["common"]["card_id"] = cid
        ja[cid] = _official_entry(
            f"テストエルフ{i}",
            "【ファンファーレ】カードを1枚引く。"
            "<color=Keyword>疾走</color>を持つ。",
            evo_skill="【進化時】相手リーダーに2ダメージ。")
        ja[cid]["common"]["card_id"] = cid
        local[cid] = _local_from_official(
            cid, cht[cid], name_ja=f"テストエルフ{i}")
    return local, cht, ja


class TestExtractOfficial(unittest.TestCase):
    def test_raw_tags_preserved_and_key_mismatch(self):
        payload = {"data": {"card_details": {
            "111": {"common": {"card_id": "222", "name": "甲",
                               "skill_text":
                                   "<color=Keyword>疾馳</color>"},
                    "evo": {"skill_text": "進化文"}},
            "333": {"common": {"card_id": "333", "name": "乙"},
                    "evo": []},
        }}}
        raw = extract_official_raw(payload)
        self.assertEqual(
            raw["111"]["common"]["skill_text"],
            "<color=Keyword>疾馳</color>")  # 原文未清理
        self.assertEqual(raw["111"]["common"]["_key_mismatch"], "222")
        self.assertEqual(raw["333"]["evo"], {})

    def test_merge_duplicates_recorded(self):
        page = {"data": {"card_details": {
            "1": {"common": {"card_id": "1", "name": "甲"}}}}}
        merged = merge_official_pages([page, page])
        self.assertEqual(merged["_duplicate_ids"], ["1"])
        self.assertEqual(len([k for k in merged
                              if not k.startswith("_")]), 1)


class TestTagCleaning(unittest.TestCase):
    def test_clean_ok(self):
        raw = "【入場曲】獲得<color=Keyword>疾馳</color>，抽2張牌。"
        self.assertEqual(check_tag_cleaning(
            raw, clean_skill_text(raw)), [])

    def test_format_only_is_warning(self):
        issues = check_tag_cleaning("抽2張牌。\n結束。",
                                    "抽2張牌。 結束。")
        self.assertEqual([i["code"] for i in issues],
                         ["text_format_only"])
        self.assertEqual(issues[0]["severity"], "warning")

    def test_substantive_mismatch_and_numbers(self):
        issues = check_tag_cleaning("【入場曲】抽2張牌。",
                                    "【入場曲】抽3張牌。")
        codes = {i["code"] for i in issues}
        self.assertIn("text_mismatch", codes)
        self.assertIn("number_mismatch", codes)

    def test_residue_and_unknown_tag(self):
        issues = check_tag_cleaning(
            "獲得<foo>疾馳</foo>&amp;突進",
            "獲得<color=Keyword>疾馳</color>&amp;突進")
        codes = {i["code"] for i in issues}
        self.assertIn("tag_residue", codes)
        self.assertIn("entity_residue", codes)
        self.assertIn("unknown_tag", codes)

    def test_marker_mismatch(self):
        issues = check_tag_cleaning("【入場曲】抽1張牌。",
                                    "抽1張牌。")
        self.assertIn("marker_mismatch",
                      {i["code"] for i in issues})

    def test_numbers_fullwidth_and_normalize(self):
        self.assertEqual(extract_numbers("抽２張、造成10點"),
                         ["2", "10"])
        self.assertEqual(
            normalize_for_compare("<color=Keyword>疾馳</color>\n抽牌"),
            "疾馳 抽牌")


class TestCompareCards(unittest.TestCase):
    def test_full_match_ok(self):
        local, cht, ja = _fixture()
        result = compare_cards(local, cht, ja)
        self.assertTrue(result["ok"], result["errors"])
        self.assertTrue(result["full"])
        self.assertEqual(result["checked"], 6)
        self.assertEqual(result["errors"], [])

    def test_field_and_text_mismatches(self):
        local, cht, ja = _fixture()
        cid = sorted(local)[0]
        local[cid]["cost"] = 9
        local[cid]["name"] = "錯名"
        local[cid]["skill_text"] = "【入場曲】抽5張牌。"
        local[cid]["raw_text"] = local[cid]["skill_text"]
        local[cid]["evo_atk"] = 99
        local[cid]["name_ja"] = "まちがい"
        result = compare_cards(local, cht, ja)
        self.assertFalse(result["ok"])
        codes = {i["code"] for i in result["errors"]}
        self.assertIn("field_mismatch", codes)
        self.assertIn("name_mismatch", codes)
        self.assertIn("text_mismatch", codes)
        self.assertIn("name_ja_mismatch", codes)

    def test_presence_full_mode(self):
        local, cht, ja = _fixture()
        cht["9999999"] = _official_entry("官網新卡", "【入場曲】抽1張。")
        local["8888888"] = dict(local[sorted(local)[0]],
                                id="8888888", name="本機舊卡")
        result = compare_cards(local, cht, ja)
        codes = {i["code"] for i in result["errors"]}
        self.assertIn("official_not_in_local", codes)
        warn_codes = {i["code"] for i in result["warnings"]}
        self.assertIn("local_not_on_official", warn_codes)

    def test_ja_cross_check_warnings_not_errors(self):
        local, cht, ja = _fixture()
        cid = sorted(local)[0]
        ja[cid]["common"]["skill_text"] = \
            "【ファンファーレ】カードを3枚引く。"
        result = compare_cards(local, cht, ja)
        self.assertTrue(result["ok"], result["errors"])
        self.assertIn("ja_number_diff",
                      {i["code"] for i in result["warnings"]})

    def test_ja_language_mismatch_is_error(self):
        local, cht, _ja = _fixture()
        # locale 失效：ja 抓到的其實是中文版
        result = compare_cards(local, cht, cht)
        self.assertFalse(result["ok"])
        self.assertIn("lang_mismatch",
                      {i["code"] for i in result["errors"]})

    def test_missing_fields_and_name_ja_missing(self):
        local, cht, ja = _fixture()
        cid = sorted(local)[0]
        local[cid]["missing_fields"] = ["cost"]
        for card in local.values():
            card.pop("name_ja", None)
        result = compare_cards(local, cht, ja)
        self.assertIn("local_missing_fields",
                      {i["code"] for i in result["errors"]})
        self.assertIn("name_ja_missing",
                      {i["code"] for i in result["warnings"]})

    def test_language_sanity_small_sample_warns(self):
        _local, cht, _ja = _fixture(2)
        issues = language_sanity(cht, "cht")
        self.assertEqual(issues[0]["code"], "lang_unverified")


class TestSampleAndDetail(unittest.TestCase):
    def test_sample_deterministic_and_suspect_forced(self):
        local, _cht, _ja = _fixture(20)
        suspect = sorted(local)[-1]
        local[suspect]["missing_fields"] = ["atk"]
        first = select_sample(local, sample=5, seed=7)
        second = select_sample(local, sample=5, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertIn(suspect, first)
        self.assertEqual(len(select_sample(local, sample=0)), 20)

    def test_detail_compare(self):
        local, _cht, _ja = _fixture()
        cid = sorted(local)[0]
        details = {cid: {
            "card_name": local[cid]["name"],
            "skill_text": local[cid]["skill_text"],
            "evo_skill_text": "【進化時】造成9點傷害。",
        }}
        result = compare_detail_pages(local, details, lang="cht")
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["code"],
                         "detail_text_mismatch")


class TestRunVerify(unittest.TestCase):
    def _write_cards(self, tmp, local):
        path = os.path.join(tmp, "cards.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(local, f, ensure_ascii=False)
        return path

    def test_run_with_injected_fetcher_and_report(self):
        local, cht, ja = _fixture()
        officials = {"cht": (cht, True), "ja": (ja, True)}
        with tempfile.TemporaryDirectory() as tmp:
            cards_path = self._write_cards(tmp, local)
            report_path = os.path.join(tmp, "report.txt")
            code = run_verify(
                cards_path=cards_path, report_path=report_path,
                fetcher=lambda lang, max_pages, log:
                    officials[lang],
                log=lambda *a: None,
                generated_at="2026-12-13 10:00:00")
            self.assertEqual(code, 0)
            with open(report_path, encoding="utf-8") as f:
                report = f.read()
            self.assertIn("判定：通過", report)
            self.assertIn("官網日文版：6 張", report)

    def test_incomplete_fetch_full_mode_fails(self):
        local, cht, _ja = _fixture()
        with tempfile.TemporaryDirectory() as tmp:
            cards_path = self._write_cards(tmp, local)
            code = run_verify(
                cards_path=cards_path,
                report_path=os.path.join(tmp, "r.txt"),
                fetcher=lambda lang, max_pages, log: (cht, False),
                log=lambda *a: None)
            self.assertEqual(code, 1)

    def test_snapshot_roundtrip_offline(self):
        local, cht, _ja = _fixture()
        with tempfile.TemporaryDirectory() as tmp:
            snap = os.path.join(tmp, "official_cht.json")
            save_official_snapshot(cht, "cht", path=snap,
                                   generated_at="2026-12-13")
            loaded = load_official_snapshot(snap)
            self.assertEqual(
                loaded[sorted(cht)[0]]["common"]["skill_text"],
                cht[sorted(cht)[0]]["common"]["skill_text"])
            cards_path = self._write_cards(tmp, local)

            def _no_network(*a, **k):
                raise AssertionError("離線模式不應連網")

            code = run_verify(
                cards_path=cards_path, langs=("cht",),
                offline={"cht": snap},
                report_path=os.path.join(tmp, "r.txt"),
                fetcher=_no_network,
                log=lambda *a: None)
            self.assertEqual(code, 0)

    def test_format_report_counts(self):
        local, cht, ja = _fixture()
        local[sorted(local)[0]]["cost"] = 9
        result = compare_cards(local, cht, ja)
        report = format_report(result, meta={"seed": 82})
        self.assertIn("判定：未通過", report)
        self.assertIn("field_mismatch: 1", report)

    def test_wiring_main_spec_readme(self):
        here = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2")
        for filename, needle in (
                ("main.py", "verify-cards"),
                ("main.py", "card_text_verify"),
                ("sv_ai_v2.spec", "card_text_verify"),
                ("README.md", "verify-cards")):
            with open(os.path.join(here, filename),
                      encoding="utf-8") as f:
                self.assertIn(needle, f.read(), filename)



class TestOverrideClearAndOverwrite(unittest.TestCase):
    """Step82 追加：舊覆寫清除、人工編寫結果覆蓋。"""

    def _ws(self, notes="入場抽1張牌，無條件。"):
        from manual_authoring import CHECKLIST_ITEMS
        return {
            "card": {"card_id": "c1", "names": ["測試卡", "テスト"]},
            "mode": "replace", "source": "官網卡面查證",
            "author": "tester", "reading_notes": notes,
            "checklist": {k: True for k in CHECKLIST_ITEMS},
            "card_text": {"skill_text": "【入場曲】抽1張牌。",
                          "evo_skill_text": ""},
            "effects": {"target_mode": "none", "keywords": [],
                        "branches": [{"trigger": "fanfare",
                                      "actions": [{
                                          "action_type": "draw",
                                          "value": 1}]}]},
        }

    def test_clear_overrides_archives_and_empties(self):
        from manual_authoring import clear_overrides
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "effect_overrides.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"說明": "保留", "overrides": [
                    {"names": ["舊卡"], "source": "舊",
                     "effects": {}},
                    {"names": ["舊卡2"], "source": "舊",
                     "effects": {}}]}, f, ensure_ascii=False)
            result = clear_overrides(path, today="20261213-100000")
            self.assertEqual(result["cleared"], 2)
            self.assertTrue(os.path.exists(result["archive_path"]))
            raw = json.load(open(path, encoding="utf-8"))
            self.assertEqual(raw["overrides"], [])
            self.assertEqual(raw["說明"], "保留")
            archived = json.load(open(result["archive_path"],
                                      encoding="utf-8"))
            self.assertEqual(len(archived["overrides"]), 2)
            # 再清一次：無可清、不捏造封存
            again = clear_overrides(path, today="20261213-100001")
            self.assertEqual(again, {"cleared": 0,
                                     "archive_path": None})

    def test_submit_overwrites_and_dedupes_old(self):
        from manual_authoring import submit_worksheet
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "effect_overrides.json")
            old = {"names": ["測試卡"], "card_ids": ["c1"],
                   "source": "舊覆寫", "effects": {}}
            other = {"names": ["別卡"], "card_ids": ["c9"],
                     "source": "保留", "effects": {}}
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"overrides": [old, other, dict(old)]}, f,
                          ensure_ascii=False)
            entry = submit_worksheet(self._ws(), path,
                                     today="2026-12-13")
            self.assertTrue(entry["replaced"])
            self.assertEqual(entry["removed_duplicates"], 1)
            raw = json.load(open(path, encoding="utf-8"))
            names = [e["names"][0] for e in raw["overrides"]]
            self.assertEqual(names, ["測試卡", "別卡"])
            self.assertEqual(raw["overrides"][0]["source"],
                             "官網卡面查證")
            self.assertNotIn("replaced", raw["overrides"][0])


class _FakePerception:
    """注入用假 perception：回傳固定辨識結果。"""

    def diagnose_hand_cards(self, frame):
        return [
            {"card": {"id": "10000000"}, "confidence": "high",
             "method": "name_ocr"},
            {"card": None, "confidence": "low",
             "method": "unknown"},
        ]

    def detect_board_boxes(self, frame, side):
        return [(0, 0, 1, 1)] if side == "my" else []

    def _crop(self, frame, box):
        return frame

    def identify_board_slot(self, slot):
        return {"id": "10000001", "id_confidence": "medium",
                "id_method": "board_phash"}, 2, 2


class TestRecognitionAudit(unittest.TestCase):
    def test_score_and_evaluate(self):
        from recognition_audit import (
            evaluate_predictions, score_zone, wilson_interval)
        score = score_zone(
            ["a", "b", "c"],
            [{"id": "a", "confidence": "high"},
             {"id": "unknown_hand", "confidence": "low"}])
        self.assertEqual((score["correct"], score["total"]), (1, 3))
        self.assertFalse(score["count_exact"])
        self.assertEqual(score["unknown"], 1)
        result = evaluate_predictions([{
            "hand": ["a"], "hand_pred": [{"id": "a"}],
            "my_board": None, "opp_board": [],
            "opp_board_pred": []}])
        self.assertEqual(result["overall_accuracy"], 1.0)
        self.assertFalse(result["sufficient"])  # 樣本不足明示
        low, high = wilson_interval(90, 100)
        self.assertLess(low, 0.9)
        self.assertGreater(high, 0.9)

    def test_run_audit_with_fake_perception(self):
        from recognition_audit import run_audit
        with tempfile.TemporaryDirectory() as tmp:
            manifest = os.path.join(tmp, "manifest.json")
            with open(manifest, "w", encoding="utf-8") as f:
                json.dump({"samples": [{
                    "image": "shot.png",
                    "hand": ["10000000", "10000002"],
                    "my_board": ["10000001"],
                    "opp_board": []}]}, f)
            report = os.path.join(tmp, "report.txt")
            code = run_audit(
                manifest_path=manifest, report_path=report,
                perception_factory=_FakePerception,
                image_loader=lambda path: object(),
                cards={}, log=lambda *a: None,
                generated_at="2026-12-13 10:00:00")
            self.assertEqual(code, 0)
            text = open(report, encoding="utf-8").read()
            self.assertIn("手牌", text)
            self.assertIn("樣本不足", text)
            # 門檻未達回傳 1（手牌 1/2 + 場上 1/1 = 2/3）
            code = run_audit(
                manifest_path=manifest, report_path=report,
                min_accuracy=0.95,
                perception_factory=_FakePerception,
                image_loader=lambda path: object(),
                cards={}, log=lambda *a: None)
            self.assertEqual(code, 1)

    def test_manifest_name_resolution(self):
        from recognition_audit import resolve_expected_ids
        cards = {"1": {"name": "甲卡", "name_ja": "甲"},
                 "2": {"name": "乙卡"}, "3": {"name": "乙卡"}}
        resolved = resolve_expected_ids(
            [{"image": "x.png", "hand": ["甲卡", "乙卡", "9"],
              "my_board": None, "opp_board": None}], cards)
        self.assertEqual(resolved[0]["hand"], ["1", "乙卡", "9"])
        self.assertEqual(resolved[0]["unresolved_labels"], ["乙卡"])


if __name__ == "__main__":
    unittest.main()
