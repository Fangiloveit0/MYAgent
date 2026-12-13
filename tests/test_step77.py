"""Step77：build-meta evolved 變體 30 張修正。

Nai setup_all [4/7] 失敗：Clue Swordcraft/evolved_g3
deck_ids 共 30 張需 40。根因：evolution 寫 evolved 變體時
卡池缺 name_ja 退用中文 name，build-meta 只索引日文名，
中文名對應不到遺失張數，且壞變體讓 build-meta 整體失敗
中斷 setup_all。修正：雙語索引、evolved 逐行尾註 card_id
優先對應、對應不完整變體整份略過不中斷（代表構築仍嚴格）。
執行：python3 tests/test_step77.py（在 step77/ 目錄下）
"""
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        mod = types.ModuleType(name)
        if name == "keyboard":
            mod.is_pressed = lambda key: False
        sys.modules.setdefault(name, mod)
    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")
    pil.Image.Image = type("Image", (), {})
    sys.modules.setdefault("PIL", pil)
    sys.modules.setdefault("PIL.Image", pil.Image)
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace()
    qt_gui = types.ModuleType("PyQt6.QtGui")
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    rapid = types.ModuleType("rapidocr_onnxruntime")
    rapid.RapidOCR = object
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)


_install_stubs()

import build_meta as bm  # noqa: E402
from build_meta import (  # noqa: E402
    build_name_index, map_draft, parse_variant_deck_text,
    prune_bad_variants, validate_mapped,
)
from check_meta import parse_deck_counts  # noqa: E402
from evolution import format_evolved_deck_text  # noqa: E402
from module_3_belief_tracker import parse_deck_text  # noqa: E402


def _cards(with_ja=False):
    """14 種皇家卡；預設只有中文 name（模擬 cht 卡池缺
    name_ja，Nai 本機 evolved 變體即以中文名寫入）。"""
    cards = {}
    for i in range(14):
        cid = str(10100000 + i)
        card = {"id": cid, "name": f"中文卡{i}", "class_id": 2,
                "cost": i % 5, "atk": 2, "hp": 2,
                "type": "follower", "deck_enabled_num": 3,
                "is_token": False, "is_deck_card": True}
        if with_ja:
            card["name_ja"] = f"カード{i}"
        cards[cid] = card
    return cards


def _deck_ids():
    return [str(10100000 + i) for i in range(13)
            for _ in range(3)] + [str(10100013)]


def _draft(variants):
    return {"2": [{
        "name": "Clue Swordcraft", "prior": 1.0, "deck_ids": [],
        "deck_cards": [{"name_ja": f"中文卡{i}", "count": 3}
                       for i in range(13)]
        + [{"name_ja": "中文卡13", "count": 1}],
        "variants": variants}]}


def _index(cards):
    return build_name_index(
        cards, name_keys=("name_ja", "name", "card_name"))


class TestBilingualIndex(unittest.TestCase):
    def test_index_covers_all_name_fields_deduped(self):
        cards = _cards(with_ja=True)
        cards["10100000"]["card_name"] = "中文卡0"  # 與 name 同值
        index = _index(cards)
        self.assertEqual(index["カード0"], ["10100000"])
        self.assertEqual(index["中文卡0"], ["10100000"])

    def test_legacy_chinese_evolved_maps_40(self):
        # Nai 既有 evolved 檔：中文卡名、無 card_id 尾註
        cards = _cards()
        text = ("# variant_name: evolved g3 2026-12-13\n"
                "# weight: 0.73\n\n"
                "牌組名稱: Clue Swordcraft evolved g3\n\n"
                + "".join(f"中文卡{i} x3\n" for i in range(13))
                + "中文卡13 x1\n")
        var = parse_variant_deck_text(text)
        self.assertEqual(var["total"], 40)
        mapped, report = map_draft(_draft([var]), _index(cards),
                                   cards)
        arch = mapped["2"][0]
        self.assertEqual(len(arch["deck_ids"]), 40)
        self.assertEqual(len(arch["variants"][0]["deck_ids"]), 40)
        self.assertEqual(report[0]["variant_unresolved"], [])
        problems, _ = validate_mapped(mapped, cards)
        self.assertEqual(problems, [])


class TestEvolvedCardIdRoundTrip(unittest.TestCase):
    def test_format_parse_map_exact_ids(self):
        cards = _cards()
        db = types.SimpleNamespace(cards=cards)
        text = format_evolved_deck_text(
            _deck_ids(), db, archetype_name="Clue Swordcraft",
            generation=3, winrate=0.73, eval_games=26,
            date_str="2026-12-13")
        self.assertIn("# card_id: 10100000", text)
        var = parse_variant_deck_text(text)
        self.assertEqual(var["total"], 40)
        # 即使卡名索引全空，card_id 尾註仍精確對應
        mapped, report = map_draft(_draft([var]), {}, cards)
        got = mapped["2"][0]["variants"][0]["deck_ids"]
        self.assertEqual(sorted(got), sorted(_deck_ids()))
        self.assertEqual(report[0]["variant_unresolved"], [])

    def test_same_name_reprints_kept_separate(self):
        text = ("# variant_name: evolved g1 2026-12-13\n\n"
                "同名卡 x2  # card_id: 10100000\n"
                "同名卡 x1  # card_id: 10100001\n")
        var = parse_variant_deck_text(text)
        self.assertEqual(var["total"], 3)
        self.assertEqual(
            [(e["name_ja"], e["count"], e["card_id"])
             for e in var["deck_cards"]],
            [("同名卡", 2, "10100000"),
             ("同名卡", 1, "10100001")])

    def test_preset_id_wins_over_name_mapping(self):
        cards = _cards()
        var = {"name": "evolved", "weight": 1.0, "deck_ids": [],
               "deck_cards": [
                   {"name_ja": "中文卡0", "count": 3,
                    "card_id": "10100001"}]}
        mapped, _ = map_draft(_draft([var]), _index(cards), cards)
        self.assertEqual(
            mapped["2"][0]["variants"][0]["deck_ids"],
            ["10100001"] * 3)

    def test_check_meta_and_import_parse_comments(self):
        cards = _cards()
        db = types.SimpleNamespace(cards=cards)
        text = format_evolved_deck_text(
            _deck_ids(), db, archetype_name="Clue Swordcraft",
            generation=3, winrate=0.73, eval_games=26,
            date_str="2026-12-13")
        counts = parse_deck_counts(text)
        self.assertEqual(counts["total"], 40)
        self.assertEqual(counts["no_qty_lines"], [])
        result = parse_deck_text(text, cards)
        self.assertTrue(result["ok"], result)
        self.assertEqual(sorted(result["deck_ids"]),
                         sorted(_deck_ids()))


class TestPruneBadVariants(unittest.TestCase):
    def _mapped_with_bad_and_good(self):
        cards = _cards()
        bad = {"name": "evolved g3 2026-12-13", "weight": 0.73,
               "deck_ids": [],
               "deck_cards": [{"name_ja": f"中文卡{i}", "count": 3}
                              for i in range(10)]}  # 只對應 30 張
        good = {"name": "高速版", "weight": 1.0, "deck_ids": [],
                "deck_cards": [{"name_ja": f"中文卡{i}", "count": 3}
                               for i in range(13)]
                + [{"name_ja": "中文卡13", "count": 1}]}
        mapped, _ = map_draft(_draft([bad, good]), _index(cards),
                              cards)
        return cards, mapped

    def test_bad_variant_dropped_good_kept(self):
        cards, mapped = self._mapped_with_bad_and_good()
        self.assertEqual(
            len(mapped["2"][0]["variants"][0]["deck_ids"]), 30)
        dropped = prune_bad_variants(mapped, cards)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["variant"],
                         "evolved g3 2026-12-13")
        self.assertTrue(any("30" in r for r in dropped[0]["reasons"]))
        kept = mapped["2"][0]["variants"]
        self.assertEqual([v["name"] for v in kept], ["高速版"])
        problems, _ = validate_mapped(mapped, cards)
        self.assertEqual(problems, [])

    def test_unknown_and_over_cap_variant_dropped(self):
        cards = _cards()
        mapped = {"2": [{
            "name": "Clue Swordcraft", "deck_ids": _deck_ids(),
            "variants": [
                {"name": "未知卡版",
                 "deck_ids": _deck_ids()[:-1] + ["99999999"]},
                {"name": "超量版",
                 "deck_ids": ["10100000"] * 4 + _deck_ids()[3:39]},
            ]}]}
        dropped = prune_bad_variants(mapped, cards)
        self.assertEqual({d["variant"] for d in dropped},
                         {"未知卡版", "超量版"})
        self.assertEqual(mapped["2"][0]["variants"], [])

    def test_representative_still_fatal(self):
        cards, mapped = self._mapped_with_bad_and_good()
        mapped["2"][0]["deck_ids"] = mapped["2"][0]["deck_ids"][:30]
        prune_bad_variants(mapped, cards)
        problems, _ = validate_mapped(mapped, cards)
        self.assertTrue(any("Clue Swordcraft]" in p
                            and "30" in p for p in problems))


class TestBuildMetaEndToEnd(unittest.TestCase):
    def _run_build_meta(self, tmp, variant_texts):
        cards = _cards()
        meta_dir = os.path.join(tmp, "meta_decks")
        slug_dir = os.path.join(meta_dir, "variants",
                                "clue_swordcraft")
        os.makedirs(slug_dir)
        draft = _draft([])
        draft_path = os.path.join(
            meta_dir, "meta_archetypes_draft.json")
        with open(draft_path, "w", encoding="utf-8") as f:
            json.dump(draft, f, ensure_ascii=False)
        for fname, text in variant_texts.items():
            with open(os.path.join(slug_dir, fname), "w",
                      encoding="utf-8") as f:
                f.write(text)
        fake_db = types.SimpleNamespace(cards=cards)
        orig = bm.CardDatabase
        bm.CardDatabase = lambda: fake_db
        try:
            result = bm.build_meta(
                offline=True, draft_path=draft_path,
                out_path=os.path.join(tmp, "meta_archetypes.json"),
                cache_path=os.path.join(tmp, "card_name_ja.json"))
        finally:
            bm.CardDatabase = orig
        with open(os.path.join(tmp, "meta_archetypes.json"),
                  encoding="utf-8") as f:
            written = json.load(f)
        return result, written

    def test_bad_evolved_variant_does_not_block(self):
        # 重現 Nai 情境：evolved 變體只對應 30 張（其餘卡名
        # 對不到），build-meta 應略過它並成功，不中斷 setup_all
        bad_text = ("# variant_name: evolved g3 2026-12-13\n"
                    "# weight: 0.73\n\n"
                    "牌組名稱: Clue Swordcraft evolved g3\n\n"
                    + "".join(f"中文卡{i} x3\n" for i in range(10))
                    + "不存在的卡甲 x3\n不存在的卡乙 x3\n"
                    "不存在的卡丙 x3\n不存在的卡丁 x1\n")
        with tempfile.TemporaryDirectory() as tmp:
            result, written = self._run_build_meta(
                tmp, {"evolved_g3_2026-12-13_deadbeef.txt": bad_text})
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(len(result["dropped_variants"]), 1)
        arch = written["2"][0]
        self.assertEqual(len(arch["deck_ids"]), 40)
        self.assertEqual(arch.get("variants") or [], [])

    def test_chinese_evolved_variant_kept(self):
        good_text = ("# variant_name: evolved g3 2026-12-13\n"
                     "# weight: 0.73\n\n"
                     "牌組名稱: Clue Swordcraft evolved g3\n\n"
                     + "".join(f"中文卡{i} x3\n" for i in range(13))
                     + "中文卡13 x1\n")
        with tempfile.TemporaryDirectory() as tmp:
            result, written = self._run_build_meta(
                tmp, {"evolved_g3_2026-12-13_0a2fc4f3.txt": good_text})
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["dropped_variants"], [])
        variants = written["2"][0]["variants"]
        self.assertEqual(len(variants), 1)
        self.assertEqual(len(variants[0]["deck_ids"]), 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
