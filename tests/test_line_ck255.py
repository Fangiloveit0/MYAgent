# -*- coding: utf-8 -*-
"""線CK255 產生型資料 JSON/txt 載入 BOM 稽核。

CE255 已修設定/狀態檔；本線補產生型資料：build_meta（draft/
日文名快取/variant 牌表）、check_meta（meta_archetypes/牌表）、
card_text_verify（cards.json/官網快照）、recognition_audit
（manifest）、module_3（已存牌組）、module_4（archetypes/
使用者/訓練牌組）、effect_overrides（核心卡牌表）。
Windows 記事本存檔加 UTF-8 BOM 時，修前 json.load 拋
Unexpected UTF-8 BOM（快取回 {}、draft 判損壞、archetypes
退隨機牌組），txt 首行卡名被 \ufeff 污染對應不到。
utf-8-sig 無 BOM 行為不變。
"""
import contextlib
import datetime
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
if "torch" not in sys.modules:
    _t = types.ModuleType("torch")
    _nn = types.ModuleType("torch.nn")

    class _M:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, d):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

    class _L:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    _nn.Module = _M
    _nn.Sequential = _L
    _nn.Linear = _L
    _nn.LayerNorm = _L
    _nn.GELU = _L
    _nn.Tanh = _L
    _f = types.ModuleType("torch.nn.functional")
    _f.gelu = lambda x: x
    _f.softmax = lambda x, dim=-1: x
    _f.log_softmax = lambda x, dim=-1: x
    _f.mse_loss = lambda a, b: 0.0
    _nn.functional = _f
    _t.nn = _nn
    _t.Tensor = object
    _t.device = lambda n: n
    _t.cuda = types.SimpleNamespace(is_available=lambda: False)
    _t.no_grad = contextlib.nullcontext
    _t.from_numpy = lambda a: a
    _t.tensor = lambda a, device=None: a
    _t.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    _t.load = lambda *a, **k: {}
    _t.save = lambda *a, **k: None
    sys.modules.setdefault("torch", _t)
    sys.modules.setdefault("torch.nn", _nn)
    sys.modules.setdefault("torch.nn.functional", _f)
_qw = types.ModuleType("PyQt6.QtWidgets")
_qw.QApplication = object
_qw.QWidget = object
_q = types.ModuleType("PyQt6")
_q.QtWidgets = _qw
sys.modules.setdefault("PyQt6", _q)
sys.modules.setdefault("PyQt6.QtWidgets", _qw)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import build_meta  # noqa: E402
import card_text_verify  # noqa: E402
import check_meta  # noqa: E402
import effect_overrides  # noqa: E402
import module_3_belief_tracker as m3  # noqa: E402
import module_4_brain as m4  # noqa: E402
import recognition_audit  # noqa: E402

BOM = b"\xef\xbb\xbf"
TODAY = datetime.date(2026, 12, 15)


def _write(dirpath, name, text, bom=True):
    path = os.path.join(dirpath, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write((BOM if bom else b"") + text.encode("utf-8"))
    return path


class _DB:
    cards = {"1": {"id": "1", "name": "測試卡", "class_id": 0,
                   "cost": 1, "type": 1}}


class TestCk255(unittest.TestCase):
    def test_build_meta_cache_and_draft_bom(self):
        with tempfile.TemporaryDirectory() as d:
            cache = _write(d, "cache.json", '{"測試": "1"}')
            self.assertEqual(
                build_meta.load_name_ja_cache(cache), {"測試": "1"})
            draft = _write(d, "draft.json", "{}")
            out = os.path.join(d, "out.json")
            with mock.patch.object(
                    build_meta, "CardDatabase",
                    lambda: types.SimpleNamespace(cards={})):
                with open(os.devnull, "w") as devnull, \
                        contextlib.redirect_stdout(devnull):
                    result = build_meta.build_meta(
                        offline=True, draft_path=draft,
                        out_path=out, cache_path=cache)
            self.assertNotIn("draft 缺失或損壞",
                             " ".join(result["problems"]))
            self.assertTrue(os.path.exists(out))

    def test_build_meta_variant_txt_bom(self):
        with tempfile.TemporaryDirectory() as d:
            draft = {"0": [{"name": "測試構築",
                            "variant_dir": "test",
                            "deck_cards": []}]}
            _write(d, os.path.join("variants", "test", "v1.txt"),
                   "測試卡 x3\n")
            merged, found = build_meta.discover_variant_decks(
                d, draft)
            self.assertEqual(found, {"測試構築": ["v1"]})
            variant = merged["0"][0]["variants"][0]
            self.assertEqual(
                variant["deck_cards"][0]["name_ja"], "測試卡")

    def test_check_meta_bom(self):
        with tempfile.TemporaryDirectory() as d:
            meta = _write(d, "meta.json", '{"0": []}')
            result = check_meta.check_meta_archetypes(meta)
            self.assertFalse(
                any("BOM" in i or "解析失敗" in i
                    for i in result["issues"]), result["issues"])
            header = ("# 測試構築 2026-12-15 蒐集\n"
                      "# 來源: https://example.com/deck\n")
            _write(d, os.path.join("variants", "test", "v1.txt"),
                   header + "測試卡 x3\n")
            variants = check_meta.check_variant_decks(d, TODAY)
            self.assertEqual(variants["total"], 1)
            # BOM 在檔頭 # 前：修前整行不算註解、日期/來源遺失
            self.assertEqual(
                variants["decks"][0]["collected_date"],
                "2026-12-15")
            _write(d, "deck.txt", header + "測試卡 x3\n")
            report = check_meta.check_meta(d, meta, today=TODAY)
            deck = [x for x in report["decks"]
                    if x["file"] == "deck.txt"][0]
            self.assertEqual(deck["total"], 3)
            self.assertEqual(deck["collected_date"], "2026-12-15")
            self.assertEqual(deck["source_url"],
                             "https://example.com/deck")

    def test_card_text_verify_and_manifest_bom(self):
        with tempfile.TemporaryDirectory() as d:
            cards = _write(d, "cards.json", '{"1": {"id": "1"}}')
            self.assertEqual(
                card_text_verify.load_local_cards(cards),
                {"1": {"id": "1"}})
            snap = _write(d, "snap.json",
                          '{"cards": {"1": {"id": "1"}}}')
            self.assertEqual(
                card_text_verify.load_official_snapshot(snap),
                {"1": {"id": "1"}})
            manifest = _write(
                d, "manifest.json",
                '{"samples": [{"image": "a.png"}]}')
            samples = recognition_audit.load_manifest(manifest)
            self.assertEqual(len(samples), 1)
            self.assertTrue(samples[0]["image"].endswith("a.png"))

    def test_module3_saved_decks_bom(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "a.json",
                   '{"name": "A", "deck_ids": ["1"]}')
            with mock.patch.object(m3, "DECKS_DIR", d):
                mgr = m3.PlayerDeckManager.__new__(
                    m3.PlayerDeckManager)
                mgr.saved_decks = {}
                mgr.active_deck_name = ""
                mgr.active_deck_ids = []
                mgr.load_all_saved_decks()
            self.assertEqual(mgr.saved_decks, {"A": ["1"]})

    def test_module4_bom(self):
        with tempfile.TemporaryDirectory() as d:
            arch = _write(d, "arch.json", '{"0": []}')
            decks, warnings = m4.load_archetype_decks_named(
                _DB(), arch)
            self.assertEqual((decks, warnings), ([], []))
            db = types.SimpleNamespace(cards={
                str(i): {"id": str(i), "name": f"測試卡{i}",
                         "class_id": 0, "cost": 1, "type": 1}
                for i in range(1, 15)})
            deck_text = "".join(
                f"測試卡{i} x3\n" for i in range(1, 14))
            deck_text += "測試卡14 x1\n"  # 共 40 張
            user = _write(d, "nai.txt", deck_text)
            cards, warnings = m4.load_user_deck(db, user)
            self.assertIsNotNone(cards, warnings)
            self.assertEqual(len(cards), 40)
            train_dir = os.path.join(d, "training")
            _write(train_dir, "t.txt", deck_text)
            decks, warnings = m4.load_training_decks(
                db, train_dir)
            self.assertEqual(len(decks), 1, warnings)

    def test_core_card_names_bom_and_no_bom_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            _write(d, "deck.txt", "測試卡 x3\n")
            self.assertEqual(effect_overrides.core_card_names(d),
                             {"測試卡": ["deck"]})
        with tempfile.TemporaryDirectory() as d:
            cache = _write(d, "cache.json", '{"測試": "1"}',
                           bom=False)
            self.assertEqual(
                build_meta.load_name_ja_cache(cache), {"測試": "1"})
            # 損壞 JSON 仍降級，不因 BOM 容忍而誤收
            bad = _write(d, "bad.json", "{not json")
            self.assertEqual(build_meta.load_name_ja_cache(bad), {})


if __name__ == "__main__":
    unittest.main()
