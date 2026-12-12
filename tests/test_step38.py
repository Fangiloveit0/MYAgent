"""Step38 測試：主流構築變體不確定性支援。

涵蓋 variant_model（啟發式/empirical/explicit inclusion、
曝光似然校準、variant 抽樣）、belief 後驗不崩塌與標示、
sanitize 清理、build-meta variant 合併/對應/驗證、
check-meta variant 檢查、記牌器期望剩餘、訓練 variant 載入。
執行：python3 tests/test_step38.py（在 step38/ 目錄下）
"""
import contextlib
import os
import random
import sys
import types
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        mod = types.ModuleType(name)
        if name == "keyboard":
            mod.is_pressed = lambda key: False
        sys.modules.setdefault(name, mod)
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0))
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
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

    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.softmax = lambda x, dim=-1: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

import json
import math
import tempfile
import threading
from collections import Counter
from datetime import date

from build_meta import (
    discover_variant_decks, map_draft, parse_variant_deck_text,
    validate_mapped,
)
from check_meta import check_variant_decks
from module_1_database import CardDatabase
from module_3_belief_tracker import (
    OpponentBeliefTracker, sanitize_archetypes,
)
from module_4_brain import load_archetype_decks
from module_6_overlay import tracker_panel_lines
from tracker_panel import build_tracker_panel_data
from variant_model import (
    build_variant_profile, expected_remaining,
    exposure_log_likelihood, heuristic_inclusion,
    sample_variant_counts, slugify_archetype_name,
)


def make_card(cid, class_id=2, **extra):
    card = {"id": str(cid), "name": f"卡{cid}",
            "name_ja": f"カード{cid}", "class_id": class_id,
            "cost": 2, "atk": 2, "hp": 2, "type": "follower",
            "target": "none", "keywords": [], "effects": {},
            "raw_text": "", "phash": ""}
    card.update(extra)
    return card


def make_db(cards):
    db = CardDatabase.__new__(CardDatabase)
    db.db_path = "/nonexistent/cards.json"
    db.cards = {c["id"]: c for c in cards}
    db.hash_index = []
    return db


def deck_ids(start=1, kinds=14):
    """40 張牌表：前 kinds-1 種 3 張、最後補滿。"""
    ids = []
    for i in range(start, start + kinds):
        ids.extend([str(i)] * 3)
    return ids[:40]


def make_belief(db, all_archetypes, active="2", exposed=None):
    belief = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
    belief.db = db
    belief.all_archetypes = all_archetypes
    belief.active_class_id = active
    belief.class_source = "icon" if active != "unknown" else None
    belief.class_uncertain = False
    belief.class_evidence = Counter()
    belief._class_evidence_order = []
    belief.exposed_cards = Counter(exposed or {})
    belief.known_hand_tokens = []
    belief._prev_board_counter = Counter()
    belief.opp_unidentified_count = 0
    belief._token_exposed = Counter()
    belief._lock = threading.RLock()
    return belief


class TestVariantProfile(unittest.TestCase):
    def test_heuristic_inclusion_by_count(self):
        self.assertGreater(heuristic_inclusion(3),
                           heuristic_inclusion(2))
        self.assertGreater(heuristic_inclusion(2),
                           heuristic_inclusion(1))
        self.assertEqual(heuristic_inclusion(0), 0.0)
        # 限制卡 1 張 inclusion 高於一般 1-of
        self.assertGreater(heuristic_inclusion(1, cap=1),
                           heuristic_inclusion(1, cap=3))

    def test_heuristic_profile_marked_estimated(self):
        arch = {"name": "A", "deck_ids": deck_ids()}
        profile = build_variant_profile(arch)
        self.assertEqual(profile["source"], "heuristic")
        self.assertTrue(profile["estimated"])
        self.assertIn("變體推估", profile["label"])
        self.assertGreater(profile["flex_slots_est"], 3)
        core = profile["cards"]["1"]
        self.assertFalse(core["is_flex"])
        self.assertAlmostEqual(
            sum(core["count_probs"].values()), 1.0, places=6)

    def test_empirical_profile_from_variants(self):
        base = deck_ids(1)
        variant = deck_ids(1)
        # variant 換掉卡2、加入卡99 x3
        variant = [c for c in variant if c != "2"] + ["99"] * 3
        variant = variant[:40]
        arch = {"name": "A", "deck_ids": base,
                "variants": [{"name": "v1", "deck_ids": variant}]}
        profile = build_variant_profile(arch)
        self.assertEqual(profile["source"], "empirical")
        self.assertFalse(profile["estimated"])
        self.assertEqual(profile["variant_count"], 1)
        self.assertIn("變體1份", profile["label"])
        # 卡99 只在 variant 出現：inclusion 中等、非 0 非 1
        self.assertGreater(profile["cards"]["99"]["p_include"], 0.2)
        self.assertLess(profile["cards"]["99"]["p_include"], 0.8)
        # 卡2 只在代表表：inclusion 下降
        self.assertLess(profile["cards"]["2"]["p_include"],
                        profile["cards"]["1"]["p_include"])
        # 核心卡不假裝 100%
        self.assertLessEqual(profile["cards"]["1"]["p_include"],
                             0.99)

    def test_explicit_flex_cards(self):
        arch = {"name": "A", "deck_ids": deck_ids(),
                "flex_cards": [{"card_id": "99",
                                "p_include": 0.35, "count": 2}]}
        profile = build_variant_profile(arch)
        self.assertEqual(profile["source"], "explicit")
        self.assertTrue(profile["estimated"])
        self.assertAlmostEqual(
            profile["cards"]["99"]["p_include"], 0.35)
        self.assertTrue(profile["cards"]["99"]["is_flex"])

    def test_slugify(self):
        self.assertEqual(slugify_archetype_name("Combo Forestcraft"),
                         "combo_forestcraft")
        self.assertEqual(slugify_archetype_name("AF Portalcraft"),
                         "af_portalcraft")


class TestExposureLikelihood(unittest.TestCase):
    def setUp(self):
        self.arch = {"name": "A",
                     "deck_ids": ["core"] * 3 + ["mid"] * 2
                     + ["flex"] + deck_ids(10)[:34]}
        self.profile = build_variant_profile(self.arch)

    def lik(self, cid, qty=1, card_class=2, arch_class=2):
        return math.exp(exposure_log_likelihood(
            self.profile, {cid: qty}, {cid: card_class},
            arch_class))

    def test_core_supports_more_than_flex(self):
        self.assertGreater(self.lik("core"), self.lik("mid"))
        self.assertGreater(self.lik("mid"), self.lik("flex"))

    def test_off_list_tech_not_strongly_excluded(self):
        # 表外同職業 tech 卡似然高於舊 0.015 罰則，
        # 但低於表內彈性卡（表內有卡仍受支持）
        self.assertGreater(self.lik("tech"), 0.015)
        self.assertLess(self.lik("tech"), self.lik("flex"))
        # 曝光 2 張表外卡也遠高於舊 0.015^2
        self.assertGreater(self.lik("tech", 2), 0.015 ** 2)

    def test_off_class_strongly_excluded(self):
        self.assertLess(self.lik("off", card_class=6), 0.015)
        self.assertLess(self.lik("off", card_class=6),
                        self.lik("tech") / 5)

    def test_exposed_more_than_base_count_possible(self):
        # 代表表 1 張、曝光 2 張：變體多帶仍可能，不歸零
        self.assertGreater(self.lik("flex", 2), 0.015 ** 2)
        self.assertGreater(self.lik("flex", 2),
                           self.lik("tech", 2))


class TestBeliefVariantPosterior(unittest.TestCase):
    def setUp(self):
        cards = [make_card(i, class_id=2) for i in range(1, 80)]
        cards += [make_card(900, class_id=6),
                  make_card(901, class_id=2)]
        self.db = make_db(cards)
        self.arch_a = {"name": "A", "prior": 0.5,
                       "deck_ids": deck_ids(1)}
        self.arch_b = {"name": "B", "prior": 0.5,
                       "deck_ids": deck_ids(30)}

    def test_no_exposure_prior_unchanged(self):
        belief = make_belief(
            self.db, {"2": [self.arch_a, self.arch_b]})
        posts = dict((a["name"], p)
                     for a, p in belief.get_posteriors())
        self.assertAlmostEqual(posts["A"], 0.5)
        self.assertAlmostEqual(posts["B"], 0.5)

    def test_tech_card_does_not_collapse_posterior(self):
        # 曝光一張兩套都不在表內的同職業卡：後驗不應崩塌，
        # 兩套仍接近（舊版同等 0.015 罰則其實也不崩塌，
        # 重點是與表內核心卡曝光的對比不被放大）
        belief = make_belief(
            self.db, {"2": [self.arch_a, self.arch_b]},
            exposed={"901": 1})
        posts = dict((a["name"], p)
                     for a, p in belief.get_posteriors())
        self.assertAlmostEqual(posts["A"], 0.5, places=6)

    def test_core_card_shifts_but_not_to_certainty(self):
        belief = make_belief(
            self.db, {"2": [self.arch_a, self.arch_b]},
            exposed={"1": 1})
        posts = dict((a["name"], p)
                     for a, p in belief.get_posteriors())
        self.assertGreater(posts["A"], 0.65)
        self.assertLess(posts["A"], 0.90)

    def test_many_exposures_no_underflow(self):
        exposed = {str(i): 3 for i in range(1, 14)}
        belief = make_belief(
            self.db, {"2": [self.arch_a, self.arch_b]},
            exposed=exposed)
        posts = belief.get_posteriors()
        self.assertAlmostEqual(sum(p for _a, p in posts), 1.0)
        self.assertGreater(max(p for _a, p in posts), 0.99)

    def test_label_and_snapshot_mark_variant(self):
        belief = make_belief(
            self.db, {"2": [self.arch_a, self.arch_b]},
            exposed={"1": 1})
        label = belief.get_top_prediction_label()
        self.assertIn("變體推估", label)
        snap = belief.snapshot_state()
        self.assertTrue(snap["variant"]["estimated"])
        self.assertIn("變體推估", snap["variant_label"])

    def test_sample_hidden_pool_variant_distribution(self):
        belief = make_belief(
            self.db, {"2": [self.arch_a]}, exposed={"1": 1})
        pools = belief.sample_hidden_pools(8)
        self.assertEqual(len(pools), 8)
        for pool in pools:
            self.assertEqual(len(pool), 40)
            counts = Counter(c["id"] for c in pool)
            self.assertLessEqual(max(counts.values()), 3)


class TestSanitizeVariants(unittest.TestCase):
    def test_sanitize_cleans_variants_and_flex(self):
        cards = [make_card(i, class_id=2) for i in range(1, 80)]
        cards.append(make_card(900, class_id=2, is_token=True))
        db = make_db(cards)
        raw = {"2": [{
            "name": "A", "prior": 1.0, "deck_ids": deck_ids(1),
            "variants": [
                {"name": "v1", "weight": 2,
                 "deck_ids": deck_ids(5) + ["900", "9999"]},
                {"name": "bad", "deck_ids": ["9999"]},
            ],
            "flex_cards": [
                {"card_id": "70", "p_include": 1.7, "count": 2},
                {"card_id": "900", "p_include": 0.5},
            ],
            "inclusion": {"1": 0.9, "9999": 0.5},
        }]}
        clean, warnings = sanitize_archetypes(raw, db)
        arch = clean["2"][0]
        self.assertEqual(len(arch["variants"]), 1)
        self.assertNotIn("900", arch["variants"][0]["deck_ids"])
        self.assertEqual(arch["variants"][0]["weight"], 2.0)
        self.assertEqual(len(arch["flex_cards"]), 1)
        self.assertEqual(arch["flex_cards"][0]["p_include"], 1.0)
        self.assertNotIn("9999", arch["inclusion"])
        self.assertEqual(arch["variant_model"]["source"],
                         "empirical")
        self.assertTrue(warnings)


class TestSampleVariantCounts(unittest.TestCase):
    def test_empirical_sampling_picks_real_variant(self):
        base = deck_ids(1)
        variant = deck_ids(30)
        arch = {"name": "A", "deck_ids": base,
                "variants": [{"name": "v", "deck_ids": variant}]}
        seen = set()
        for seed in range(20):
            counts = sample_variant_counts(
                arch, rng=random.Random(seed))
            self.assertEqual(sum(counts.values()), 40)
            seen.add("30" in counts)
        self.assertEqual(seen, {True, False})

    def test_heuristic_sampling_respects_exposed(self):
        arch = {"name": "A", "deck_ids": deck_ids(1)}
        for seed in range(10):
            counts = sample_variant_counts(
                arch, rng=random.Random(seed),
                exposed={"1": 2, "99": 1})
            self.assertGreaterEqual(counts["1"], 2)
            self.assertGreaterEqual(counts["99"], 1)
            self.assertLessEqual(sum(counts.values()), 40)

    def test_expected_remaining_discounts_flex(self):
        profile = build_variant_profile(
            {"deck_ids": ["core"] * 3 + ["flex"]})
        self.assertLess(
            expected_remaining(profile["cards"]["flex"], 0), 1.0)
        self.assertLess(
            expected_remaining(profile["cards"]["core"], 0), 3.0)
        self.assertGreater(
            expected_remaining(profile["cards"]["core"], 0),
            expected_remaining(profile["cards"]["flex"], 0))


class TestBuildMetaVariants(unittest.TestCase):
    def setUp(self):
        self.cards = {str(i): make_card(i, class_id=2)
                      for i in range(1, 80)}
        self.index = {f"カード{i}": [str(i)] for i in range(1, 80)}

    def _draft(self):
        return {"2": [{
            "name": "Combo Forestcraft", "prior": 1.0,
            "deck_ids": [],
            "deck_cards": [
                {"name_ja": f"カード{i}", "count": 3}
                for i in range(1, 14)] + [
                {"name_ja": "カード14", "count": 1}],
            "variants": [{
                "name": "高速版", "weight": 1.0, "deck_ids": [],
                "deck_cards": [
                    {"name_ja": f"カード{i}", "count": 3}
                    for i in range(5, 18)] + [
                    {"name_ja": "カード18", "count": 1}],
            }],
            "flex_cards": [
                {"name_ja": "カード70", "p_include": 0.35,
                 "count": 2}],
        }]}

    def test_map_draft_maps_variants_and_flex(self):
        mapped, report = map_draft(self._draft(), self.index,
                                   self.cards)
        arch = mapped["2"][0]
        self.assertEqual(len(arch["deck_ids"]), 40)
        self.assertEqual(len(arch["variants"][0]["deck_ids"]), 40)
        self.assertEqual(arch["flex_cards"][0]["card_id"], "70")
        self.assertEqual(report[0]["variant_count"], 1)
        self.assertEqual(arch["variant_model"]["source"],
                         "empirical")
        self.assertIn("70", arch["inclusion_estimate"])
        problems, _warnings = validate_mapped(mapped, self.cards)
        self.assertEqual(problems, [])

    def test_parse_variant_deck_text(self):
        text = ("# variant_name: 高速版\n# weight: 0.5\n"
                "# 來源: https://example.com/v\n"
                "# 2026-12-12 蒐集\n\n"
                "牌組名稱: Combo 高速\n\nカード1 x3\nカード2 x2\n")
        var = parse_variant_deck_text(text)
        self.assertEqual(var["name"], "高速版")
        self.assertEqual(var["weight"], 0.5)
        self.assertEqual(var["total"], 5)
        self.assertEqual(var["source_url"],
                         "https://example.com/v")
        self.assertEqual(var["collected_at"], "2026-12-12")

    def test_discover_variant_decks(self):
        with tempfile.TemporaryDirectory() as tmp:
            slug_dir = os.path.join(
                tmp, "variants", "combo_forestcraft")
            os.makedirs(slug_dir)
            with open(os.path.join(slug_dir, "fast.txt"), "w",
                      encoding="utf-8") as f:
                f.write("# variant_name: 高速版\n"
                        "# 2026-12-12 蒐集\n"
                        "# 來源: https://example.com/v\n\n"
                        "牌組名稱: Combo 高速\n\n"
                        + "".join(f"カード{i} x3\n"
                                  for i in range(1, 14))
                        + "カード14 x1\n")
            with open(os.path.join(slug_dir, "_example.txt"), "w",
                      encoding="utf-8") as f:
                f.write("カード1 x3\n")
            draft = {"2": [{"name": "Combo Forestcraft",
                            "deck_ids": [], "deck_cards": []}]}
            merged, found = discover_variant_decks(tmp, draft)
            self.assertEqual(found, {"Combo Forestcraft": ["高速版"]})
            var = merged["2"][0]["variants"][0]
            self.assertEqual(var["total"], 40)
            # 原 draft 不被修改
            self.assertNotIn("variants", draft["2"][0])

    def test_check_variant_decks(self):
        with tempfile.TemporaryDirectory() as tmp:
            slug_dir = os.path.join(tmp, "variants", "combo")
            os.makedirs(slug_dir)
            with open(os.path.join(slug_dir, "bad.txt"), "w",
                      encoding="utf-8") as f:
                f.write("# 2026-12-12 蒐集\n"
                        "# 來源: https://example.com/v\n\n"
                        "牌組名稱: Bad\n\nカード1 x3\n")
            result = check_variant_decks(tmp, date(2026, 12, 12))
            self.assertEqual(result["total"], 1)
            self.assertTrue(result["issues"])
            empty = check_variant_decks(
                os.path.join(tmp, "nope"), date(2026, 12, 12))
            self.assertEqual(empty["total"], 0)
            self.assertEqual(empty["issues"], [])


class TestTrackerPanelVariant(unittest.TestCase):
    def test_panel_variant_fields_and_flex_rows(self):
        arch = {"name": "A", "deck_ids": deck_ids(1),
                "flex_cards": [{"card_id": "70",
                                "p_include": 0.5, "count": 2}]}
        lookup = {str(i): make_card(i) for i in range(1, 80)}
        panel = build_tracker_panel_data(
            posteriors=[(arch, 0.8)],
            exposed_cards=Counter({"1": 1}),
            card_lookup=lookup)
        opp = panel["opponent"]
        self.assertIn("變體", opp["variant_label"])
        self.assertTrue(opp["variant"]["estimated"])
        self.assertLess(opp["expected_total_remaining"],
                        opp["total_remaining"] + 5)
        rows = {r["id"]: r for r in opp["rows"]}
        self.assertIn("inclusion_prob", rows["1"])
        self.assertLess(rows["1"]["expected_remaining"],
                        rows["1"]["remaining"] + 0.5)
        text = "\n".join(t for t, _s in tracker_panel_lines(panel))
        self.assertIn("變體", text)
        self.assertIn("期望剩餘", text)


class TestTrainingVariants(unittest.TestCase):
    def test_load_archetype_decks_includes_variants(self):
        cards = [make_card(i, class_id=2) for i in range(1, 80)]
        db = make_db(cards)
        data = {"2": [{
            "name": "A", "prior": 1.0, "deck_ids": deck_ids(1),
            "variants": [{"name": "v", "deck_ids": deck_ids(30)}],
        }]}
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False,
                encoding="utf-8") as f:
            json.dump(data, f)
            path = f.name
        try:
            decks, _warnings = load_archetype_decks(db, path)
        finally:
            os.unlink(path)
        self.assertEqual(len(decks), 2)
        self.assertTrue(all(len(d) == 40 for d in decks))


class TestRealDraftVariantDirs(unittest.TestCase):
    def test_thirteen_archetypes_have_variant_dir(self):
        path = os.path.join(
            SRC, "meta_decks", "meta_archetypes_draft.json")
        with open(path, encoding="utf-8") as f:
            draft = json.load(f)
        archs = [a for lst in draft.values() for a in lst]
        self.assertEqual(len(archs), 13)
        for arch in archs:
            self.assertEqual(
                arch["variant_dir"],
                slugify_archetype_name(arch["name"]))
            self.assertEqual(arch["variants"], [])
        readme = os.path.join(
            SRC, "meta_decks", "variants", "README.md")
        self.assertTrue(os.path.isfile(readme))


if __name__ == "__main__":
    unittest.main(verbosity=2)
