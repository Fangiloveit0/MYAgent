"""Step43B 測試：自我演進變體引擎（evolution.py）。

覆蓋：合法性修復（未知/衍生物/異職業/同名超限/限制卡1/
不足補齊/超量截斷）、突變與交叉不破壞 40 張與上限、
evaluate_deck_vs_meta 介面與種子可重現、evolved 寫檔格式
（暫存目錄、不覆蓋、檔頭相容 parse_variant_deck_text）、
run_evolution 小規模端到端（log_callback、保存門檻）。
執行：python3 tests/test_step43b.py（在 step43/ 目錄下）
"""
import json
import os
import random
import sys
import tempfile
import types
import unittest
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_stubs():
    # module_2_simulator -> module_1_database 拖入 cv2/httpx/
    # imagehash；本機無此三套件時以 stub 滿足 import（同既有測試）
    for name in ("cv2", "httpx", "imagehash"):
        if name in sys.modules:
            continue
        try:
            __import__(name)
            continue
        except ImportError:
            pass
        mod = types.ModuleType(name)
        if name == "imagehash":
            mod.hex_to_hash = lambda text: int(text, 16)
            mod.phash = lambda img, hash_size=8: 0
        sys.modules[name] = mod


_install_stubs()

import evolution as ev  # noqa: E402


def make_card(cid, class_id, cost=2, atk=2, hp=2, **extra):
    card = {"id": cid, "name": f"卡{cid}", "name_ja": f"カード{cid}",
            "class_id": class_id, "cost": cost, "atk": atk, "hp": hp,
            "type": "follower", "target": "none", "keywords": [],
            "effects": {},
            # Step116：沙盒限定輪替，假卡明示輪替合法
            #（deck_pool_ids 預設 rotation_only=True，缺欄位
            # 視為非輪替，假卡池會全空）
            "is_include_rotation": True}
    card.update(extra)
    return card


def make_db():
    """合成卡池：職業1/2 各 18 種 + 中立 10 種 + 限制卡 + 衍生物。"""
    cards = {}
    for cls in (1, 2):
        for i in range(18):
            cid = f"{cls}{i:02d}"
            cards[cid] = make_card(cid, cls, cost=1 + i % 6,
                                   atk=1 + i % 5, hp=1 + i % 4)
    for i in range(10):
        cid = f"0{i:02d}"
        cards[cid] = make_card(cid, 0, cost=1 + i % 4)
    # 限制卡（deck_enabled_num=1）與衍生物（不可組牌）
    cards["199"] = make_card("199", 1, cost=7, atk=7, hp=7,
                             deck_enabled_num=1)
    cards["198"] = make_card("198", 1, is_token=True)
    cards["197"] = make_card("197", 1, deck_enabled_num=0)
    return types.SimpleNamespace(cards=cards)


def base_deck(db, class_id=1):
    # 職業卡優先（deck_pool_ids 依 id 排序會先排中立，組出
    # 近全中立牌組不合實況，職業推斷也會失真）
    pool = sorted(ev.deck_pool_ids(db, class_id),
                  key=lambda cid: (db.cards[cid]["class_id"] == 0, cid))
    deck = []
    for cid in pool:
        deck.extend([cid] * min(3, ev.copy_cap(db.cards[cid])))
        if len(deck) >= 40:
            break
    return deck[:40]


def make_meta_pool(db):
    pool = []
    for cls, slug, name in ((1, "alpha_forestcraft", "Alpha Forestcraft"),
                            (2, "beta_swordcraft", "Beta Swordcraft")):
        deck = base_deck(db, cls)
        variant = ev.mutate_deck(deck, db, class_id=cls,
                                 rng=random.Random(cls), swaps=2)
        pool.append({"name": name, "slug": slug, "class_id": cls,
                     "prior": 0.5, "deck_ids": deck,
                     "variants": [{"name": "v1", "weight": 1.0,
                                   "deck_ids": variant}]})
    return pool


class TestLegalityRepair(unittest.TestCase):
    def setUp(self):
        self.db = make_db()

    def test_base_deck_legal(self):
        ok, reasons = ev.is_legal_deck(base_deck(self.db), self.db)
        self.assertTrue(ok, reasons)

    def test_repair_drops_unknown_token_wrong_class(self):
        deck = base_deck(self.db)[:30] + \
            ["不存在", "198", "197", "200", "201"] * 2
        fixed = ev.repair_deck(deck, self.db, class_id=1,
                               rng=random.Random(0))
        self.assertEqual(len(fixed), 40)
        ok, reasons = ev.is_legal_deck(fixed, self.db, class_id=1)
        self.assertTrue(ok, reasons)
        self.assertNotIn("198", fixed)
        self.assertNotIn("200", fixed)

    def test_repair_caps_copies_and_restricted(self):
        deck = ["100"] * 10 + ["199"] * 5 + base_deck(self.db)
        fixed = ev.repair_deck(deck, self.db, class_id=1,
                               rng=random.Random(1))
        counts = Counter(fixed)
        self.assertEqual(len(fixed), 40)
        self.assertLessEqual(counts["100"], 3)
        self.assertLessEqual(counts["199"], 1)  # 限制卡上限 1

    def test_repair_fills_short_and_trims_long(self):
        short = ev.repair_deck(["100"] * 3, self.db, class_id=1)
        self.assertEqual(len(short), 40)
        self.assertTrue(ev.is_legal_deck(short, self.db)[0])
        long_deck = base_deck(self.db) + base_deck(self.db, 2)
        fixed = ev.repair_deck(long_deck, self.db, class_id=1,
                               rng=random.Random(2))
        self.assertEqual(len(fixed), 40)
        self.assertTrue(ev.is_legal_deck(fixed, self.db)[0])

    def test_repair_deterministic_without_rng(self):
        a = ev.repair_deck(["100"], self.db, class_id=1)
        b = ev.repair_deck(["100"], self.db, class_id=1)
        self.assertEqual(a, b)

    def test_repair_insufficient_pool_raises(self):
        tiny = types.SimpleNamespace(cards={"100": make_card("100", 1)})
        with self.assertRaises(ValueError):
            ev.repair_deck([], tiny, class_id=1)

    def test_is_legal_rejects_violations(self):
        deck = base_deck(self.db)
        self.assertFalse(ev.is_legal_deck(deck[:39], self.db)[0])
        over = deck[:37] + ["199"] * 3
        ok, reasons = ev.is_legal_deck(over, self.db, class_id=1)
        self.assertFalse(ok)
        self.assertTrue(any("199" in r for r in reasons))


class TestGeneticOperators(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.deck = base_deck(self.db)

    def test_mutate_keeps_legality_many_seeds(self):
        for seed in range(30):
            child = ev.mutate_deck(self.deck, self.db, class_id=1,
                                   rng=random.Random(seed))
            self.assertEqual(len(child), 40)
            ok, reasons = ev.is_legal_deck(child, self.db, class_id=1)
            self.assertTrue(ok, (seed, reasons))
            for cid, qty in Counter(child).items():
                self.assertLessEqual(
                    qty, ev.copy_cap(self.db.cards[cid]))

    def test_mutate_swaps_bounded_and_parent_untouched(self):
        original = list(self.deck)
        child = ev.mutate_deck(self.deck, self.db, class_id=1,
                               rng=random.Random(7), swaps=3)
        self.assertEqual(self.deck, original)
        diff = sum((Counter(child) - Counter(original)).values())
        self.assertLessEqual(diff, 3)

    def test_crossover_keeps_legality_many_seeds(self):
        other = ev.mutate_deck(self.deck, self.db, class_id=1,
                               rng=random.Random(99), swaps=3)
        other = ev.mutate_deck(other, self.db, class_id=1,
                               rng=random.Random(98), swaps=3)
        for seed in range(30):
            child = ev.crossover_decks(self.deck, other, self.db,
                                       class_id=1,
                                       rng=random.Random(seed))
            self.assertEqual(len(child), 40)
            ok, reasons = ev.is_legal_deck(child, self.db, class_id=1)
            self.assertTrue(ok, (seed, reasons))

    def test_crossover_genes_from_parents(self):
        # 補卡優先雙親聯集：子代卡種應 ⊆ 雙親聯集（池足夠時）
        other = base_deck(self.db)
        other = ev.mutate_deck(other, self.db, class_id=1,
                               rng=random.Random(5), swaps=3)
        child = ev.crossover_decks(self.deck, other, self.db,
                                   class_id=1, rng=random.Random(3))
        self.assertLessEqual(set(child),
                             set(self.deck) | set(other))


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.pool = make_meta_pool(self.db)
        self.deck = base_deck(self.db)

    def test_evaluate_interface(self):
        result = ev.evaluate_deck_vs_meta(
            self.deck, self.db, games=6, meta_pool=self.pool, seed=42)
        self.assertEqual(result["games"], 6)
        self.assertEqual(result["wins"] + result["losses"]
                         + result["draws"], 6)
        self.assertIsNotNone(result["winrate"])
        self.assertGreaterEqual(result["winrate"], 0.0)
        self.assertLessEqual(result["winrate"], 1.0)
        self.assertFalse(result["repaired"])
        self.assertEqual(set(result["per_archetype"]),
                         {"alpha_forestcraft", "beta_swordcraft"})
        for entry in result["per_archetype"].values():
            self.assertEqual(entry["games"], 3)
            self.assertIsNotNone(entry["winrate"])
            self.assertIn("name", entry)

    def test_evaluate_seed_reproducible(self):
        a = ev.evaluate_deck_vs_meta(self.deck, self.db, games=6,
                                     meta_pool=self.pool, seed=123)
        b = ev.evaluate_deck_vs_meta(self.deck, self.db, games=6,
                                     meta_pool=self.pool, seed=123)
        self.assertEqual(a["winrate"], b["winrate"])
        self.assertEqual(a["wins"], b["wins"])
        self.assertEqual(a["per_archetype"], b["per_archetype"])

    def test_evaluate_empty_pool_honest_none(self):
        result = ev.evaluate_deck_vs_meta(self.deck, self.db, games=4,
                                          meta_pool=[], seed=1)
        self.assertIsNone(result["winrate"])
        self.assertEqual(result["games"], 0)
        self.assertTrue(result["warnings"])

    def test_evaluate_marks_repaired(self):
        result = ev.evaluate_deck_vs_meta(self.deck[:20], self.db,
                                          games=2, meta_pool=self.pool,
                                          seed=1)
        self.assertTrue(result["repaired"])
        self.assertEqual(result["games"], 2)


class TestSaveEvolved(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.deck = base_deck(self.db)

    def test_write_format_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path1 = ev.save_evolved_variant(
                self.deck, self.db, slug="alpha_forestcraft",
                archetype_name="Alpha Forestcraft", generation=3,
                winrate=0.625, eval_games=26, variants_dir=tmp,
                date_str="2026-12-12")
            self.assertTrue(os.path.basename(path1)
                            .startswith("evolved_"))
            self.assertEqual(os.path.basename(os.path.dirname(path1)),
                             "alpha_forestcraft")
            with open(path1, encoding="utf-8") as f:
                text1 = f.read()
            # 同內容重跑不覆蓋、產生新檔
            path2 = ev.save_evolved_variant(
                self.deck, self.db, slug="alpha_forestcraft",
                archetype_name="Alpha Forestcraft", generation=3,
                winrate=0.625, eval_games=26, variants_dir=tmp,
                date_str="2026-12-12")
            self.assertNotEqual(path1, path2)
            with open(path1, encoding="utf-8") as f:
                self.assertEqual(f.read(), text1)
            # 檔頭：演化產物明示、世代、勝率、日期、weight 依勝率
            self.assertIn("演化產物，非人工牌表", text1)
            self.assertIn("# evolved: true", text1)
            self.assertIn("# generation: 3", text1)
            self.assertIn("0.6250", text1)
            self.assertIn("2026-12-12", text1)
            self.assertIn("# weight: 0.625", text1)
            # 與既有 variant 解析器相容：40 張、weight/name 正確
            from build_meta import parse_variant_deck_text
            parsed = parse_variant_deck_text(text1)
            self.assertEqual(parsed["total"], 40)
            self.assertAlmostEqual(parsed["weight"], 0.625)
            self.assertIn("evolved", parsed["name"])

    def test_weight_capped(self):
        self.assertEqual(ev.evolved_weight(0.99), 0.99)
        self.assertEqual(ev.evolved_weight(1.5), 1.0)
        self.assertEqual(ev.evolved_weight(0.0), 0.1)
        self.assertEqual(ev.evolved_weight(None), 0.1)

    def test_save_illegal_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                ev.save_evolved_variant(
                    self.deck[:39], self.db, slug="x",
                    archetype_name="X", generation=1, winrate=0.9,
                    eval_games=10, variants_dir=tmp)


class TestLoadMetaPoolAndRun(unittest.TestCase):
    def setUp(self):
        self.db = make_db()

    def test_load_meta_pool_from_json(self):
        pool = make_meta_pool(self.db)
        data = {}
        for arch in pool:
            data.setdefault(str(arch["class_id"]), []).append({
                "name": arch["name"], "prior": arch["prior"],
                "variant_dir": arch["slug"],
                "deck_ids": arch["deck_ids"],
                "variants": arch["variants"]})
        # 一套 deck_ids 未填滿應被略過並警告
        data["1"].append({"name": "未填滿", "deck_ids": []})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "meta_archetypes.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            loaded, warnings = ev.load_meta_pool(self.db, path)
        self.assertEqual(len(loaded), 2)
        self.assertTrue(any("未填滿" in w for w in warnings))
        for arch in loaded:
            self.assertEqual(len(arch["deck_ids"]), 40)
            self.assertEqual(len(arch["variants"]), 1)

    def test_load_meta_pool_missing_file(self):
        loaded, warnings = ev.load_meta_pool(
            self.db, "/nonexistent/meta_archetypes.json")
        self.assertEqual(loaded, [])
        self.assertTrue(warnings)

    def test_run_evolution_end_to_end(self):
        pool = make_meta_pool(self.db)
        logs = []
        with tempfile.TemporaryDirectory() as tmp:
            summary = ev.run_evolution(
                generations=2, population=6, games_per_eval=4,
                log_callback=logs.append, db=self.db, seed=2026,
                meta_pool=pool, variants_dir=tmp,
                min_winrate_to_save=0.0)
            self.assertTrue(summary["ok"], summary["error"])
            self.assertEqual(summary["generations_run"], 2)
            self.assertEqual(len(summary["history"]), 2)
            self.assertTrue(logs)
            self.assertTrue(any("第 0 代" in line for line in logs))
            for slug, best in summary["best"].items():
                self.assertEqual(len(best["deck_ids"]), 40)
                ok, reasons = ev.is_legal_deck(best["deck_ids"],
                                               self.db)
                self.assertTrue(ok, reasons)
                if best["saved_path"]:
                    self.assertTrue(os.path.exists(best["saved_path"]))
                    self.assertIn(tmp, best["saved_path"])
            # 不污染真 variants：寫入只發生在暫存目錄
            written = [os.path.join(root, f)
                       for root, _, files in os.walk(tmp)
                       for f in files]
            for path in written:
                self.assertIn("evolved_", os.path.basename(path))

    def test_run_evolution_empty_pool_fails_honestly(self):
        summary = ev.run_evolution(generations=1, population=4,
                                   games_per_eval=2, db=self.db,
                                   meta_pool=[])
        self.assertFalse(summary["ok"])
        self.assertIsNotNone(summary["error"])

    def test_run_evolution_seed_reproducible(self):
        pool = make_meta_pool(self.db)
        kwargs = dict(generations=2, population=4, games_per_eval=2,
                      db=self.db, seed=77, meta_pool=pool, save=False)
        a = ev.run_evolution(**kwargs)
        b = ev.run_evolution(**kwargs)
        self.assertEqual(
            {s: v["winrate"] for s, v in a["best"].items()},
            {s: v["winrate"] for s, v in b["best"].items()})


if __name__ == "__main__":
    unittest.main(verbosity=2)
