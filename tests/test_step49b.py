"""Step49B 測試：匯入牌組變體自然演進（evolution.run_evolution_from_deck）。

覆蓋：種子母體（原牌組納入菁英 + 1-3 張突變體）、突變/交叉
合法性、slug 推斷（同職業+相似度、推斷不出不亂歸類）、
結果結構、存檔（同 slug 目錄 / user_evolved、不覆蓋、檔頭
明示母體牌組/世代/勝率/局數/演化產物）、無主流池誠實失敗、
should_stop、種子可重現。stub/假 db 比照 test_step43b。
執行：python3 tests/test_step49b.py（在 step49/ 目錄下）
"""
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
    cards["199"] = make_card("199", 1, cost=7, atk=7, hp=7,
                             deck_enabled_num=1)
    cards["198"] = make_card("198", 1, is_token=True)
    cards["197"] = make_card("197", 1, deck_enabled_num=0)
    return types.SimpleNamespace(cards=cards)


def base_deck(db, class_id=1):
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


def novel_deck():
    """與 alpha 代表表幾乎不重疊的職業1新構築（相似度 0.05）。"""
    deck = []
    for cid in ("114", "115", "116", "117"):
        deck += [cid] * 3
    deck += ["199"]
    for i in range(9):
        deck += [f"0{i:02d}"] * 3
    assert len(deck) == 40
    return deck


class TestDiffAndSlug(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.pool = make_meta_pool(self.db)
        self.deck = base_deck(self.db, 1)

    def test_diff_count_and_similarity(self):
        self.assertEqual(ev.deck_diff_count(self.deck, self.deck), 0)
        self.assertEqual(ev.deck_similarity(self.deck, self.deck), 1.0)
        changed = list(self.deck)
        changed[0] = "114"  # 換 1 張
        self.assertEqual(ev.deck_diff_count(self.deck, changed), 1)
        self.assertAlmostEqual(
            ev.deck_similarity(self.deck, changed), 39 / 40)
        detail = ev.deck_diff_detail(self.deck, changed, self.db)
        self.assertEqual(detail["added"][0]["card_id"], "114")
        self.assertEqual(detail["added"][0]["count"], 1)
        self.assertEqual(detail["removed"][0]["count"], 1)

    def test_infer_slug_exact_match_same_class(self):
        info = ev.infer_deck_slug(self.deck, self.db, self.pool)
        self.assertEqual(info["slug"], "alpha_forestcraft")
        self.assertEqual(info["class_id"], 1)
        self.assertEqual(info["similarity"], 1.0)
        info2 = ev.infer_deck_slug(base_deck(self.db, 2), self.db,
                                   self.pool)
        self.assertEqual(info2["slug"], "beta_swordcraft")

    def test_infer_slug_novel_deck_not_misclassified(self):
        info = ev.infer_deck_slug(novel_deck(), self.db, self.pool)
        self.assertIsNone(info["slug"])
        self.assertEqual(info["class_id"], 1)
        self.assertLess(info["similarity"], 0.5)
        self.assertIn("不歸類", info["reason"])

    def test_infer_slug_tie_and_empty_and_neutral(self):
        tied_pool = [
            {"name": "A", "slug": "a_slug", "class_id": 1,
             "deck_ids": self.deck, "variants": []},
            {"name": "B", "slug": "b_slug", "class_id": 1,
             "deck_ids": list(self.deck), "variants": []}]
        info = ev.infer_deck_slug(self.deck, self.db, tied_pool)
        self.assertIsNone(info["slug"])
        self.assertIn("並列", info["reason"])
        info = ev.infer_deck_slug(self.deck, self.db, [])
        self.assertIsNone(info["slug"])
        self.assertIn("主流池為空", info["reason"])
        neutrals = [f"0{i:02d}" for i in range(10)] * 3
        info = ev.infer_deck_slug(neutrals, self.db, self.pool)
        self.assertIsNone(info["slug"])
        self.assertEqual(info["class_id"], 0)


class TestSeedPopulationAndOperators(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.pool = make_meta_pool(self.db)
        self.deck = base_deck(self.db, 1)

    def test_seed_population_original_plus_mutants(self):
        arch = {"slug": "alpha_forestcraft",
                "name": "Alpha Forestcraft", "class_id": 1}
        pop = ev._seed_population_from_deck(
            self.deck, arch, 8, self.db, random.Random(49))
        self.assertEqual(len(pop), 8)
        # 原牌組本身為第一個體（菁英種子），未被突變
        self.assertEqual(pop[0]["deck_ids"], self.deck)
        self.assertTrue(pop[0]["is_original"])
        self.assertEqual(pop[0]["origin"], "匯入原牌組")
        fps = {ev._deck_fingerprint(i["deck_ids"]) for i in pop}
        self.assertEqual(len(fps), 8)  # 彼此不同
        for ind in pop[1:]:
            self.assertFalse(ind["is_original"])
            self.assertEqual(len(ind["deck_ids"]), 40)
            ok, reasons = ev.is_legal_deck(ind["deck_ids"], self.db,
                                           class_id=1)
            self.assertTrue(ok, reasons)
            diff = ev.deck_diff_count(self.deck, ind["deck_ids"])
            self.assertGreaterEqual(diff, 1)
            self.assertLessEqual(diff, 3)  # 突變 1-3 張

    def test_mutate_and_crossover_legality_from_imported(self):
        mate = self.pool[0]["variants"][0]["deck_ids"]  # 同 slug 變體
        for seed in range(30):
            child = ev.mutate_deck(self.deck, self.db, class_id=1,
                                   rng=random.Random(seed),
                                   swaps=random.Random(seed).randint(1, 3))
            self.assertTrue(
                ev.is_legal_deck(child, self.db, class_id=1)[0])
            for cid, qty in Counter(child).items():
                self.assertLessEqual(
                    qty, ev.copy_cap(self.db.cards[cid]))
            crossed = ev.crossover_decks(
                self.deck, mate, self.db, class_id=1,
                rng=random.Random(seed))
            self.assertEqual(len(crossed), 40)
            self.assertTrue(
                ev.is_legal_deck(crossed, self.db, class_id=1)[0])


class TestRunFromDeck(unittest.TestCase):
    def setUp(self):
        self.db = make_db()
        self.pool = make_meta_pool(self.db)
        self.deck = base_deck(self.db, 1)

    def _run(self, tmp, **overrides):
        kwargs = dict(deck_name="Nai 匯入牌組", generations=2,
                      population=6, games_per_eval=4, db=self.db,
                      seed=1, meta_pool=self.pool, variants_dir=tmp,
                      date_str="2026-12-12")
        kwargs.update(overrides)
        deck = kwargs.pop("deck_ids", self.deck)
        return ev.run_evolution_from_deck(deck, **kwargs)

    def test_end_to_end_structure_and_save_no_overwrite(self):
        logs = []
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(tmp, log_callback=logs.append)
            self.assertTrue(result["ok"], result["error"])
            self.assertEqual(result["slug"], "alpha_forestcraft")
            self.assertEqual(result["class_id"], 1)
            self.assertIsNotNone(result["original_winrate"])
            self.assertEqual(result["original"]["deck_ids"], self.deck)
            self.assertFalse(result["original"]["repaired"])
            self.assertEqual(result["generations_run"], 2)
            self.assertEqual(len(result["history"]), 2)
            for entry in result["history"]:
                self.assertIn("best_winrate", entry)
                self.assertIn("original_winrate", entry)
                self.assertIsNotNone(entry["best_winrate"])
            self.assertIn("非實戰勝率", result["note"])
            self.assertTrue(any("第 0 代" in line for line in logs))

            best = result["best_variant"]
            self.assertIsNotNone(best)
            self.assertEqual(len(best["deck_ids"]), 40)
            self.assertTrue(ev.is_legal_deck(
                best["deck_ids"], self.db, class_id=1)[0])
            self.assertEqual(
                best["diff_count"],
                ev.deck_diff_count(self.deck, best["deck_ids"]))
            self.assertGreaterEqual(best["diff_count"], 1)
            # 與原牌組及既有主流表/變體皆不同
            existing = {ev._deck_fingerprint(self.deck)}
            for arch in self.pool:
                existing.add(ev._deck_fingerprint(arch["deck_ids"]))
                existing |= {ev._deck_fingerprint(v["deck_ids"])
                             for v in arch["variants"]}
            self.assertNotIn(ev._deck_fingerprint(best["deck_ids"]),
                             existing)
            # 保留規則：勝率 >= 原牌組或 >= 0.5
            self.assertTrue(best["kept"])
            self.assertTrue(
                best["winrate"] >= result["original_winrate"]
                or best["winrate"] >= 0.5)
            # 存檔：同 slug 目錄、檔頭明示母體/世代/勝率/局數
            path = best["saved_path"]
            self.assertIsNotNone(path)
            self.assertEqual(result["saved_path"], path)
            self.assertEqual(
                os.path.basename(os.path.dirname(path)),
                "alpha_forestcraft")
            with open(path, encoding="utf-8") as f:
                text = f.read()
            self.assertIn("演化產物，非人工牌表", text)
            self.assertIn("# 母體牌組: Nai 匯入牌組", text)
            self.assertIn("# 原牌組勝率:", text)
            self.assertIn(f"# generation: {best['generation']}", text)
            self.assertIn("4 局", text)
            self.assertIn("相對指標非實戰勝率", text)
            from build_meta import parse_variant_deck_text
            parsed = parse_variant_deck_text(text)
            self.assertEqual(parsed["total"], 40)
            self.assertGreaterEqual(parsed["weight"], 0.1)
            self.assertLessEqual(parsed["weight"], 1.0)
            # 同種子重跑不覆蓋：新檔、舊檔內容不變
            again = self._run(tmp)
            self.assertNotEqual(again["saved_path"], path)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), text)

    def test_novel_deck_saves_to_user_evolved_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(tmp, deck_ids=novel_deck(),
                               deck_name="新構築", seed=0)
            self.assertTrue(result["ok"], result["error"])
            self.assertIsNone(result["slug"])
            self.assertTrue(any("user_evolved" in w
                                for w in result["warnings"]))
            best = result["best_variant"]
            self.assertIsNotNone(best)
            self.assertIsNotNone(best["saved_path"])
            self.assertEqual(
                os.path.basename(os.path.dirname(best["saved_path"])),
                "user_evolved")
            with open(best["saved_path"], encoding="utf-8") as f:
                self.assertIn("# 母體牌組: 新構築", f.read())

    def test_save_false_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(tmp, save=False)
            self.assertTrue(result["ok"], result["error"])
            self.assertIsNone(result["saved_path"])
            self.assertEqual(os.listdir(tmp), [])
            if result["best_variant"]:
                self.assertIn("save=False",
                              result["best_variant"]["note"])

    def test_no_meta_pool_fails_honestly(self):
        result = ev.run_evolution_from_deck(
            self.deck, deck_name="X", generations=2, population=4,
            games_per_eval=2, db=self.db, seed=1, meta_pool=[])
        self.assertFalse(result["ok"])
        self.assertIn("build-meta", result["error"])
        self.assertIsNone(result["original_winrate"])
        self.assertIsNone(result["best_variant"])
        self.assertEqual(result["history"], [])
        # 未 build-meta（檔案缺失）同樣明示失敗
        result = ev.run_evolution_from_deck(
            self.deck, generations=1, population=4, games_per_eval=2,
            db=self.db, seed=1,
            archetypes_path="/nonexistent/meta_archetypes.json")
        self.assertFalse(result["ok"])
        self.assertIsNotNone(result["error"])
        self.assertTrue(result["warnings"])

    def test_empty_deck_fails(self):
        result = ev.run_evolution_from_deck(
            [], db=self.db, meta_pool=self.pool)
        self.assertFalse(result["ok"])
        self.assertIn("為空", result["error"])

    def test_illegal_imported_deck_repaired_with_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(tmp, deck_ids=self.deck[:35],
                               generations=1, population=4,
                               games_per_eval=2, save=False)
            self.assertTrue(result["ok"], result["error"])
            self.assertTrue(result["original"]["repaired"])
            self.assertEqual(len(result["original"]["deck_ids"]), 40)
            self.assertTrue(any("repair" in w
                                for w in result["warnings"]))

    def test_should_stop_after_original_evaluated(self):
        result = ev.run_evolution_from_deck(
            self.deck, generations=3, population=6, games_per_eval=2,
            db=self.db, seed=3, meta_pool=self.pool, save=False,
            should_stop=lambda: True)
        self.assertTrue(result["ok"], result["error"])
        self.assertTrue(result["stopped"])
        self.assertEqual(result["generations_run"], 1)
        self.assertIsNotNone(result["original_winrate"])
        self.assertEqual(result["history"][0]["evaluated"], 1)
        self.assertIsNone(result["best_variant"])

    def test_seed_reproducible(self):
        kwargs = dict(generations=2, population=4, games_per_eval=2,
                      db=self.db, seed=77, meta_pool=self.pool,
                      save=False)
        a = ev.run_evolution_from_deck(self.deck, **kwargs)
        b = ev.run_evolution_from_deck(self.deck, **kwargs)
        self.assertEqual(a["original_winrate"], b["original_winrate"])
        self.assertEqual(a["history"], b["history"])
        self.assertEqual(a["best_variant"]["deck_ids"],
                         b["best_variant"]["deck_ids"])
        self.assertEqual(a["best_variant"]["winrate"],
                         b["best_variant"]["winrate"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
