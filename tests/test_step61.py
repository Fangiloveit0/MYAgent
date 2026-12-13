"""Step61 測試：現場推演展示（預設不錄製、UI 一鍵推演）。

覆蓋：run_round/run_sandbox 預設 record_replays=False 不產生
回放資料、開啟才錄製、run_showcase_game 即時推演一局
（不改 CR/名單、預設不存檔、save=True 才存、無沙盒狀態
以主流池臨時挑選、主流池不足明示失敗）、control_panel
後端包裝與 UI 按鈕/開關接線（原始碼檢查 + 後端呼叫）。
執行：python3 tests/test_step61.py（在 step61/ 目錄下）
"""
import copy
import inspect
import os
import random
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)


def _install_dependency_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")
    pil.Image.Image = type("Image", (), {})
    sys.modules.setdefault("PIL", pil)
    sys.modules.setdefault("PIL.Image", pil.Image)


_install_dependency_stubs()

import ladder_sandbox as ls  # noqa: E402
import sandbox_replay as sr  # noqa: E402


def make_db_and_pool():
    cards = {}
    for cls in range(0, 8):
        for i in range(60):
            cid = f"{cls}{i:04d}"
            cards[cid] = {"id": cid, "name": f"卡{cls}-{i}",
                          "cost": 1 + i % 5, "class_id": cls,
                          "type": 1, "atk": 2, "hp": 2,
                          "keywords": [],
                          # Step116：假卡明示輪替合法
                          "is_include_rotation": True}
    db = types.SimpleNamespace(cards=cards)

    def deck(cls, offset):
        ids = []
        for i in range(14):
            ids += [f"{cls}{(offset + i) % 60:04d}"] * 3
        return ids[:40]

    pool = []
    for cls in range(1, 8):
        for variant in range(2):
            pool.append({
                "name": f"職業{cls}構築{variant}",
                "class_id": cls, "deck_ids": deck(cls, variant * 7),
                "weight": 1.0, "origin": "representative",
                "archetype": f"arch{cls}", "slug": f"slug{cls}"})
    return db, pool


class TestDefaultNoRecording(unittest.TestCase):
    def test_defaults_are_off(self):
        self.assertFalse(inspect.signature(
            ls.run_round).parameters["record_replays"].default)
        self.assertFalse(inspect.signature(
            ls.run_sandbox).parameters["record_replays"].default)

    def test_run_round_default_produces_no_replay_data(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            summary = ls.run_round(
                state, db, meta_pool=pool, games_per_agent=2,
                agents_per_class=2, rng=random.Random(2),
                play_fn=lambda a, b, f, s: (1, {"steps": [{}]}),
                base_dir=tmp)
            self.assertEqual(summary["replays_recorded"], 0)
            self.assertEqual(summary["replays"], [])
            self.assertEqual(sr.load_replays(tmp), [])
            self.assertFalse(os.path.exists(sr.replay_path(tmp)))

    def test_run_sandbox_default_no_replay_file(self):
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_sandbox(
                db=db, meta_pool=pool, hours=None, max_rounds=1,
                games_per_agent=2, agents_per_class=2,
                base_dir=tmp, seed=5)
            self.assertTrue(result["ok"])
            self.assertEqual(result["replays_recorded"], 0)
            self.assertFalse(os.path.exists(sr.replay_path(tmp)))


class TestShowcaseGame(unittest.TestCase):
    def test_showcase_live_no_mutation_no_save(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        state["agents"][0]["cr"] = 1500.0
        before = copy.deepcopy(state)
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_showcase_game(
                db=db, state=state, base_dir=tmp, seed=7)
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["replay"]["steps"])
            self.assertGreater(result["steps"], 0)
            self.assertIn("現場推演一局", result["text"])
            self.assertIn("未寫入回放檔", result["text"])
            self.assertIsNone(result["saved_path"])
            self.assertFalse(os.path.exists(sr.replay_path(tmp)))
            text = sr.format_replay_step(result["replay"], 0)
            self.assertIn("血量", text)
        self.assertEqual(state, before)  # CR/名單/統計不變

    def test_showcase_save_opt_in(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_showcase_game(
                db=db, state=state, base_dir=tmp, seed=7,
                save=True)
            self.assertTrue(result["ok"])
            self.assertTrue(os.path.exists(result["saved_path"]))
            self.assertEqual(len(sr.load_replays(tmp)), 1)

    def test_showcase_without_state_uses_meta_pool(self):
        db, pool = make_db_and_pool()
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_showcase_game(
                db=db, meta_pool=pool, base_dir=tmp, seed=3)
            self.assertTrue(result["ok"], result)
            # 不寫沙盒狀態檔
            self.assertFalse(os.path.exists(ls.state_path(tmp)))

    def test_showcase_insufficient_pool_honest_failure(self):
        db, _pool = make_db_and_pool()
        result = ls.run_showcase_game(db=db, meta_pool=[], seed=1)
        self.assertFalse(result["ok"])
        self.assertIsNone(result["replay"])
        self.assertIn("現場推演未完成", result["text"])


class TestControlPanelWiring(unittest.TestCase):
    def test_backend_wrapper_and_ui_source(self):
        import control_panel as cp
        self.assertFalse(inspect.signature(
            cp.start_ladder_sandbox).parameters[
                "record_replays"].default)
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            ls.save_state(state, tmp)
            manager = types.SimpleNamespace(db=db)
            result = cp.run_sandbox_showcase(
                manager=manager, base_dir=tmp, seed=9)
            self.assertTrue(result["ok"], result)
            self.assertFalse(os.path.exists(sr.replay_path(tmp)))
        source = open(os.path.join(
            SRC, "control_panel.py"), encoding="utf-8").read()
        self.assertIn("現場推演一局（展示訓練成果）", source)
        self.assertIn("推演中記錄精選回放（預設關）", source)
        self.assertIn("sandbox_showcase_done", source)
        self.assertIn("_on_sandbox_showcase", source)
        main_source = open(os.path.join(
            SRC, "main.py"), encoding="utf-8").read()
        self.assertIn("--sandbox-record-replays", main_source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
