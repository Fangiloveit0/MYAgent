"""Step78 測試：沙盒與針對性訓練共用同一模型。

覆蓋：policy mode 解析、批次推論多局 lockstep 與訓練
樣本、buffer 上限/schema、沙盒預設模型策略與無權重
降級明示、沙盒高 CR 對手條目、訓練後 CR 壓縮同步
（指紋相同不重複）、針對性訓練閉環接線、reset 封存
buffer、CLI/UI/spec 接線。
執行：python3 tests/test_step78.py（在 step78/ 目錄下）
"""
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

for _name in ("cv2", "httpx", "imagehash", "keyboard",
              "rapidocr_onnxruntime"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

import ladder_sandbox as ls  # noqa: E402
import shared_model as sm  # noqa: E402


def make_db_and_pool():
    cards = {}
    for cls in range(0, 8):
        for i in range(60):
            cid = f"{cls}{i:04d}"
            cards[cid] = {"name": f"卡{cls}-{i}", "cost": 1 + i % 3,
                          "class_id": cls, "type": 1,
                          "atk": 3, "hp": 3,
                          # Step116：假卡明示輪替合法
                          "is_include_rotation": True}
    def card_to_feature_vector(card):
        vec = np.zeros(16, dtype=np.float32)
        vec[0] = float(card.get("cost") or 0) / 10.0
        vec[1] = float(card.get("atk") or 0) / 12.0
        vec[2] = float(card.get("hp") or 0) / 12.0
        vec[3] = 1.0
        return vec

    db = types.SimpleNamespace(
        cards=cards,
        card_to_feature_vector=card_to_feature_vector)

    def deck(cls, offset):
        ids = []
        for i in range(14):
            ids += [f"{cls}{(offset + i) % 60:04d}"] * 3
        return ids[:40]

    pool = [{"name": f"主流{cls}", "slug": f"arch{cls}",
             "class_id": cls, "prior": 0.5,
             "deck_ids": deck(cls, cls), "variants": []}
            for cls in range(1, 8)]
    return db, pool


def fake_evaluator(states):
    """偏好低編號動作（打牌/攻擊優先於結束回合）。"""
    logits = np.tile(
        np.linspace(10.0, -10.0, 160, dtype=np.float64),
        (len(states), 1))
    logits[:, 158] = -20.0
    return logits, np.zeros(len(states))


class TestSharedModelCore(unittest.TestCase):
    def test_parse_policy_mode(self):
        self.assertEqual(sm.parse_policy_mode(None), "model")
        self.assertEqual(sm.parse_policy_mode("Heuristic"),
                         "heuristic")
        with self.assertRaises(ValueError):
            sm.parse_policy_mode("random")

    def test_batch_size_mapping(self):
        self.assertEqual(sm.model_batch_size_for_workers(1), 8)
        self.assertEqual(sm.model_batch_size_for_workers(8), 64)
        self.assertEqual(
            sm.model_batch_size_for_workers(8, batch_size=999), 128)

    def test_batched_games_and_samples(self):
        db, pool = make_db_and_pool()
        matches = [{
            "deck_ids_a": pool[i]["deck_ids"],
            "deck_ids_b": pool[i + 1]["deck_ids"],
            "a_is_first": i % 2 == 0, "seed": 100 + i,
            "player_names": ["A", "B"]} for i in range(4)]
        out = sm.play_model_games_batched(
            matches, db.cards, db, fake_evaluator, batch_size=2,
            collect_training=True,
            record_flags=[True, False, False, False])
        self.assertEqual(len(out["results"]), 4)
        self.assertTrue(all(r[0] in (1, 0, -1)
                            for r in out["results"]))
        self.assertIsNotNone(out["results"][0][1])
        self.assertGreater(out["avg_batch_size"], 1.0)
        self.assertEqual(out["max_batch_size"], 2)
        self.assertTrue(out["samples"])
        state, pi, target = out["samples"][0]
        self.assertEqual(state[0].shape, (32,))
        self.assertEqual(state[1].shape, (9, 24))
        self.assertEqual(state[2].shape, (5, 24))
        self.assertEqual(pi.shape, (160,))
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertGreaterEqual(target, -1.0)
        self.assertLessEqual(target, 1.0)

    def test_buffer_roundtrip_cap_and_schema(self):
        samples = []
        for i in range(10):
            state = (np.zeros(32), np.zeros((9, 24)),
                     np.zeros((5, 24)), np.zeros((5, 24)))
            pi = np.zeros(160, dtype=np.float32)
            pi[158] = 1.0
            samples.append((state, pi, 0.5))
        with tempfile.TemporaryDirectory() as tmp:
            info = sm.append_training_samples(
                samples, base_dir=tmp, max_samples=6,
                metadata={"model_fingerprint": "abc"})
            self.assertTrue(info["ok"])
            self.assertEqual(info["total"], 6)
            loaded, load_info = sm.load_training_samples(
                base_dir=tmp, limit=4, rng=random.Random(1))
            self.assertEqual(load_info["available"], 6)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[0][0][1].shape, (9, 24))
            # schema 不符不載入（舊規則樣本不污染）
            path = sm.buffer_path(tmp)
            arrays = {k: np.zeros((1,) + shape)
                      for k, shape in (
                          ("g", (32,)), ("hand", (9, 24)),
                          ("my_b", (5, 24)), ("opp_b", (5, 24)),
                          ("pi", (160,)))}
            arrays["target"] = np.zeros(1)
            np.savez_compressed(
                path, meta=np.asarray('{"schema": 999}'), **arrays)
            loaded2, _ = sm.load_training_samples(base_dir=tmp)
            self.assertEqual(loaded2, [])


class TestSandboxSharedModel(unittest.TestCase):
    def test_run_round_model_policy_collects_buffer(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=1,
            rng=random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            summary = ls.run_round(
                state, db, meta_pool=pool, agents_per_class=1,
                games_per_agent=2, rng=random.Random(2),
                evaluator=fake_evaluator, base_dir=tmp,
                workers=2, training_samples_per_round=50)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["policy_mode_effective"],
                             "model")
            self.assertEqual(summary["parallel_mode"],
                             "model_batch")
            self.assertGreater(summary["avg_batch_size"], 1.0)
            self.assertGreater(
                summary["training_samples_collected"], 0)
            self.assertEqual(summary["training_samples_stored"],
                             50)
            self.assertTrue(os.path.exists(sm.buffer_path(tmp)))
            self.assertEqual(
                state["shared_model"]["fingerprint"], "injected")
            ls.save_state(state, tmp)
            reloaded = ls.load_state(tmp)
            self.assertEqual(
                reloaded["shared_model"]["fingerprint"],
                "injected")

    def test_run_round_no_weights_fallback_explicit(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=1,
            rng=random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            logs = []
            summary = ls.run_round(
                state, db, meta_pool=pool, agents_per_class=1,
                games_per_agent=1, rng=random.Random(2),
                base_dir=tmp, workers=1,
                log_callback=logs.append)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["policy_mode_requested"],
                             "model")
            self.assertEqual(summary["policy_mode_effective"],
                             "heuristic")
            self.assertIn("權重", summary["model_fallback"])
            self.assertEqual(
                summary["training_samples_stored"], 0)
            self.assertTrue(any("降級" in line for line in logs))

    def test_sandbox_opponent_entries_champions_first(self):
        state = {"agents": [
            {"id": f"a{cls}", "name": f"冠軍{cls}",
             "class_id": cls, "cr": 1900 - cls,
             "deck_ids": [f"{cls}0000"] * 40,
             "archetype": "x", "slug": "x",
             "fingerprint": f"fp{cls}"}
            for cls in range(1, 8)] + [
            {"id": "extra", "name": "高分", "class_id": 1,
             "cr": 1950, "deck_ids": ["10001"] * 40,
             "archetype": "x", "slug": "x",
             "fingerprint": "fpx"}]}
        entries = sm.sandbox_opponent_entries(state, limit=7)
        self.assertEqual(len(entries), 7)
        self.assertEqual({e["class_id"] for e in entries},
                         set(range(1, 8)))

    def test_sync_compresses_once_per_fingerprint(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=1,
            rng=random.Random(1))
        state["agents"][0]["cr"] = 1900.0
        state["agents"][1]["cr"] = 1100.0
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            with open(os.path.join(
                    tmp, "data", "sv_eval_model_v2.pt"),
                    "wb") as fh:
                fh.write(b"weights-v1")
            ls.save_state(state, tmp)
            info = sm.sync_sandbox_after_training(base_dir=tmp)
            self.assertTrue(info["synced"])
            reloaded = ls.load_state(tmp)
            crs = {a["id"]: a["cr"] for a in reloaded["agents"]}
            self.assertEqual(crs[state["agents"][0]["id"]],
                             1700.0)
            self.assertEqual(crs[state["agents"][1]["id"]],
                             1300.0)
            info2 = sm.sync_sandbox_after_training(base_dir=tmp)
            self.assertFalse(info2["synced"])
            reloaded2 = ls.load_state(tmp)
            self.assertEqual(
                {a["id"]: a["cr"] for a in reloaded2["agents"]},
                crs)


class TestTargetedFeedback(unittest.TestCase):
    def test_targeted_loop_wiring(self):
        import targeted_training as tt
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=1,
            rng=random.Random(1))
        main_ids = pool[0]["deck_ids"]
        captured = {}
        original = tt.opponent_entries
        tt.opponent_entries = lambda db_, path=None: (
            [{"name": "主流對手", "archetype": "x", "slug": "x",
              "deck_ids": pool[1]["deck_ids"], "weight": 1.0}], [])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ls.save_state(state, tmp)

                def evaluate_fn(main, db_, entries):
                    return {"winrate": 0.5, "games": len(entries),
                            "wins": 0, "losses": 0, "draws": 0,
                            "per_opponent": {
                                e["name"]: {
                                    "name": e["name"],
                                    "archetype": e["archetype"],
                                    "games": 1, "wins": 0,
                                    "losses": 1, "draws": 0,
                                    "winrate": 0.0}
                                for e in entries},
                            "warnings": []}

                def train_fn(main, name, episodes, progress,
                             extra_opponent_decks=None,
                             sandbox_replay_buffer=None,
                             sandbox_buffer_base_dir=None):
                    captured["extra"] = extra_opponent_decks
                    captured["buffer"] = sandbox_replay_buffer
                    captured["base"] = sandbox_buffer_base_dir
                    return {"ok": True,
                            "sandbox_feedback": {
                                "loaded": 12, "used_draws": 34,
                                "extra_opponents": [
                                    e["name"] for e in
                                    extra_opponent_decks]}}

                result = tt.run_targeted_training(
                    main_ids, main_name="主方", db=db,
                    episodes=10, base_dir=tmp,
                    evaluate_fn=evaluate_fn, train_fn=train_fn)
        finally:
            tt.opponent_entries = original
        self.assertTrue(result["ok"], result.get("error"))
        self.assertTrue(captured["extra"])
        self.assertTrue(all(
            e["name"].startswith("沙盒/")
            for e in captured["extra"]))
        self.assertTrue(captured["buffer"])
        self.assertEqual(result["sandbox_feedback"]["loaded"], 12)
        self.assertIsNotNone(result["sandbox_sync"])
        text = tt.format_targeted_result(result)
        self.assertIn("沙盒相輔相成", text)


class TestWiring(unittest.TestCase):
    def test_reset_archives_buffer(self):
        import reset_model_state as reset_mod
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            buffer = sm.buffer_path(tmp)
            with open(buffer, "wb") as fh:
                fh.write(b"old-samples")
            result = reset_mod.reset_model_state(
                base_dir=tmp, stamp="20261213-090000")
            self.assertFalse(os.path.exists(buffer))
            backups = result.get("backups") or {}
            self.assertTrue(any(
                "sandbox_training_buffer" in str(v)
                for v in backups.values()))

    def test_cli_ui_spec_wiring(self):
        def read(rel):
            with open(os.path.join(ROOT, rel),
                      encoding="utf-8") as fh:
                return fh.read()
        main_src = read("sv_ai_v2/main.py")
        self.assertIn("--sandbox-policy", main_src)
        self.assertIn("--sandbox-batch-size", main_src)
        self.assertIn("--no-sandbox-feedback", main_src)
        self.assertIn("policy_mode=args.sandbox_policy", main_src)
        panel_src = read("sv_ai_v2/control_panel.py")
        self.assertIn("sandbox_policy_widget", panel_src)
        self.assertIn("沙盒相輔相成", panel_src)
        self.assertIn("同時打牌 worker", panel_src)
        spec_src = read("sv_ai_v2/sv_ai_v2.spec")
        self.assertIn('"shared_model"', spec_src)
        brain_src = read("sv_ai_v2/module_4_brain.py")
        self.assertIn("sandbox_replay_buffer", brain_src)
        self.assertIn("extra_opponent_decks", brain_src)


if __name__ == "__main__":
    unittest.main()
