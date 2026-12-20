# -*- coding: utf-8 -*-
"""Step350：A-vs-B 直接對打＋評估快照錨批量刪除保護。

背景（2026-12-18 覆蓋率×2 判讀卡）：灰區必跑 A-vs-B
第三軸，但對照評估只有兩臂各打快照、B 權重不在快照
下拉；快照 006 被批量刪除刪掉（錨不在保護清單）。
Qt 渲染不在此驗（無 PyQt6 環境），驗純函式與接線邏輯：
直接對打只跑 snapshot 一軸（opponent_factories={}）、
sweep discordant、弱套/逐牌組切片、錨不可刪。
"""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))


def _outcomes(results, decks=None):
    return [{"g": g, "game_seed": 1000 + g,
             "model_deck": (decks[g] if decks else g % 14),
             "opp_deck": (g + 1) % 14,
             "model_first": g % 2 == 0, "outcome": r,
             "turns": 9} for g, r in enumerate(results)]


def _write(path, size=2048):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)
    return path


class HeadToHeadStatsTest(unittest.TestCase):
    def test_total_split_sweep(self):
        from parallel_arms import head_to_head_stats
        # 4 對：B雙勝、A雙勝、分勝、含和局
        rows = _outcomes(["win", "win", "lose", "lose",
                          "win", "lose", "draw", "win"])
        stats = head_to_head_stats(
            rows, deck_names=[f"牌組{i}" for i in range(14)])
        self.assertEqual(stats["total"]["wins"], 4)
        self.assertEqual(stats["total"]["losses"], 3)
        self.assertEqual(stats["total"]["draws"], 1)
        self.assertAlmostEqual(
            stats["total"]["winrate"], 4.5 / 8)
        self.assertIsNotNone(stats["total"]["ci_low"])
        self.assertEqual(stats["sweep"]["b_sweep"], 1)
        self.assertEqual(stats["sweep"]["a_sweep"], 1)
        self.assertEqual(stats["sweep"]["split"], 1)
        self.assertEqual(stats["sweep"]["draw_pairs"], 1)
        self.assertEqual(stats["sweep"]["m"], 2)
        self.assertEqual(stats["sweep"]["z"], 0.0)
        # B 先攻局 g 偶：win/lose/win/draw
        self.assertEqual(stats["first"]["games"], 4)
        self.assertEqual(stats["second"]["games"], 4)

    def test_weak_and_per_deck_slice(self):
        from parallel_arms import head_to_head_stats
        names = ["護符主教", "咒術巫師"] + \
            [f"牌組{i}" for i in range(12)]
        rows = _outcomes(
            ["win", "lose", "win", "win"],
            decks=[0, 0, 1, 2])
        stats = head_to_head_stats(
            rows, deck_names=names,
            weak_tokens=["護符", "咒術"])
        self.assertEqual(stats["weak"]["games"], 3)
        self.assertEqual(stats["weak"]["wins"], 2)
        self.assertEqual(
            stats["per_deck"]["護符主教"]["games"], 2)

    def test_weak_no_match_explicit_zero(self):
        from parallel_arms import (
            format_head_to_head, head_to_head_stats)
        stats = head_to_head_stats(
            _outcomes(["win", "lose"]),
            deck_names=["amulet_havencraft"] * 14,
            weak_tokens=["不存在"])
        self.assertEqual(stats["weak"]["games"], 0)
        self.assertIn("未命中", format_head_to_head(stats))


class RunHeadToHeadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.a = _write(os.path.join(
            self.base, "data", "model_backups",
            "021_anchor.pt"))
        self.b = _write(os.path.join(
            self.base, "data_arm_b", "model_backups",
            "021_anchor.pt"))
        _write(os.path.join(
            self.base, "data_arm_b", "parallel_arm.json"),
            size=0)
        with open(os.path.join(
                self.base, "data_arm_b",
                "parallel_arm.json"), "w",
                encoding="utf-8") as f:
            json.dump({"knob_label": "覆蓋率×2",
                       "env": {"SV_SEARCH_DISTILL_MULT": "2.0"},
                       "model_name": "021_anchor.pt",
                       "model_source": self.a}, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolve_and_anchor_paths(self):
        from parallel_arms import (
            resolve_arm_weights, snapshot_anchor_paths)
        a_path, b_path, manifest = resolve_arm_weights(
            self.base, a_weights=self.a)
        self.assertEqual(a_path, self.a)
        self.assertEqual(b_path, self.b)
        anchors = snapshot_anchor_paths(self.base)
        self.assertIn(self.a, anchors)

    def test_run_only_snapshot_axis_and_saves(self):
        import model_progress as mp
        from parallel_arms import run_head_to_head
        captured = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return {"ok": True, "seed": kwargs["seed"],
                    "deck_names": ["護符主教"] * 14,
                    "opponents": {"snapshot": {
                        "outcomes": _outcomes(
                            ["win", "win", "lose", "win"])}}}

        with mock.patch.object(
                mp, "run_model_progress", fake_run):
            result = run_head_to_head(
                base_dir=self.base, games=4,
                a_weights=self.a)
        self.assertTrue(result["ok"], result)
        # 主體 B、對手 A、只跑一軸不陪跑隨機/啟發式
        self.assertEqual(captured["model_path"], self.b)
        self.assertEqual(captured["snapshot_path"], self.a)
        self.assertEqual(captured["opponent_factories"], {})
        self.assertTrue(captured["collect_outcomes"])
        self.assertIn("B 勝率 75.0%", result["text"])
        self.assertTrue(os.path.isfile(os.path.join(
            self.base, "data", "parallel_h2h_last.txt")))
        with open(os.path.join(
                self.base, "data",
                "parallel_eval_outcomes.jsonl"),
                encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["arm"], "B_vs_A")

    def test_same_file_and_missing_refused(self):
        from parallel_arms import run_head_to_head
        same = run_head_to_head(
            base_dir=self.base, a_weights=self.a,
            b_weights=self.a, save=False)
        self.assertFalse(same["ok"])
        missing = run_head_to_head(
            base_dir=self.base,
            a_weights=os.path.join(self.base, "nope.pt"),
            save=False)
        self.assertFalse(missing["ok"])

    def test_per_side_env_card_id_and_identity(self):
        # card_id/identity 逐邊劑量：B 吃 manifest、A 吃
        # 預設，MASKED 兩邊清；舊版 identity=0 拒跑與
        # card_id 未設（B 全遮）皆由逐邊切換取代。
        import model_progress as mp
        from parallel_arms import run_head_to_head
        with open(os.path.join(
                self.base, "data_arm_b",
                "parallel_arm.json"), "w",
                encoding="utf-8") as f:
            json.dump({"env": {"SV_CLASS_IDENTITY": "0",
                               "SV_CARD_ID": "1"},
                       "model_name": "021_anchor.pt"}, f)
        captured = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return {"ok": True, "seed": kwargs["seed"],
                    "deck_names": ["護符主教"] * 14,
                    "opponents": {"snapshot": {
                        "outcomes": _outcomes(
                            ["win", "lose"])}}}

        with mock.patch.object(
                mp, "run_model_progress", fake_run):
            result = run_head_to_head(
                base_dir=self.base, games=2,
                a_weights=self.a, save=False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(captured["model_policy_env"], {
            "SV_CARD_ID": "1", "SV_CARD_ID_MASKED": None,
            "SV_CLASS_IDENTITY": "0"})
        self.assertEqual(captured["snapshot_policy_env"], {
            "SV_CARD_ID": "0", "SV_CARD_ID_MASKED": None,
            "SV_CLASS_IDENTITY": "1"})
        self.assertIn("劑量（逐邊切換）", result["text"])

    def test_wrap_policy_env_sets_and_restores(self):
        from model_progress import wrap_policy_env
        seen = []

        def policy(env, player):
            seen.append((os.environ.get("SV_CARD_ID"),
                         os.environ.get("SV_CARD_ID_MASKED")))
            return 158

        wrapped = wrap_policy_env(policy, {
            "SV_CARD_ID": "1", "SV_CARD_ID_MASKED": None})
        with mock.patch.dict(os.environ, {
                "SV_CARD_ID": "0", "SV_CARD_ID_MASKED": "1"}):
            self.assertEqual(wrapped(None, 0), 158)
            self.assertEqual(seen, [("1", None)])
            self.assertEqual(os.environ["SV_CARD_ID"], "0")
            self.assertEqual(
                os.environ["SV_CARD_ID_MASKED"], "1")

        def boom(env, player):
            raise RuntimeError("x")

        with mock.patch.dict(os.environ, {"SV_CARD_ID": "0"}):
            with self.assertRaises(RuntimeError):
                wrap_policy_env(
                    boom, {"SV_CARD_ID": "1"})(None, 0)
            self.assertEqual(os.environ["SV_CARD_ID"], "0")
        self.assertIs(wrap_policy_env(policy, None), policy)


class SnapshotAnchorProtectTest(unittest.TestCase):
    def test_anchor_not_deletable_with_reason(self):
        from model_registry import (
            delete_model_backups_batch, list_backup_entries,
            select_batch_delete_paths)
        with tempfile.TemporaryDirectory() as base:
            anchor = _write(os.path.join(
                base, "data", "model_backups",
                "021_20261218_2136_pimix.pt"))
            other = _write(os.path.join(
                base, "data", "model_backups",
                "022_20261218_2200.pt"))
            _write(os.path.join(
                base, "data", "sv_eval_model_v2.pt"))
            reasons = {anchor: "雙臂起始錨"}
            entries = list_backup_entries(
                base, protected_reasons=reasons)
            by_name = {e["name"]: e for e in entries}
            entry = by_name[os.path.basename(anchor)]
            self.assertFalse(entry["can_delete"])
            self.assertEqual(entry["reason"], "雙臂起始錨")
            # 全選/保留最新快捷都不勾錨
            for mode in ("all", "keep_latest"):
                picked = select_batch_delete_paths(
                    entries, mode, keep_latest=0)
                self.assertNotIn(anchor, picked)
                self.assertIn(other, picked)
            # 就算硬傳路徑，protected 把關拒刪
            result = delete_model_backups_batch(
                [anchor], base,
                protected_paths=list(reasons))
            self.assertEqual(len(result["deleted"]), 0)
            self.assertEqual(len(result["failed"]), 1)
            self.assertTrue(os.path.isfile(anchor))


class OnlySnapshotAxisTest(unittest.TestCase):
    def test_empty_factories_runs_only_snapshot(self):
        """真 model_progress：opponent_factories={} 只跑
        snapshot 軸（直接對打不陪跑隨機/啟發式 400 局）。"""
        import model_progress as mp
        calls = []

        def fake_matchup(decks, model_policy, factory,
                         games=200, seed=None,
                         progress_callback=None,
                         collect_outcomes=False):
            calls.append(factory)
            return {"games": games, "wins": games,
                    "losses": 0, "draws": 0, "winrate": 1.0,
                    "ci_low": 0.9, "ci_high": 1.0,
                    "draw_rate": 0, "avg_turns": 9,
                    "first": {"winrate": 1.0},
                    "second": {"winrate": 1.0},
                    "outcomes": []}

        with tempfile.TemporaryDirectory() as base:
            paths = {}
            for name in ("a.pt", "b.pt"):
                paths[name] = _write(os.path.join(
                    base, "data", "model_backups", name))
            with mock.patch.object(
                    mp, "run_matchup", fake_matchup):
                record = mp.run_model_progress(
                    base_dir=base, games=4,
                    model_path=paths["b.pt"],
                    snapshot_path=paths["a.pt"],
                    model_policy=lambda e, a: 158,
                    snapshot_policy=lambda e, a: 158,
                    opponent_factories={}, save=False,
                    collect_outcomes=True, decks=[[1, 2]],
                    deck_names=["護符主教"])
        self.assertTrue(record["ok"], record)
        self.assertEqual(list(record["opponents"]),
                         ["snapshot"])
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
