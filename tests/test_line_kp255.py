# -*- coding: utf-8 -*-
"""線KP255：第5頁模型下拉選單（主體/對手可選任一舊模型）。

後端 list_model_choices 列現役+全部備份（名稱/時間/大小）、
run_model_progress 指定 model_path/snapshot_path（預設現役 vs
最新備份、"" 不比快照、缺檔明示）；UI 轉接傳路徑、表格列
顯示快照檔名。無 torch 以假 policy 驗證。
"""
import os
import random
import sys
import tempfile
import time
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)

import model_progress as mp  # noqa: E402


def _write(path, data, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _make_models(tmp):
    """現役 + 兩備份（舊/新），回 (current, old, new)。"""
    now = time.time()
    current = _write(os.path.join(
        tmp, "data", "sv_eval_model_v2.pt"), b"current-weights")
    backups = os.path.join(tmp, "data", "model_backups")
    old = _write(os.path.join(
        backups, "舊牌效1_20261210_100000.pt"),
        b"old-weights", now - 86400)
    new = _write(os.path.join(
        backups, "基準快照_20261215_170000.pt"),
        b"newer-weights!", now - 3600)
    return current, old, new


def _decks(n=2):
    import invariant_audit as ia
    named = ia.load_synthetic_decks()[:n]
    return [d[1] for d in named], [d[0] for d in named]


def _factories():
    from evolution import make_heuristic_greedy_policy
    from train_eval import make_random_policy
    heuristic = make_heuristic_greedy_policy()
    return {
        "random": lambda s: make_random_policy(
            random.Random(s ^ 0x5EED)),
        "heuristic": lambda s: heuristic,
    }


class TestListChoices(unittest.TestCase):
    def test_current_first_backups_new_to_old_with_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            current, old, new = _make_models(tmp)
            choices = mp.list_model_choices(tmp)
            self.assertEqual([c["path"] for c in choices],
                             [current, new, old])
            self.assertTrue(choices[0]["is_current"])
            self.assertFalse(choices[1]["is_current"])
            for choice in choices:
                # label 含名稱/時間/大小，選單可辨識
                self.assertIn("20", choice["label"])
                self.assertTrue(
                    "MB" in choice["label"]
                    or "KB" in choice["label"]
                    or " B" in choice["label"], choice["label"])
                self.assertIsNotNone(choice["mtime_str"])
                self.assertGreater(choice["size_bytes"], 0)
            self.assertIn("基準快照", choices[1]["label"])
            self.assertIn("舊牌效1", choices[2]["label"])

    def test_no_models_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(mp.list_model_choices(tmp), [])
            self.assertIsNone(mp.find_snapshot(tmp))


class TestFindSnapshot(unittest.TestCase):
    def test_default_latest_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            _current, _old, new = _make_models(tmp)
            snap = mp.find_snapshot(tmp)
            self.assertEqual(snap["path"], new)
            self.assertIn("基準快照", snap["label"])
            self.assertIsNotNone(snap["fingerprint"])

    def test_specified_old_and_none_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _current, old, _new = _make_models(tmp)
            self.assertEqual(
                mp.find_snapshot(tmp, snapshot_path=old)["path"],
                old)
            self.assertIsNone(mp.find_snapshot(tmp, snapshot_path=""))
            self.assertIsNone(mp.find_snapshot(
                tmp, snapshot_path=os.path.join(tmp, "nope.pt")))

    def test_default_excludes_subject(self):
        with tempfile.TemporaryDirectory() as tmp:
            _current, old, new = _make_models(tmp)
            snap = mp.find_snapshot(tmp, exclude_path=new)
            self.assertEqual(snap["path"], old)


class TestRunWithSpecifiedModels(unittest.TestCase):
    def _run(self, tmp, **kwargs):
        from evolution import make_heuristic_greedy_policy
        decks, names = _decks(2)
        return mp.run_model_progress(
            base_dir=tmp, games=10, decks=decks, deck_names=names,
            model_policy=make_heuristic_greedy_policy(),
            opponent_factories=_factories(),
            snapshot_policy=make_heuristic_greedy_policy(),
            **kwargs)

    def test_subject_and_opponent_specified(self):
        with tempfile.TemporaryDirectory() as tmp:
            _current, old, new = _make_models(tmp)
            rec = self._run(tmp, model_path=old, snapshot_path=new)
            self.assertTrue(rec["ok"], rec)
            self.assertEqual(rec["model"]["path"], old)
            self.assertIn("舊牌效1", rec["model"]["label"])
            self.assertFalse(rec["model"]["is_current"])
            self.assertEqual(rec["snapshot"]["path"], new)
            self.assertIn("snapshot", rec["opponents"])
            text = mp.format_progress_record(rec)
            self.assertIn("被評估模型：", text)
            self.assertIn("對手快照模型：", text)
            self.assertIn("基準快照", text)

    def test_default_current_vs_latest_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            current, _old, new = _make_models(tmp)
            rec = self._run(tmp)
            self.assertTrue(rec["ok"], rec)
            self.assertEqual(rec["model"]["path"], current)
            self.assertTrue(rec["model"]["is_current"])
            self.assertEqual(rec["snapshot"]["path"], new)

    def test_no_snapshot_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_models(tmp)
            from evolution import make_heuristic_greedy_policy
            decks, names = _decks(2)
            rec = mp.run_model_progress(
                base_dir=tmp, games=10, decks=decks,
                deck_names=names,
                model_policy=make_heuristic_greedy_policy(),
                opponent_factories=_factories(),
                snapshot_path="")
            self.assertTrue(rec["ok"], rec)
            self.assertNotIn("snapshot", rec["opponents"])
            self.assertIsNone(rec["snapshot"])
            self.assertTrue(any("不比快照" in n
                                for n in rec["notes"]))

    def test_missing_specified_model_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_models(tmp)
            rec = self._run(
                tmp, model_path=os.path.join(tmp, "gone.pt"))
            self.assertFalse(rec["ok"])
            self.assertIn("被評估模型不存在", rec["error"])
            rec = self._run(
                tmp, snapshot_path=os.path.join(tmp, "gone.pt"))
            self.assertFalse(rec["ok"])
            self.assertIn("對手快照模型不存在", rec["error"])


class TestUIAdapter(unittest.TestCase):
    def test_paths_passed_through(self):
        import control_panel as cp
        seen = {}

        def runner(base_dir=None, games=None,
                   progress_callback=None, **kwargs):
            seen.update(kwargs)
            return {"ok": True}

        cp.run_model_progress_for_ui(
            games=100, runner=runner,
            model_path="/x/old.pt", snapshot_path="")
        self.assertEqual(seen["model_path"], "/x/old.pt")
        self.assertEqual(seen["snapshot_path"], "")
        # 未指定不傳（舊 runner 簽名相容）
        seen.clear()
        cp.run_model_progress_for_ui(games=100, runner=runner)
        self.assertEqual(seen, {})

    def test_choices_adapter_and_table_label(self):
        import control_panel as cp
        with tempfile.TemporaryDirectory() as tmp:
            _make_models(tmp)
            choices = cp.load_model_progress_model_choices(tmp)
            self.assertEqual(len(choices), 3)
            self.assertTrue(choices[0]["is_current"])
        rows = cp.model_progress_table_rows({
            "ok": True,
            "snapshot": {"label": "備份 基準快照_20261215.pt"
                                  "（2026-12-15 17:00 · 2.2 MB）"},
            "opponents": {"snapshot": {
                "wins": 5, "losses": 5, "draws": 0,
                "winrate": 0.5, "ci_low": 0.4, "ci_high": 0.6,
                "draw_rate": 0.0, "avg_turns": 10,
                "first": {"winrate": 0.5},
                "second": {"winrate": 0.5}}}})
        self.assertEqual(rows[0][0], "快照：基準快照_20261215.pt")


if __name__ == "__main__":
    unittest.main()
