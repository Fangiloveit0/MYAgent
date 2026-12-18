# -*- coding: utf-8 -*-
"""Step343 批量刪除備份（Nai 2026-12-18 要求）。

純函式層：清單（只含 model_backups、使用中保護）、
快捷勾選（全選/全不選/保留最新5）、彙總、逐檔刪除
與失敗回報。Qt 對話框渲染不在此驗（無 PyQt6 環境）。
"""
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))


def _write(path, size=2048, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


class BatchDeleteBackupsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.backup_dir = os.path.join(
            self.base, "data", "model_backups")
        now = time.time()
        # 檔名時間戳新到舊：007 最新 … 001 最舊
        self.paths = []
        for i in range(1, 8):
            stamp = time.strftime(
                "%Y%m%d_%H%M%S",
                time.localtime(now - (8 - i) * 3600))
            self.paths.append(_write(
                os.path.join(self.backup_dir,
                             f"model_{i:03d}_{stamp}.pt"),
                size=1024 * i))
        self.current = _write(os.path.join(
            self.base, "data", "sv_eval_model_v2.pt"))
        self.legacy = _write(os.path.join(
            self.base, "data",
            "sv_eval_model_v2.bak-20261201-000000.pt"))
        from model_registry import list_backup_entries
        self.entries = list_backup_entries(self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_only_model_backups_new_to_old(self):
        names = [e["name"] for e in self.entries]
        self.assertEqual(len(names), 7)
        self.assertTrue(names[0].startswith("model_007"))
        self.assertTrue(names[-1].startswith("model_001"))
        self.assertNotIn(os.path.basename(self.current), names)
        self.assertNotIn(os.path.basename(self.legacy), names)
        for e in self.entries:
            self.assertTrue(e["can_delete"])
            self.assertFalse(e["in_use"])
            self.assertTrue(e["size_label"])
            self.assertTrue(e["mtime"])

    def test_empty_backup_dir(self):
        with tempfile.TemporaryDirectory() as empty:
            from model_registry import list_backup_entries
            self.assertEqual(list_backup_entries(empty), [])

    def test_in_use_protected(self):
        from model_registry import (
            delete_model_backups_batch, list_backup_entries,
            select_batch_delete_paths)
        selected = self.paths[-1]  # 最新一份使用中
        entries = list_backup_entries(
            self.base, protected_paths=[selected])
        top = entries[0]
        self.assertTrue(top["in_use"])
        self.assertFalse(top["can_delete"])
        self.assertEqual(top["reason"], "使用中")
        picked = select_batch_delete_paths(entries, "all")
        self.assertNotIn(selected, picked)
        result = delete_model_backups_batch(
            [selected], self.base, protected_paths=[selected])
        self.assertEqual(len(result["deleted"]), 0)
        self.assertEqual(len(result["failed"]), 1)
        self.assertTrue(os.path.isfile(selected))

    def test_shortcuts_all_none_keep_latest(self):
        from model_registry import select_batch_delete_paths
        all_picked = select_batch_delete_paths(
            self.entries, "all")
        self.assertEqual(len(all_picked), 7)
        self.assertEqual(
            select_batch_delete_paths(self.entries, "none"),
            set())
        keep5 = select_batch_delete_paths(
            self.entries, "keep_latest", keep_latest=5)
        # 保留最新 5（003-007），勾最舊 2（001、002）
        self.assertEqual(
            {os.path.basename(p)[:9] for p in keep5},
            {"model_001", "model_002"})
        # 保留數 >= 總數：不勾任何
        self.assertEqual(
            select_batch_delete_paths(
                self.entries, "keep_latest", keep_latest=99),
            set())
        # 未知 mode 不誤刪
        self.assertEqual(
            select_batch_delete_paths(self.entries, "bogus"),
            set())

    def test_keep_latest_counts_in_use_in_quota(self):
        from model_registry import (
            list_backup_entries, select_batch_delete_paths)
        entries = list_backup_entries(
            self.base, protected_paths=[self.paths[-1]])
        picked = select_batch_delete_paths(
            entries, "keep_latest", keep_latest=5)
        self.assertEqual(
            {os.path.basename(p)[:9] for p in picked},
            {"model_001", "model_002"})

    def test_summarize_counts_only_deletable_selected(self):
        from model_registry import summarize_batch_delete
        picked = [self.paths[0], self.paths[1],
                  self.current, "/nonexistent/x.pt"]
        summary = summarize_batch_delete(self.entries, picked)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["total_bytes"], 1024 + 2048)
        self.assertEqual(len(summary["names"]), 2)
        self.assertTrue(summary["size_label"])

    def test_batch_delete_success_and_dedupe(self):
        from model_registry import delete_model_backups_batch
        targets = [self.paths[0], self.paths[1], self.paths[0]]
        result = delete_model_backups_batch(targets, self.base)
        self.assertEqual(len(result["deleted"]), 2)
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["freed_bytes"], 1024 + 2048)
        self.assertFalse(os.path.exists(self.paths[0]))
        self.assertFalse(os.path.exists(self.paths[1]))
        self.assertTrue(os.path.exists(self.paths[2]))
        # 現役與 legacy 不在批量範圍、未被動
        self.assertTrue(os.path.exists(self.current))
        self.assertTrue(os.path.exists(self.legacy))

    def test_batch_delete_partial_failure_reported(self):
        from model_registry import delete_model_backups_batch
        missing = os.path.join(self.backup_dir, "gone.pt")
        with mock.patch("model_registry.os.remove",
                        side_effect=OSError("locked")):
            result = delete_model_backups_batch(
                [self.paths[0]], self.base)
        self.assertEqual(len(result["deleted"]), 0)
        self.assertEqual(len(result["failed"]), 1)
        self.assertIn("locked", result["failed"][0]["error"])
        self.assertTrue(os.path.exists(self.paths[0]))
        # 不存在檔 + 正常檔：失敗明示、正常照刪
        result = delete_model_backups_batch(
            [missing, self.paths[1]], self.base)
        self.assertEqual(len(result["deleted"]), 1)
        self.assertEqual(len(result["failed"]), 1)
        self.assertEqual(result["failed"][0]["name"], "gone.pt")
        self.assertFalse(os.path.exists(self.paths[1]))

    def test_current_weights_never_deleted(self):
        from model_registry import delete_model_backups_batch
        result = delete_model_backups_batch(
            [self.current], self.base)
        self.assertEqual(len(result["deleted"]), 0)
        self.assertEqual(len(result["failed"]), 1)
        self.assertTrue(os.path.exists(self.current))


if __name__ == "__main__":
    unittest.main()
