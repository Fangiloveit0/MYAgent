# -*- coding: utf-8 -*-
"""線CQ255：模型備份清單排序/顯示資訊。

舊備份 mtime 為 copy2 保留的來源時間，依 mtime 排序會把
新備份排到最舊；改以檔名內嵌時間戳排序，label 附日期/大小。
"""
import os
import sys
import tempfile
import time
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import model_registry as mr  # noqa: E402


def _write(path, data=b"x" * 2048, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _epoch(y, mo, d, h=0, mi=0, s=0):
    return time.mktime((y, mo, d, h, mi, s, 0, 0, -1))


class TestModelListSorting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.cur = _write(os.path.join(
            self.base, "data", "sv_eval_model_v2.pt"),
            mtime=_epoch(2020, 1, 1))
        self.bdir = os.path.join(self.base, "data",
                                 "model_backups")

    def tearDown(self):
        self.tmp.cleanup()

    def _names(self):
        return [os.path.basename(o["path"])
                for o in mr.list_model_options(self.base)]

    def test_new_backup_not_sorted_last_by_source_mtime(self):
        # 舊備份 mtime 被碰新、新備份來源 mtime 為 2020：
        # 原依 mtime 排序新備份墊底，修正後依檔名時間戳在前
        _write(os.path.join(self.bdir, "aaa_20200101_000000.pt"),
               mtime=time.time())
        new = mr.backup_current_model(
            self.base, now=_epoch(2026, 12, 15, 11, 0, 0),
            custom_name="newest")
        self.assertEqual(self._names()[1],
                         os.path.basename(new))
        # 新備份 mtime 記備份時間，非來源 2020
        self.assertAlmostEqual(
            os.path.getmtime(new), _epoch(2026, 12, 15, 11),
            delta=1)

    def test_same_second_seq_and_deterministic_ties(self):
        t = _epoch(2026, 1, 1)
        for name in ("b_20260101_000000.pt",
                     "a_20260101_000000.pt",
                     "a_20260101_000000_2.pt",
                     "a_20260101_000000_10.pt"):
            _write(os.path.join(self.bdir, name), mtime=t)
        self.assertEqual(self._names()[1:], [
            "a_20260101_000000_10.pt",
            "a_20260101_000000_2.pt",
            "a_20260101_000000.pt",
            "b_20260101_000000.pt"])

    def test_legacy_bak_and_untimestamped(self):
        _write(os.path.join(
            self.base, "data",
            "sv_eval_model_v2.bak-20261213-075341.pt"),
            mtime=_epoch(2020, 1, 1))
        _write(os.path.join(self.bdir, "manual.pt"),
               mtime=_epoch(2026, 12, 14))
        _write(os.path.join(self.bdir, "bad_20261340_999999.pt"),
               mtime=_epoch(2026, 12, 1))
        self.assertEqual(self._names()[1:], [
            "manual.pt",
            "sv_eval_model_v2.bak-20261213-075341.pt",
            "bad_20261340_999999.pt"])

    def test_label_and_info_fields(self):
        _write(os.path.join(self.bdir, "m_20261215_110000.pt"),
               data=b"x" * 1536, mtime=_epoch(2020, 1, 1))
        opts = mr.list_model_options(self.base)
        self.assertTrue(opts[0]["is_current"])
        self.assertIn("現役模型（sv_eval_model_v2.pt",
                      opts[0]["label"])
        bak = opts[1]
        self.assertTrue(bak["label"].startswith(
            "備份 m_20261215_110000.pt"))
        self.assertIn("2026-12-15 11:00", bak["label"])
        self.assertIn("1.5 KB", bak["label"])
        self.assertEqual(bak["size_bytes"], 1536)
        self.assertIn("mtime", bak)
        self.assertNotIn("_sort_time", bak)

    def test_symlink_to_current_dedup_and_empty_skipped(self):
        _write(os.path.join(self.bdir, "empty_20261215_110000.pt"),
               data=b"")
        try:
            os.symlink(self.cur, os.path.join(
                self.bdir, "link_20261215_120000.pt"))
        except (OSError, NotImplementedError):
            self.skipTest("symlink 不可用")
        self.assertEqual(self._names(),
                         ["sv_eval_model_v2.pt"])


if __name__ == "__main__":
    unittest.main()
