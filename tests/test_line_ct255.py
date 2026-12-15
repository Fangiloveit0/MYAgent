# -*- coding: utf-8 -*-
"""線CT255：模型備份建立競態/同名。

舊實作「exists 檢查選名 -> 共用 dst.tmp 複製 ->
os.replace 落檔」在同秒同名並發時，兩邊選同一 dst 與
同一 tmp，後到者靜默覆寫先到備份（實測兩份只剩一份）。
修正：io_utils.copy_file_unique/move_file_unique 唯一
tmp + os.link 原子搶名（不支援 hardlink 時 O_EXCL 佔位
回退），序號命名不變、不覆寫既有備份。
"""
import os
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import io_utils  # noqa: E402
import model_registry as mr  # noqa: E402
import reset_model_state as reset  # noqa: E402

NOW = 1765750800
STAMP = "20261215-010000"


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _barrier_copy(barrier):
    orig = shutil.copy2

    def wrapper(src, dst, *args, **kwargs):
        barrier.wait(timeout=10)
        return orig(src, dst, *args, **kwargs)

    return wrapper


class TestConcurrentSameNameBackup(unittest.TestCase):
    def test_concurrent_same_name_both_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            srcs = [_write(os.path.join(tmp, f"src{i}.pt"),
                           bytes([65 + i]) * 50000)
                    for i in range(2)]
            results, errors = {}, {}

            def run(i):
                try:
                    results[i] = mr.backup_model_file(
                        srcs[i], base_dir=tmp, now=NOW,
                        custom_name="same")
                except BaseException as e:  # noqa: BLE001
                    errors[i] = e

            barrier = threading.Barrier(2)
            with mock.patch.object(
                    shutil, "copy2", _barrier_copy(barrier)):
                threads = [threading.Thread(target=run, args=(i,))
                           for i in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)
            self.assertEqual(errors, {})
            self.assertEqual(len(set(results.values())), 2)
            contents = {_read(p) for p in results.values()}
            self.assertEqual(
                contents, {b"A" * 50000, b"B" * 50000})
            names = sorted(os.listdir(mr.backup_dir(tmp)))
            self.assertEqual(len(names), 2)
            self.assertFalse(
                any(n.endswith(".tmp") for n in names), names)

    def test_existing_backup_not_overwritten_seq(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(os.path.join(tmp, "src.pt"), b"new")
            first = mr.backup_model_file(
                src, base_dir=tmp, now=NOW, custom_name="same")
            _write(src, b"newer")
            second = mr.backup_model_file(
                src, base_dir=tmp, now=NOW, custom_name="same")
            self.assertNotEqual(first, second)
            self.assertTrue(second.endswith("_2.pt"), second)
            self.assertEqual(_read(first), b"new")
            self.assertEqual(_read(second), b"newer")

    def test_copy_failure_leaves_no_backup_or_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(os.path.join(tmp, "src.pt"), b"weights")
            with mock.patch.object(
                    shutil, "copy2",
                    side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    mr.backup_model_file(
                        src, base_dir=tmp, now=NOW,
                        custom_name="same")
            self.assertEqual(os.listdir(mr.backup_dir(tmp)), [])

    def test_link_unsupported_fallback_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(os.path.join(tmp, "src.pt"), b"one")
            with mock.patch.object(
                    os, "link",
                    side_effect=OSError("no hardlink")):
                first = mr.backup_model_file(
                    src, base_dir=tmp, now=NOW,
                    custom_name="same")
                _write(src, b"two")
                second = mr.backup_model_file(
                    src, base_dir=tmp, now=NOW,
                    custom_name="same")
            self.assertNotEqual(first, second)
            self.assertEqual(_read(first), b"one")
            self.assertEqual(_read(second), b"two")
            names = os.listdir(mr.backup_dir(tmp))
            self.assertFalse(
                any(n.endswith(".tmp") for n in names), names)


class TestResetBackupRace(unittest.TestCase):
    def test_copy_backup_concurrent_same_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(os.path.join(tmp, "w.pt"), b"weights")
            results, errors = {}, {}

            def run(i):
                try:
                    results[i] = reset._copy_backup(path, STAMP)
                except BaseException as e:  # noqa: BLE001
                    errors[i] = e

            barrier = threading.Barrier(2)
            with mock.patch.object(
                    shutil, "copy2", _barrier_copy(barrier)):
                threads = [threading.Thread(target=run, args=(i,))
                           for i in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)
            self.assertEqual(errors, {})
            self.assertEqual(len(set(results.values())), 2)
            for p in results.values():
                self.assertEqual(_read(p), b"weights")
            self.assertEqual(_read(path), b"weights")

    def test_move_backup_never_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(os.path.join(tmp, "w.pt"), b"active")
            existing = _write(
                os.path.join(tmp, f"w.bak-{STAMP}.pt"), b"old")
            moved = reset._move_backup(path, STAMP)
            self.assertNotEqual(moved, existing)
            self.assertTrue(moved.endswith("-2.pt"), moved)
            self.assertEqual(_read(existing), b"old")
            self.assertEqual(_read(moved), b"active")
            self.assertFalse(os.path.exists(path))


class TestArchiveRejectedRace(unittest.TestCase):
    def _archive_fn(self):
        with open(os.path.join(
                ROOT, "sv_ai_v2", "module_4_brain.py"),
                encoding="utf-8") as f:
            src = f.read()
        seg = src[src.index("def archive_rejected_weights"):
                  src.index("def candidate_weights_path")]
        ns = {"os": os, "shutil": shutil,
              "time": __import__("time"),
              "MODEL_WEIGHTS_PATH": "unused.pt"}
        exec(seg, ns)
        return ns["archive_rejected_weights"]

    def test_archive_same_second_seq_no_overwrite(self):
        archive = self._archive_fn()
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(os.path.join(tmp, "w.pt"), b"bad1")
            first = archive(path, now=NOW)
            _write(path, b"bad2")
            second = archive(path, now=NOW)
            self.assertNotEqual(first, second)
            self.assertEqual(_read(first), b"bad1")
            self.assertEqual(_read(second), b"bad2")
            names = os.listdir(tmp)
            self.assertFalse(
                any(n.endswith(".tmp") for n in names), names)


class TestCopyFileUniqueHelper(unittest.TestCase):
    def test_seq_skips_all_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write(os.path.join(tmp, "src.bin"), b"x")
            for seq in (1, 2, 3):
                suffix = "" if seq == 1 else f"-{seq}"
                _write(os.path.join(tmp, f"bak{suffix}.bin"),
                       b"keep")
            dst = io_utils.copy_file_unique(
                src,
                lambda seq: os.path.join(
                    tmp,
                    "bak.bin" if seq == 1 else f"bak-{seq}.bin"))
            self.assertTrue(dst.endswith("bak-4.bin"), dst)
            self.assertEqual(_read(dst), b"x")


if __name__ == "__main__":
    unittest.main()
