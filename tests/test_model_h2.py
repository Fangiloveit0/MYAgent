# -*- coding: utf-8 -*-
"""模型線H2：訓練啟動/reset/備份。

- reset 封存 sandbox_train_state（舊 total_steps 關防呆）、
  sandbox_selected_model（指向舊備份繞過重設）、
  overnight_state（舊比較基準）。
- 拒載舊權重日期封存不覆寫 .prev；退步還原不撿 stale
  .prev（old_state 未驗證時）。
- 模型備份原子複製不留 tmp。
"""
import copy
import os
import shutil
import sys
import tempfile
import time
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import model_registry as mr  # noqa: E402
import reset_model_state as reset  # noqa: E402

STAMP = "20261215-010000"
BRAIN_SRC = open(os.path.join(
    ROOT, "sv_ai_v2", "module_4_brain.py"), encoding="utf-8").read()


def _brain_funcs():
    seg = BRAIN_SRC[BRAIN_SRC.index("def prev_weights_path"):
                    BRAIN_SRC.index("def run_train_evaluation")]
    ns = {"os": os, "copy": copy, "shutil": shutil, "time": time,
          "MODEL_WEIGHTS_PATH": "unused.pt",
          "checkpoint_path": lambda p=None: (p or "unused.pt") + ".checkpoint.pt",
          "candidate_weights_path": lambda p=None: (p or "unused.pt") + ".candidate.pt",
          "torch": types.SimpleNamespace(
              save=lambda payload, path: open(path, "wb").write(b"s"))}
    exec(seg, ns)
    return ns


class _Model:
    def __init__(self):
        self._state = {"w": "new"}
    def state_dict(self):
        return dict(self._state)
    def load_state_dict(self, state):
        self._state = dict(state)


class TestResetArchivesTrainingState(unittest.TestCase):
    def test_old_training_state_archived(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            files = {
                "sv_eval_model_v2.pt": b"old-weights",
                "sandbox_train_state.json":
                    '{"total_steps": 20000}',
                "sandbox_selected_model.json":
                    '{"weights_path": '
                    '"data/model_backups/old_20260101_000000.pt"}',
                "overnight_state.json":
                    '{"best_variant_winrate": 0.9}',
            }
            for name, content in files.items():
                mode = "wb" if isinstance(content, bytes) else "w"
                with open(os.path.join(data, name), mode) as f:
                    f.write(content)
            result = reset.reset_model_state(tmp, stamp=STAMP)
            for name in files:
                self.assertFalse(
                    os.path.exists(os.path.join(data, name)), name)
                root, ext = os.path.splitext(name)
                self.assertTrue(os.path.exists(os.path.join(
                    data, f"{root}.bak-{STAMP}{ext}")), name)
            self.assertEqual(len(result["backups"]), len(files))
            summary = reset.format_reset_summary(result)
            self.assertIn("sandbox_train_state.json", summary)


class TestRejectedWeightsArchive(unittest.TestCase):
    def test_archive_dated_no_prev_overwrite(self):
        ns = _brain_funcs()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "sv_eval_model_v2.pt")
            with open(weights, "wb") as f:
                f.write(b"old-dim")
            with open(weights + ".prev.pt", "wb") as f:
                f.write(b"prev-keep")
            archived = ns["archive_rejected_weights"](
                weights, now=1765750800)
            self.assertTrue(os.path.exists(archived))
            with open(archived, "rb") as f:
                self.assertEqual(f.read(), b"old-dim")
            with open(weights + ".prev.pt", "rb") as f:
                self.assertEqual(f.read(), b"prev-keep")
            self.assertFalse(os.path.exists(archived + ".tmp"))
            # 重名加序號不覆寫
            again = ns["archive_rejected_weights"](
                weights, now=1765750800)
            self.assertNotEqual(archived, again)

    def test_regression_ignores_stale_prev_without_old_state(self):
        ns = _brain_funcs()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            with open(weights, "wb") as f:
                f.write(b"new")
            with open(weights + ".prev.pt", "wb") as f:
                f.write(b"stale-incompatible")
            out = ns["handle_regression_weights"](
                _Model(), old_state=None, weights_path=weights,
                save_fn=lambda payload, path: open(
                    path, "wb").write(b"c"))
            self.assertFalse(out["restored_file"])
            with open(weights, "rb") as f:
                self.assertEqual(f.read(), b"new")

    def test_train_startup_loaded_flag_static(self):
        # 無 torch 環境靜態鎖：拒載不設 old_state、封存舊檔
        self.assertIn("weights_loaded = bool(", BRAIN_SRC)
        self.assertIn("archive_rejected_weights(weights_path)",
                      BRAIN_SRC)
        self.assertIn("elif weights_loaded:", BRAIN_SRC)


class TestAtomicModelBackup(unittest.TestCase):
    def test_backup_no_tmp_and_collision_seq(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            with open(os.path.join(
                    data, "sv_eval_model_v2.pt"), "wb") as f:
                f.write(b"weights")
            dst = mr.backup_current_model(tmp, now=1765750800)
            self.assertTrue(os.path.exists(dst))
            self.assertFalse(os.path.exists(dst + ".tmp"))
            dst2 = mr.backup_current_model(tmp, now=1765750800)
            self.assertNotEqual(dst, dst2)
            with open(dst, "rb") as f:
                self.assertEqual(f.read(), b"weights")


if __name__ == "__main__":
    unittest.main()
