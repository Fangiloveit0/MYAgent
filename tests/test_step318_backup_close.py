"""Step318：不再自動備份，關閉 UI 前確認。"""
import glob
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import model_registry as mr


class T(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data"))
        self.cur = mr.current_weights_path(self.base)
        open(self.cur, "wb").write(b"weights")

    def test_prepare_never_copies(self):
        dst = mr.backup_current_model(
            self.base, custom_name="001")
        mr.save_sandbox_selected_model(dst, self.base)
        before = sorted(glob.glob(os.path.join(
            mr.backup_dir(self.base), "*.pt")))
        for _ in range(3):
            prep = mr.prepare_sandbox_training_weights(
                base_dir=self.base)
            self.assertEqual(prep["weights_path"],
                             os.path.abspath(dst))
            self.assertIsNone(prep["pre_backup"])
        after = sorted(glob.glob(os.path.join(
            mr.backup_dir(self.base), "*.pt")))
        self.assertEqual(before, after)

    def test_close_confirm_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        for t in ("_confirm_backup_on_close", "備份並關閉",
                  "不備份關閉", "event.ignore()",
                  "不再自動備份，關閉 UI 前才確認是否備份"):
            self.assertIn(t, src)
        self.assertNotIn("選備份檔訓練前自動備份", src)


if __name__ == "__main__":
    unittest.main()
