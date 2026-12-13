"""Step127：模型自訂命名+沙盒選模型訓練。python tests/test_step127.py"""
import inspect, os, sys, tempfile, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import model_registry as mr
import ladder_sandbox as ls

class T(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data"))
        self.cur = mr.current_weights_path(self.base)
        open(self.cur, "wb").write(b"weights-v1")

    def test_custom_name_backup_and_delete(self):
        dst = mr.backup_current_model(
            self.base, now=0, custom_name="我的強模型")
        self.assertRegex(os.path.basename(dst),
                         r"^我的強模型_\d{8}_\d{6}\.pt$")
        self.assertTrue(mr.is_deletable_backup(dst, self.base))
        # 同名同秒不覆寫
        dst2 = mr.backup_current_model(
            self.base, now=0, custom_name="我的強模型")
        self.assertNotEqual(dst, dst2)
        self.assertTrue(mr.delete_model_backup(
            dst, self.base)["ok"])
        # 空名自動時間命名
        auto = mr.backup_current_model(self.base, custom_name="  ")
        self.assertRegex(os.path.basename(auto),
                         r"^sv_eval_model_v2_\d{8}_\d{6}.*\.pt$")
        # 非法字元拒絕
        for bad in ("a/b", "a\\b", "..", "x:y"):
            with self.assertRaises(ValueError):
                mr.backup_current_model(self.base, custom_name=bad)

    def test_sandbox_selection_persist_and_prebackup(self):
        dst = mr.backup_current_model(
            self.base, custom_name="沙盒專用")
        mr.save_sandbox_selected_model(dst, self.base)
        self.assertEqual(mr.load_sandbox_selected_model(self.base),
                         os.path.abspath(dst))
        prep = mr.prepare_sandbox_training_weights(
            base_dir=self.base)
        self.assertEqual(prep["weights_path"],
                         os.path.abspath(dst))
        self.assertTrue(prep["pre_backup"]
                        and os.path.isfile(prep["pre_backup"]))
        self.assertIn("訓練前", os.path.basename(prep["pre_backup"]))
        # 現役不另備
        prep2 = mr.prepare_sandbox_training_weights(
            self.cur, base_dir=self.base)
        self.assertIsNone(prep2["pre_backup"])
        # 選定檔被刪後回現役
        os.remove(dst)
        self.assertEqual(mr.load_sandbox_selected_model(self.base),
                         self.cur)

    def test_wiring(self):
        self.assertIn("weights_path",
                      inspect.signature(ls.run_sandbox).parameters)
        self.assertIn("weights_path",
                      inspect.signature(ls.run_round).parameters)
        import targeted_training as tt
        self.assertIn("weights_path", inspect.signature(
            tt.run_targeted_training).parameters)
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        for t in ("備份名稱", "備份模型", "訓練模型",
                  "sandbox_model_combo", "運行中不可切換",
                  "_on_backup_live_model",
                  "_on_sandbox_model_changed"):
            self.assertIn(t, src)
        brain = open(os.path.join(
            ROOT, "sv_ai_v2", "module_4_brain.py"),
            encoding="utf-8").read()
        self.assertIn("weights_path=weights_path", brain)

if __name__ == "__main__":
    unittest.main()
