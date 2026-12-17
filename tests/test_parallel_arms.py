# -*- coding: utf-8 -*-
"""平行雙臂：建立隔離/拒覆蓋/旋鈕/指令/狀態/評估格式化。"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "sv_ai_v2"))


def _make_base(tmp):
    data = os.path.join(tmp, "data")
    os.makedirs(os.path.join(data, "model_backups"))
    os.makedirs(os.path.join(data, "decks"))
    with open(os.path.join(data, "model_backups",
                           "014_test.pt"), "wb") as f:
        f.write(b"weights")
    with open(os.path.join(data, "sandbox_selected_model.json"),
              "w", encoding="utf-8") as f:
        json.dump({"weights_path":
                   "data/model_backups/014_test.pt"}, f)
    with open(os.path.join(data, "sandbox_train_state.json"),
              "w", encoding="utf-8") as f:
        json.dump({"total_steps": 57360, "other": 1}, f)
    with open(os.path.join(data, "ladder_sandbox_meta_only.json"),
              "w", encoding="utf-8") as f:
        json.dump({"round": 45}, f)
    with open(os.path.join(data, "sandbox_training_buffer.npz"),
              "wb") as f:
        f.write(b"buffer-a")
    return tmp


class TestParallelArms(unittest.TestCase):
    def test_create_arm_b_isolated_true_clone(self):
        from parallel_arms import create_arm_b, load_manifest
        with tempfile.TemporaryDirectory() as tmp:
            _make_base(tmp)
            result = create_arm_b(base_dir=tmp,
                                  knob_key="dropout0")
            self.assertTrue(result["ok"], result)
            b = os.path.join(tmp, "data_arm_b")
            self.assertTrue(os.path.isfile(
                os.path.join(b, "model_backups", "014_test.pt")))
            self.assertTrue(os.path.isfile(
                os.path.join(b, "ladder_sandbox_meta_only.json")))
            # buffer 複製同起點（真克隆，只差旋鈕）
            with open(os.path.join(
                    b, "sandbox_training_buffer.npz"), "rb") as f:
                self.assertEqual(f.read(), b"buffer-a")
            # 步數保留不歸零（退火時鐘同起點）、起點記錄
            with open(os.path.join(
                    b, "sandbox_train_state.json"),
                    encoding="utf-8") as f:
                self.assertEqual(json.load(f)["total_steps"], 57360)
            manifest = load_manifest(tmp)
            self.assertEqual(manifest["a_start_steps"], 57360)
            self.assertEqual(manifest["env"], {"SV_DROPOUT": "0"})
            # A 臂未被動
            with open(os.path.join(
                    tmp, "data", "sandbox_train_state.json"),
                    encoding="utf-8") as f:
                self.assertEqual(json.load(f)["total_steps"], 57360)

    def test_create_refuses_overwrite(self):
        from parallel_arms import create_arm_b
        with tempfile.TemporaryDirectory() as tmp:
            _make_base(tmp)
            self.assertTrue(create_arm_b(base_dir=tmp)["ok"])
            again = create_arm_b(base_dir=tmp,
                                 knob_key="replay2")
            self.assertFalse(again["ok"])
            self.assertIn("不覆蓋", again["message"])

    def test_unknown_knob_and_no_model(self):
        from parallel_arms import create_arm_b
        with tempfile.TemporaryDirectory() as tmp:
            _make_base(tmp)
            self.assertFalse(create_arm_b(
                base_dir=tmp, knob_key="nope")["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "data"))
            result = create_arm_b(base_dir=tmp)
            self.assertFalse(result["ok"])
            self.assertIn("找不到", result["message"])

    def test_build_command_env(self):
        from parallel_arms import build_arm_b_command, create_arm_b
        with tempfile.TemporaryDirectory() as tmp:
            _make_base(tmp)
            create_arm_b(base_dir=tmp, knob_key="replay2")
            cmd, env = build_arm_b_command(
                base_dir=tmp, sandbox_mode="meta_only",
                copies_per_deck=50, workers=4)
            self.assertEqual(env["SV_DATA_DIR"],
                             os.path.join(tmp, "data_arm_b"))
            self.assertEqual(env["SV_ARM"], "arm_b")
            self.assertEqual(env["SV_REPLAY_RATIO"], "2")
            self.assertEqual(env["SV_AI_NO_AUTO_UPDATE"], "1")
            self.assertIn("--sandbox-mode", cmd)
            self.assertIn("meta_only", cmd)
            self.assertIn("50", cmd)
            self.assertNotIn("start_ui.bat", " ".join(cmd))

    def test_status_and_format(self):
        from parallel_arms import (arm_a_dir, arm_b_dir, arm_status,
                                   create_arm_b, format_arm_status,
                                   load_manifest)
        with tempfile.TemporaryDirectory() as tmp:
            _make_base(tmp)
            create_arm_b(base_dir=tmp)
            text = format_arm_status(
                arm_status(arm_a_dir(tmp)),
                arm_status(arm_b_dir(tmp)),
                load_manifest(tmp))
            self.assertIn("A 臂（對照）", text)
            self.assertIn("dropout", text)
            self.assertIn("同段步數：A 0／B 0", text)

    def test_compare_eval_format(self):
        from parallel_arms import format_compare_eval
        rec = {"ok": True, "train_total_steps": 512,
               "opponents": {"heuristic": {
                   "winrate": 0.355, "ci_low": 0.292,
                   "ci_high": 0.424,
                   "first": {"winrate": 0.46},
                   "second": {"winrate": 0.25}}}}
        text = format_compare_eval(rec, rec,
                                   {"knob_label": "dropout 0"})
        self.assertIn("35.5%", text)
        self.assertIn("先攻 46%／後攻 25%", text)
        self.assertIn("CI 29.2–42.4%", text)

    def test_data_rel_default_unchanged(self):
        # 未設 SV_DATA_DIR 時 REL 形狀不變（向後相容）
        import config
        if not os.environ.get("SV_DATA_DIR"):
            self.assertEqual(
                config.data_rel("x.json"),
                os.path.join("data", "x.json"))


if __name__ == "__main__":
    unittest.main()
