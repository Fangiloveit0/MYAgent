# -*- coding: utf-8 -*-
"""平行雙臂：建立隔離/拒覆蓋/旋鈕/指令/狀態/評估格式化。"""
import json
import os
import sys
import tempfile
import unittest
import unittest.mock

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
                                  knob_key="awr_beta_1")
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
            self.assertEqual(manifest["env"], {"SV_AWR_BETA": "1.0"})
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
                                 knob_key="awr_beta_1")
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
            create_arm_b(base_dir=tmp, knob_key="awr_beta_1")
            # 繼承環境即使設 0 也須強制 unbuffered，否則
            # arm_b_stdout.log 因 block buffering 長時間 0 bytes
            with unittest.mock.patch.dict(
                    os.environ, {"PYTHONUNBUFFERED": "0"}):
                cmd, env = build_arm_b_command(
                    base_dir=tmp, sandbox_mode="meta_only",
                    copies_per_deck=50, workers=4)
            self.assertEqual(env["PYTHONUNBUFFERED"], "1")
            # 擇一即可：env 已傳 spawn worker，不再疊 -u
            self.assertNotIn("-u", cmd)
            self.assertEqual(env["SV_DATA_DIR"],
                             os.path.join(tmp, "data_arm_b"))
            self.assertEqual(env["SV_ARM"], "arm_b")
            self.assertEqual(env["SV_AWR_BETA"], "1.0")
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
            self.assertIn("搜尋覆蓋率", text)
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

    def test_arm_status_auto_refresh_throttled(self):
        # Step337：長跑中雙臂標籤須自動刷新（原僅手動/
        # 建立/啟動才刷新，步數恆顯示啟動時舊值）。
        from control_panel import ControlPanel
        from parallel_arms import create_arm_b

        class _Label:
            def __init__(self):
                self.text = ""
            def setText(self, text):
                self.text = text

        class _Thread:
            def is_alive(self):
                return True

        with tempfile.TemporaryDirectory() as tmp:
            _make_base(tmp)
            create_arm_b(base_dir=tmp)

            class _Fake:
                pass
            fake = _Fake()
            fake.base_dir = tmp
            fake.arm_status_label = _Label()
            fake._sandbox_thread = _Thread()
            fake._arm_b_proc = None
            fake._refresh_arm_status = lambda: (
                ControlPanel._refresh_arm_status(fake))
            maybe = ControlPanel._maybe_refresh_arm_status
            self.assertTrue(maybe(fake, now=1000.0))
            self.assertIn("同段步數：A 0／B 0",
                          fake.arm_status_label.text)
            # 節流窗內不重讀
            self.assertFalse(maybe(fake, now=1002.0))
            # 模擬一輪 burst 後 train_state 步數更新
            for sub in ("data", "data_arm_b"):
                with open(os.path.join(
                        tmp, sub, "sandbox_train_state.json"),
                        "w", encoding="utf-8") as f:
                    json.dump({"total_steps": 57424}, f)
            self.assertTrue(maybe(fake, now=1006.0))
            self.assertIn("同段步數：A 64／B 64",
                          fake.arm_status_label.text)
            # 兩臂皆未執行不刷新
            fake._sandbox_thread = None
            self.assertFalse(maybe(fake, now=2000.0))


if __name__ == "__main__":
    unittest.main()


class TestCompareEvalResultPersistence(unittest.TestCase):
    def test_save_load_roundtrip(self):
        from parallel_arms import (load_compare_eval_result,
                                   save_compare_eval_result)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(load_compare_eval_result(tmp))
            path = save_compare_eval_result(
                tmp, "平行雙臂對照評估\nA 臂：快照 50.0%")
            self.assertTrue(os.path.isfile(path))
            self.assertIn("parallel_eval_last.txt", path)
            loaded = load_compare_eval_result(tmp)
            self.assertIn("A 臂：快照 50.0%", loaded)

    def test_dropout_default_zero_and_knob_replay_first(self):
        # Step338：replay2 併主線，旋鈕首選 AWR beta 1.0
        import subprocess
        code = ("import anti_overfit as ao;"
                "print(ao.DEFAULT_DROPOUT_RATE)")
        env = {k: v for k, v in os.environ.items()
               if k != "SV_DROPOUT"}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env,
            cwd=os.path.join(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))),
                "sv_ai_v2"),
            capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "0.0", out.stderr)
        from parallel_arms import KNOB_OPTIONS
        self.assertEqual(KNOB_OPTIONS[0][0],
                         "search_coverage_x2")
