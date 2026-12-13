# -*- coding: utf-8 -*-
"""Step80：UI 打牌助手開啟/停止按鍵 + 狀態 + 就緒檢查。"""
import os
import sys
import tempfile
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import live_assistant as la  # noqa: E402


class _FakeProc:
    def __init__(self, pid=4242):
        self.pid = pid
        self._code = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._code

    def terminate(self):
        self.terminated = True
        self._code = 0

    def kill(self):
        self.killed = True
        self._code = -9

    def wait(self, timeout=None):
        return self._code


def _touch(base, rel):
    path = os.path.join(base, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x")
    return path


class TestReadiness(unittest.TestCase):
    def test_missing_required_not_ready(self):
        with tempfile.TemporaryDirectory() as base:
            r = la.live_readiness(base)
            self.assertFalse(r["ready"])
            self.assertEqual(len(r["missing_required"]), 3)
            text = la.format_live_readiness(r)
            self.assertIn("✗ 模型權重", text)
            self.assertIn("未就緒", text)

    def test_ready_with_required_files(self):
        with tempfile.TemporaryDirectory() as base:
            for rel in ("data/sv_eval_model_v2.pt", "data/cards.json",
                        "data/meta_archetypes.json"):
                _touch(base, rel)
            r = la.live_readiness(base, active_deck_name="皇家",
                                  active_deck_count=40)
            self.assertTrue(r["ready"])
            self.assertTrue(r["active_deck"]["ok"])
            text = la.format_live_readiness(r)
            self.assertIn("就緒：可開啟打牌助手", text)
            self.assertIn("△ 勝率校準", text)  # 非必要缺失警告

    def test_empty_file_counts_missing_and_deck_warning(self):
        with tempfile.TemporaryDirectory() as base:
            for rel in ("data/sv_eval_model_v2.pt", "data/cards.json",
                        "data/meta_archetypes.json"):
                _touch(base, rel)
            open(os.path.join(base, "data/cards.json"), "wb").close()
            r = la.live_readiness(base)
            self.assertFalse(r["ready"])
            self.assertIn("卡牌資料庫", r["missing_required"])
            self.assertFalse(r["active_deck"]["ok"])


class TestProcess(unittest.TestCase):
    def test_start_stop_status_cycle(self):
        calls = []
        fake = _FakeProc()

        def popen(cmd, cwd=None, stdout=None, stderr=None):
            calls.append((cmd, cwd))
            return fake

        now = [1000.0]
        proc = la.LiveAssistantProcess(
            base_dir="/tmp/sv", popen=popen, clock=lambda: now[0],
            python_executable="python3")
        self.assertEqual(proc.status()["state"], "stopped")
        result = proc.start()
        self.assertTrue(result["ok"])
        self.assertEqual(calls[0][0][-2:], ["--mode", "live"])
        self.assertTrue(calls[0][0][1].endswith("main.py"))
        now[0] += 125
        status = proc.status()
        self.assertEqual(status["state"], "running")
        self.assertEqual(status["pid"], 4242)
        self.assertIn("已運行 2 分 5 秒",
                      la.format_live_status(status))
        again = proc.start()  # 已運行不重複開啟
        self.assertTrue(again["already_running"])
        self.assertEqual(len(calls), 1)
        stopped = proc.stop()
        self.assertTrue(stopped["ok"])
        self.assertTrue(fake.terminated)
        self.assertEqual(proc.status()["state"], "exited")
        self.assertIn("已停止", la.format_live_status(proc.status()))

    def test_start_failure_reported(self):
        def popen(*a, **k):
            raise OSError("no python")
        proc = la.LiveAssistantProcess(popen=popen)
        result = proc.start()
        self.assertFalse(result["ok"])
        self.assertIn("失敗", result["message"])
        self.assertEqual(proc.status()["state"], "stopped")

    def test_self_exit_shows_code(self):
        fake = _FakeProc()
        proc = la.LiveAssistantProcess(
            popen=lambda *a, **k: fake, python_executable="python3")
        proc.start()
        fake._code = 1  # 自行崩潰結束
        text = la.format_live_status(proc.status())
        self.assertIn("exit code 1", text)

    def test_command_sims(self):
        cmd = la.live_command("/tmp/sv", "python3", sims=18)
        self.assertEqual(cmd[-2:], ["--sims", "18"])


class TestUiWiring(unittest.TestCase):
    def test_tab_labels_include_live(self):
        import control_panel as cp
        self.assertEqual(cp.TAB_LABELS[-1], "7 打牌助手")
        self.assertEqual(len(cp.TAB_LABELS), 7)

    def test_inventory_lists_candidates(self):
        names = [row[0] for row in la.UI_FEATURE_INVENTORY]
        self.assertTrue(any("diag" in n for n in names))
        self.assertTrue(any("calibrate" in n for n in names))
        self.assertTrue(any("稽核" in n for n in names))


if __name__ == "__main__":
    unittest.main()
