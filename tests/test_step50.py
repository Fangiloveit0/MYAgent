"""Step50 測試：自動更新。

覆蓋：repo 根目錄尋找、fetch 比對（最新/落後/分岔/髒工作區）、
一鍵 pull --ff-only 與拒絕情境（非 main/髒/分岔/無 git/停用）、
UI 頂部更新列（啟動背景檢查、一鍵更新、重啟提示）、
start_ui/start_live.bat 啟動前自動 pull（純 ASCII/CRLF/失敗不阻擋）。
執行：python3 tests/test_step50.py（在 step50/ 目錄下）
"""
import importlib.util
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import auto_update  # noqa: E402


def _load_step49c():
    """借用 test_step49c 的 PyQt6 stub 與已 import 的 control_panel。"""
    path = os.path.join(os.path.dirname(__file__), "test_step49c.py")
    spec = importlib.util.spec_from_file_location("test_step49c", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeGit:
    """可程式化 git runner：依子指令回傳預設結果並記錄呼叫。"""

    def __init__(self, branch="main", dirty="", ahead=0, behind=0,
                 fetch_code=0, pull_code=0):
        self.branch, self.dirty = branch, dirty
        self.ahead, self.behind = ahead, behind
        self.fetch_code, self.pull_code = fetch_code, pull_code
        self.calls = []

    def __call__(self, args, cwd, timeout):
        self.calls.append(tuple(args))
        sub = args[1]
        if sub == "rev-parse":
            return 0, "true", ""
        if sub == "branch":
            return 0, self.branch, ""
        if sub == "status":
            return 0, self.dirty, ""
        if sub == "fetch":
            return self.fetch_code, "", "network down" if self.fetch_code else ""
        if sub == "rev-list":
            return 0, f"{self.ahead}\t{self.behind}", ""
        if sub == "pull":
            return self.pull_code, "Fast-forward", "conflict" if self.pull_code else ""
        return 1, "", f"unexpected {args}"


class AutoUpdateBackendTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        os.makedirs(os.path.join(self.tmp.name, ".git"))
        self.base = os.path.join(self.tmp.name, "sv_ai_v2")
        os.makedirs(self.base)

    def test_find_repo_root_walks_up(self):
        self.assertEqual(auto_update.find_repo_root(self.base),
                         os.path.abspath(self.tmp.name))
        with tempfile.TemporaryDirectory() as other:
            self.assertIsNone(auto_update.find_repo_root(other))

    def test_parse_ahead_behind(self):
        self.assertEqual(auto_update.parse_ahead_behind("1\t3"), (1, 3))
        self.assertEqual(auto_update.parse_ahead_behind("x"), (None, None))

    def test_check_up_to_date_and_available(self):
        r = auto_update.check_for_updates(self.base, runner=FakeGit())
        self.assertEqual((r["ok"], r["status"]), (True, "up_to_date"))
        git = FakeGit(behind=3)
        r = auto_update.check_for_updates(self.base, runner=git)
        self.assertEqual(r["status"], "update_available")
        self.assertIn("落後 3", r["message"])
        self.assertIn(("git", "fetch", "origin", "main", "--quiet"),
                      git.calls)

    def test_check_diverged_dirty_fetch_fail(self):
        r = auto_update.check_for_updates(
            self.base, runner=FakeGit(ahead=1, behind=2))
        self.assertEqual(r["status"], "diverged")
        r = auto_update.check_for_updates(
            self.base, runner=FakeGit(dirty=" M x.py"))
        self.assertTrue(r["dirty"])
        self.assertIn("未提交變更", r["message"])
        r = auto_update.check_for_updates(
            self.base, runner=FakeGit(fetch_code=1))
        self.assertEqual(r["status"], "error")
        self.assertIn("git fetch", r["message"])

    def test_check_disabled_and_no_repo(self):
        r = auto_update.check_for_updates(
            self.base, runner=FakeGit(),
            env={"SV_AI_NO_AUTO_UPDATE": "1"})
        self.assertEqual(r["status"], "disabled")
        with tempfile.TemporaryDirectory() as other:
            r = auto_update.check_for_updates(other, runner=FakeGit())
        self.assertEqual(r["status"], "unavailable")

    def test_perform_update_pulls_ff_only_and_restart(self):
        git = FakeGit(behind=2)
        r = auto_update.perform_update(self.base, runner=git)
        self.assertTrue(r["ok"] and r["updated"] and r["restart_required"])
        self.assertIn("重新開啟", r["message"])
        self.assertIn(("git", "pull", "--ff-only", "origin", "main"),
                      git.calls)

    def test_perform_update_refuses_dirty_wrong_branch_diverged(self):
        for git, status in ((FakeGit(behind=1, dirty=" M x"), "dirty"),
                            (FakeGit(behind=1, branch="dev"), "wrong_branch"),
                            (FakeGit(ahead=1, behind=1), "diverged")):
            r = auto_update.perform_update(self.base, runner=git)
            self.assertFalse(r["ok"], status)
            self.assertEqual(r["status"], status)
            self.assertFalse(any(c[1] == "pull" for c in git.calls))

    def test_perform_update_noop_when_current(self):
        git = FakeGit()
        r = auto_update.perform_update(self.base, runner=git)
        self.assertTrue(r["ok"])
        self.assertFalse(r["updated"])
        self.assertFalse(any(c[1] == "pull" for c in git.calls))


class AutoUpdateUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_step49c()
        cls.cp = cls.mod.cp

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _panel(self, checker, performer):
        return self.cp.ControlPanel(
            base_dir=self.tmp.name,
            deck_manager=self.mod.FakeManager(),
            update_checker=checker, update_performer=performer,
            auto_check_update=False)

    def test_startup_check_shows_update_and_one_click(self):
        seen = {}
        def checker(base_dir=None):
            seen["check"] = base_dir
            return {"ok": True, "status": "update_available",
                    "behind": 2, "message": "有新版可用：落後 2 個 commit"}
        def performer(base_dir=None):
            seen["pull"] = base_dir
            return {"ok": True, "updated": True, "restart_required": True,
                    "status": "updated",
                    "message": "已更新到最新版。請關閉並重新開啟操作面板"}
        panel = self._panel(checker, performer)
        thread = panel.check_updates_async()
        thread.join(5)
        panel._poll_queue()
        self.assertEqual(seen["check"], self.tmp.name)
        self.assertIn("有新版可用", panel.update_label.text())
        self.assertEqual(panel.update_btn.text(), "一鍵更新")
        panel._on_update_clicked()
        panel._update_thread.join(5)
        panel._poll_queue()
        self.assertEqual(seen["pull"], self.tmp.name)
        self.assertIn("重新開啟", panel.update_label.text())
        self.assertFalse(panel.update_btn.enabled)

    def test_up_to_date_button_rechecks(self):
        panel = self._panel(
            lambda base_dir=None: {"ok": True, "status": "up_to_date",
                                   "message": "已是最新版"},
            lambda base_dir=None: {"ok": True})
        panel._apply_update_check({"status": "up_to_date",
                                   "message": "已是最新版"})
        self.assertEqual(panel.update_btn.text(), "檢查更新")
        self.assertTrue(panel.update_btn.enabled)


class BatAutoUpdateTest(unittest.TestCase):
    def test_start_bats_auto_pull_non_blocking(self):
        for name in ("start_ui.bat", "start_live.bat"):
            with open(os.path.join(SRC, name), "rb") as fh:
                data = fh.read()
            text = data.decode("ascii")  # 純 ASCII（Step37C 教訓）
            self.assertIn(b"\r\n", data, name)
            self.assertNotIn(b"\n", data.replace(b"\r\n", b""), name)
            self.assertIn("git pull --ff-only", text, name)
            self.assertIn("SV_AI_NO_AUTO_UPDATE", text, name)
            self.assertIn("[WARNING] Auto update failed", text, name)
            # 自動更新在主程式啟動之前
            self.assertLess(text.index("git pull --ff-only"),
                            text.index("python main.py"), name)
            for line in text.splitlines():
                if line.lower().startswith(("echo", "rem")):
                    self.assertNotIn("(", line, f"{name}: {line}")
                    self.assertNotIn(")", line, f"{name}: {line}")


if __name__ == "__main__":
    unittest.main()
