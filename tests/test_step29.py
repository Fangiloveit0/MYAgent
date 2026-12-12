"""Step29C 測試：啟動器改善（工作目錄校正 + 桌面捷徑 bat）。

涵蓋：launcher 純函式（program_dir / plan_chdir /
resolve_user_path）、ensure_workdir 注入式封裝（切換/不動/
失敗不丟例外）、子行程實測從錯誤 cwd chdir、main.py 頂部
bootstrap 順序（本地 import 前、__main__ 才 chdir），以及
install_shortcut.bat 內容檢查（CRLF、chcp 65001、
WScript.Shell 三捷徑、WorkingDirectory、錯誤提示、pause）。
執行：python3 tests/test_step29.py（在 step29/ 目錄下）
捷徑實際建立需 Windows 實機驗證，本環境只驗 bat 內容。
"""
import os
import subprocess
import sys
import tempfile
import unittest

SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))
sys.path.insert(0, SRC)

import launcher  # noqa: E402


class TestProgramDir(unittest.TestCase):
    def test_script_dir(self):
        self.assertEqual(
            launcher.program_dir(
                frozen=False,
                file=os.path.join(SRC, "main.py")),
            SRC)

    def test_frozen_uses_exe_dir(self):
        exe = os.path.join(SRC, "dist", "sv_ai_v2.exe")
        self.assertEqual(
            launcher.program_dir(frozen=True, executable=exe),
            os.path.join(SRC, "dist"))


class TestPlanChdir(unittest.TestCase):
    def test_same_dir_no_chdir(self):
        need, _ = launcher.plan_chdir(SRC, SRC, cwd_has_data=True)
        self.assertFalse(need)

    def test_same_dir_trailing_slash_and_dot(self):
        need, _ = launcher.plan_chdir(
            SRC + os.sep, os.path.join(SRC, "."), cwd_has_data=False)
        self.assertFalse(need)

    def test_wrong_dir_without_data(self):
        need, reason = launcher.plan_chdir(
            "/tmp", SRC, cwd_has_data=False)
        self.assertTrue(need)
        self.assertIn("data/", reason)

    def test_wrong_dir_with_data_still_chdir(self):
        # 別的專案的 data/ 不能冒充，仍須切回程式目錄
        need, reason = launcher.plan_chdir(
            "/tmp/other", SRC, cwd_has_data=True)
        self.assertTrue(need)
        self.assertIn("不是程式目錄", reason)


class TestEnsureWorkdir(unittest.TestCase):
    def _run(self, cwd, target, has_data, chdir=None):
        calls, printed = [], []
        info = launcher.ensure_workdir(
            target=target, cwd=cwd,
            chdir=chdir or calls.append,
            isdir=lambda p: has_data,
            print_fn=printed.append)
        return info, calls, printed

    def test_changes_and_prints(self):
        info, calls, printed = self._run("/tmp", SRC, False)
        self.assertTrue(info["changed"])
        self.assertEqual(calls, [SRC])
        self.assertEqual(info["from"], "/tmp")
        self.assertIsNone(info["error"])
        self.assertTrue(any("已自動切換工作目錄" in p
                            for p in printed))

    def test_noop_when_already_there(self):
        info, calls, printed = self._run(SRC, SRC, True)
        self.assertFalse(info["changed"])
        self.assertEqual(calls, [])
        self.assertEqual(printed, [])

    def test_chdir_failure_no_raise(self):
        def boom(_):
            raise OSError("permission denied")
        info, _, printed = self._run("/tmp", SRC, False, chdir=boom)
        self.assertFalse(info["changed"])
        self.assertIn("permission denied", info["error"])
        self.assertTrue(any("無法切換工作目錄" in p
                            for p in printed))
        self.assertTrue(any("start_live.bat" in p for p in printed))


class TestResolveUserPath(unittest.TestCase):
    def test_absolute_unchanged(self):
        p = os.path.join(SRC, "examples", "nai_deck.txt")
        self.assertEqual(
            launcher.resolve_user_path(p, "/tmp",
                                       exists=lambda _: False), p)

    def test_original_cwd_preferred(self):
        with tempfile.TemporaryDirectory() as d:
            deck = os.path.join(d, "mydeck.txt")
            open(deck, "w").close()
            self.assertEqual(
                launcher.resolve_user_path("mydeck.txt", d), deck)

    def test_fallback_to_program_dir_relative(self):
        # 原 cwd 沒有 examples/nai_deck.txt 時回原字串，
        # 由已 chdir 的程式目錄解析
        rel = os.path.join("examples", "nai_deck.txt")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(
                launcher.resolve_user_path(rel, d), rel)


class TestRealChdirSubprocess(unittest.TestCase):
    def test_chdir_from_wrong_cwd(self):
        code = (
            "import os, sys;"
            f"sys.path.insert(0, {SRC!r});"
            "import launcher;"
            f"info = launcher.ensure_workdir({SRC!r});"
            "print(info['changed'], os.getcwd())")
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run(
                [sys.executable, "-c", code], cwd=d,
                capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("已自動切換工作目錄", out.stdout)
        self.assertIn(f"True {SRC}", out.stdout)


class TestMainBootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            cls.main = f.read()

    def test_bootstrap_before_local_imports(self):
        boot = self.main.index("from launcher import")
        self.assertLess(boot, self.main.index(
            "from module_1_database import"))
        self.assertLess(boot, self.main.index("import keyboard"))

    def test_syspath_and_frozen_and_main_guard(self):
        self.assertIn("sys.path.insert(0, _PROGRAM_DIR)", self.main)
        self.assertIn('getattr(sys, "frozen", False)', self.main)
        self.assertIn('if __name__ == "__main__":\n'
                      "    ORIGINAL_CWD = ensure_workdir",
                      self.main)

    def test_import_deck_resolves_user_path(self):
        self.assertIn(
            "resolve_user_path(args.file, ORIGINAL_CWD)", self.main)


class TestInstallShortcutBat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SRC, "install_shortcut.bat"),
                  "rb") as f:
            cls.raw = f.read()
        cls.text = cls.raw.decode("utf-8")

    def test_crlf_and_chcp(self):
        self.assertNotIn(b"\r\r", self.raw)
        self.assertEqual(self.raw.count(b"\n"),
                         self.raw.count(b"\r\n"))  # 無 bare LF
        self.assertIn("chcp 65001", self.text)
        self.assertIn('cd /d "%~dp0"', self.text)

    def test_three_shortcuts_via_wscript_shell(self):
        self.assertIn("WScript.Shell", self.text)
        self.assertIn("CreateShortcut", self.text)
        self.assertIn("GetFolderPath('Desktop')", self.text)
        # Step37C: bat 純 ASCII，捷徑中文名由 PowerShell 以
        # Unicode code point 組出，解碼正確性見 test_step37c.py
        for bat, hexs in (("start_live.bat", "5373 6642 8f14 52a9"),
                          ("update.bat", "66f4 65b0"),
                          ("start_train.bat", "8a13 7df4")):
            self.assertIn(bat, self.text)
            self.assertIn("U '%s'" % hexs, self.text)

    def test_target_and_working_directory(self):
        self.assertIn("$lnk.TargetPath=Join-Path $src", self.text)
        self.assertIn("$lnk.WorkingDirectory=$src", self.text)
        self.assertIn('set "SV_SRC=%~dp0"', self.text)
        self.assertIn("-ExecutionPolicy Bypass", self.text)

    def test_errors_pause_no_hardcoded_user_path(self):
        self.assertIn("where powershell", self.text)
        self.assertGreaterEqual(self.text.count("if errorlevel 1"), 2)
        self.assertIn("[ERROR]", self.text)
        self.assertIn("pause", self.text)
        self.assertNotIn("C:\\Users", self.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
