"""Step33 子任務 B 測試：setup_all.bat 一鍵全流程靜態檢查。

涵蓋：setup_all.bat 存在與 CRLF/chcp 65001/目錄切換、
python/git 前置檢查、七步指令順序（Step70 加 crawl）與逐步進度標籤、
每步 errorlevel 檢查、致命停點（git/編譯/build-meta/train
goto :fail 不續行）與警告續行（bench/calibrate 設旗標、
整體標示未完全成功、結束碼 2）、中文錯誤與截圖回報提示、
git 未提交改動提示、耗時預估與 Ctrl+C/Step73 重設不 resume 說明、
不含破壞性 git 指令、README setup_all 說明段落。
執行：python3 tests/test_step33.py（在 step33/ 目錄下）
純靜態讀檔檢查，不 import sv_ai_v2 程式，故無需 stub；
實際執行需 Windows 實機驗證，本環境只驗 bat 內容。
"""
import os
import unittest

SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))

# 七步關鍵指令（第 1 步含 checkout + pull 兩條），順序即流程順序
COMMANDS = [
    "git checkout main",
    "git pull",
    "python main.py --mode crawl --max-pages 60",  # Step70
    "python compile_effects_llm.py --provider local --force",
    "python main.py --mode build-meta",
    "python main.py --mode bench",
    "python reset_model_state.py",  # Step73 訓練前重設
    "python main.py --mode train --episodes 1000 --workers -1",
    "python main.py --mode calibrate --games 90",  # Step37B
]
# 致命停點指令：失敗必須 goto :fail，不得續行後續步驟
FATAL = COMMANDS[:5] + [COMMANDS[6], COMMANDS[7]]
# 警告續行指令：失敗只設旗標，不 goto :fail
WARN_ONLY = {
    "python main.py --mode bench": "WARN_BENCH",
    "python main.py --mode calibrate --games 90": "WARN_CALIBRATE",
}


def _read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


class TestSetupAllBat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = os.path.join(SRC, "setup_all.bat")
        with open(cls.path, "rb") as f:
            cls.raw = f.read()
        cls.bat = cls.raw.decode("utf-8")
        cls.lines = [ln.strip() for ln in cls.bat.splitlines()]

    def _cmd_index(self, cmd):
        """指令必須是獨立一行（非 echo/rem 提及），回傳行號。"""
        self.assertIn(cmd, self.lines, cmd)
        return self.lines.index(cmd)

    def _segment_after(self, cmd):
        """指令行之後、下一條關鍵指令之前的行（其 errorlevel 段）。"""
        start = self._cmd_index(cmd)
        later = [self._cmd_index(c) for c in COMMANDS
                 if self._cmd_index(c) > start]
        end = min(later) if later else len(self.lines)
        return self.lines[start + 1:end]

    def test_exists_crlf_chcp_and_cd(self):
        self.assertTrue(os.path.isfile(self.path))
        # Step37C: CRLF、純 ASCII 無 BOM、chcp 65001，見 test_step37c.py
        self.assertEqual(self.raw.count(b"\n"),
                         self.raw.count(b"\r\n"))
        self.assertFalse(self.raw.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(self.lines[0], "@echo off")
        self.assertIn("chcp 65001", self.bat)
        # 先切 repo 根目錄跑 git，pull 後切回腳本目錄跑 python
        self.assertIn('cd /d "%~dp0.."', self.bat)
        self.assertIn('cd /d "%~dp0"', self.bat)
        self.assertLess(self.lines.index('cd /d "%~dp0.."'),
                        self._cmd_index("git checkout main"))
        pull = self._cmd_index("git pull")
        compile_at = self._cmd_index(COMMANDS[3])
        cd_back = [i for i, ln in enumerate(self.lines)
                   if ln == 'cd /d "%~dp0"']
        self.assertTrue(any(pull < i < compile_at
                            for i in cd_back))
        self.assertIn("pause", self.bat)

    def test_prereq_python_git_checked_first(self):
        first_cmd = self._cmd_index("git checkout main")
        for tool in ("where git", "where python"):
            idx = [i for i, ln in enumerate(self.lines)
                   if ln.startswith(tool)]
            self.assertTrue(idx, tool)
            self.assertLess(idx[0], first_cmd, tool)
            # 檢查後緊跟 errorlevel 判斷並停點
            self.assertTrue(
                any("if errorlevel 1" in ln
                    for ln in self.lines[idx[0]:idx[0] + 3]),
                tool)
        self.assertIn("git not found", self.bat)
        self.assertIn("python not found", self.bat)
        self.assertIn("add to PATH", self.bat)

    def test_seven_steps_in_order_with_progress(self):
        positions = [self._cmd_index(c) for c in COMMANDS]
        self.assertEqual(positions, sorted(positions))
        labels = ["[1/7]", "[2/7]", "[3/7]", "[4/7]",
                  "[5/7]", "[6/7]", "[7/7]"]
        label_pos = [self.bat.index(lb) for lb in labels]
        self.assertEqual(label_pos, sorted(label_pos))
        # 每步進度標籤出現在該步指令之前
        step_cmds = [COMMANDS[0], COMMANDS[2], COMMANDS[3],
                     COMMANDS[4], COMMANDS[5], COMMANDS[6],
                     COMMANDS[8]]
        for lb, cmd in zip(labels, step_cmds):
            echo_at = [i for i, ln in enumerate(self.lines)
                       if ln.startswith("echo") and lb in ln]
            self.assertTrue(echo_at, lb)
            self.assertLess(echo_at[0], self._cmd_index(cmd), lb)

    def test_every_step_checks_errorlevel(self):
        for cmd in COMMANDS:
            segment = self._segment_after(cmd)
            self.assertTrue(
                any("if errorlevel 1" in ln for ln in segment),
                f"{cmd} 後缺少 errorlevel 檢查")

    def test_fatal_steps_stop_at_fail_label(self):
        for cmd in FATAL:
            segment = self._segment_after(cmd)
            self.assertTrue(
                any("goto :fail" in ln for ln in segment),
                f"{cmd} 失敗應 goto :fail 停點")
        # :fail 段：中文錯誤、停點說明、截圖回報、pause、結束碼 1
        fail_at = self.lines.index(":fail")
        fail_body = "\n".join(self.lines[fail_at:])
        self.assertIn("[ERROR]", fail_body)
        self.assertIn("Later steps will not run", fail_body)
        self.assertIn("screenshot", fail_body)
        self.assertIn("pause", fail_body)
        self.assertIn("exit /b 1", fail_body)

    def test_bench_and_calibrate_warn_and_continue(self):
        for cmd, flag in WARN_ONLY.items():
            segment = self._segment_after(cmd)
            self.assertTrue(
                any(f'set "{flag}=1"' in ln for ln in segment),
                f"{cmd} 失敗應設 {flag}=1 警告旗標")
            self.assertFalse(
                any("goto :fail" in ln for ln in segment),
                f"{cmd} 為警告續行，不應 goto :fail")
            self.assertTrue(
                any("[WARNING]" in ln for ln in segment),
                f"{cmd} 失敗應印警告")
        # 整體標示未完全成功 + 結束碼 2，與全成功結束碼 0 區分
        self.assertIn("not fully successful", self.bat)
        self.assertIn("exit /b 2", self.bat)
        self.assertIn("Full pipeline succeeded", self.bat)
        self.assertIn("exit /b 0", self.bat)
        # 致命/警告策略理由寫在腳本註解
        self.assertIn("fatal stops", self.bat)
        self.assertIn("warn-and-continue", self.bat)

    def test_user_guidance_texts(self):
        # git 未提交改動衝突提示，且不自行破壞本機改動
        self.assertIn("uncommitted local changes", self.bat)
        self.assertIn("Do not delete", self.bat)
        for destructive in ("git reset", "git stash",
                            "git checkout --", "git clean"):
            self.assertNotIn(destructive, self.bat)
        # 耗時預估、Ctrl+C 中斷、Step73 重設說明（開頭提示）
        self.assertIn("Estimated time", self.bat)
        self.assertIn("minutes", self.bat)
        self.assertIn("Ctrl+C", self.bat)
        self.assertIn("without resume", self.bat)
        self.assertIn("date suffix", self.bat)
        self.assertNotIn("--resume", self.bat)
        step1_echo = [i for i, ln in enumerate(self.lines)
                      if ln.startswith("echo") and "[1/7]" in ln][0]
        head = "\n".join(self.lines[:step1_echo])
        self.assertIn("Estimated time", head)
        self.assertIn("Ctrl+C", head)
        # 截圖回報提示不只出現在 :fail，警告步驟也有
        self.assertGreaterEqual(self.bat.count("screenshot"), 3)


class TestReadmeSetupAll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = _read(SRC, "README.md")

    def test_readme_documents_setup_all(self):
        self.assertIn("setup_all.bat", self.readme)
        section = self.readme.split("setup_all.bat 一鍵全流程", 1)[1]
        for cmd in ("git pull", "--mode crawl --max-pages 60",
                    "compile_effects_llm.py --provider local --force",
                    "--mode build-meta", "--mode bench",
                    "reset_model_state.py",
                    "--mode train --episodes 1000 --workers -1",
                    "--mode calibrate"):
            self.assertIn(cmd, section)
        self.assertIn("未完全成功", section)
        self.assertIn("Ctrl+C", section)


if __name__ == "__main__":
    unittest.main(verbosity=2)
