"""Step37 子任務 C 測試：.bat 編碼與跳脫安全（靜態檢查）。

根因：舊 bat 為 UTF-8 無 BOM 中文 + chcp 65001。cmd.exe 以
OEM 碼頁（繁中 Windows 為 950）解析 batch 檔並以位元組位移
追蹤讀取位置，chcp 切換碼頁後多位元組字元使位移錯位，
cmd 便執行行殘片（實機出現「警告]」無法辨識、「ive」殘片）。
UTF-8 BOM 也不是解法：cmd 不跳過 BOM，第一行會壞掉。

修法：所有 .bat 純 ASCII（任何碼頁解碼一致、位移精確），
chcp 65001 保留僅供 Python/git 中文輸出；echo/rem/set/title
行禁用括號與未跳脫特殊字元（if 區塊內右括號會提前結束
區塊）；CRLF 由 .gitattributes 鎖定，避免 autocrlf 差異或
LF-only 造成 goto/label 異常。桌面捷徑中文名改由 PowerShell
以 Unicode code point 組出，bat 本身不需非 ASCII 位元組。

執行：python3 tests/test_step37c.py（在 step37/ 目錄下）
純靜態讀檔檢查，不 import sv_ai_v2 程式；實際執行仍需
Windows 實機驗證，本環境只驗 bat 內容不變式。
"""
import glob
import os
import re
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")

EXPECTED_BATS = {
    "setup_all.bat", "build_exe.bat", "install_shortcut.bat",
    "start_live.bat", "start_train.bat", "update.bat",
}

# 各 bat 不可因編碼修正而遺失的關鍵指令（獨立一行、原文比對）
KEY_COMMANDS = {
    "setup_all.bat": [
        "git checkout main",
        "git pull",
        "python main.py --mode crawl --max-pages 60",
        "python compile_effects_llm.py --provider local --force",
        "python main.py --mode build-meta",
        "python main.py --mode bench",
        "python reset_model_state.py",
        "python main.py --mode train --episodes 1000 --workers -1",
        "python main.py --mode calibrate --games 90",
        # 結束碼在檔案中的出現順序：警告續行 2、全成功 0、致命 1
        "exit /b 2",
        "exit /b 0",
        "exit /b 1",
    ],
    "build_exe.bat": [
        "python -m pip install -r requirements.txt",
        "python -m PyInstaller --noconfirm --clean sv_ai_v2.spec",
        "exit /b 0",
    ],
    "install_shortcut.bat": [
        'set "SV_SRC=%~dp0"',
        # Step114 E：捷徑新增 start_ui.bat（操作面板）與
        # setup_all.bat（從零重訓），迴圈由 3 個 bat 擴為 5 個
        "for %%F in (start_live.bat update.bat start_train.bat start_ui.bat setup_all.bat) do (",
    ],
    "start_live.bat": ["python main.py --mode live"],
    "start_train.bat": [
        "set EPISODES=500",
        "python main.py --mode train --episodes %EPISODES% --resume --workers -1",
    ],
    "update.bat": [
        "git checkout main",
        "git pull",
        "python main.py --mode crawl --max-pages 60",
        "python main.py --mode build-meta",
        "python compile_effects_llm.py --provider local --force",
    ],
}

TEXT_LINE = re.compile(r"^(echo|rem|title|set)\b", re.IGNORECASE)
IF_ECHO_LINE = re.compile(r"^if\b.*\becho\b", re.IGNORECASE)


def _bat_paths():
    return sorted(glob.glob(os.path.join(SRC, "*.bat")))


def _load(path):
    with open(path, "rb") as f:
        raw = f.read()
    return raw, raw.decode("ascii", errors="replace").splitlines()


class TestBatEncoding(unittest.TestCase):
    def test_expected_bats_present(self):
        names = {os.path.basename(p) for p in _bat_paths()}
        self.assertTrue(EXPECTED_BATS <= names, names)

    def test_pure_ascii_no_bom(self):
        for path in _bat_paths():
            raw, _ = _load(path)
            name = os.path.basename(path)
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"),
                             name + ": UTF-8 BOM breaks cmd first line")
            bad = [b for b in raw if b > 127]
            self.assertEqual(bad, [],
                             "%s: %d non-ASCII bytes, cmd OEM-codepage "
                             "parsing will drift offsets" % (name, len(bad)))
            # ASCII 在任何碼頁解碼一致，是位移精確的根據
            self.assertEqual(raw.decode("cp950"), raw.decode("utf-8"), name)
            self.assertEqual(raw.decode("cp437"), raw.decode("utf-8"), name)

    def test_crlf_only(self):
        for path in _bat_paths():
            raw, _ = _load(path)
            name = os.path.basename(path)
            self.assertTrue(raw.endswith(b"\r\n"), name)
            self.assertNotIn(b"\r\r", raw, name + ": double CR")
            stripped = raw.replace(b"\r\n", b"")
            self.assertNotIn(b"\n", stripped, name + ": LF-only line")
            self.assertNotIn(b"\r", stripped, name + ": lone CR")

    def test_header_lines(self):
        for path in _bat_paths():
            _, lines = _load(path)
            name = os.path.basename(path)
            self.assertEqual(lines[0].strip(), "@echo off", name)
            # chcp 只為 Python/git 中文輸出；檔案純 ASCII 時
            # 切換碼頁不影響 cmd 自身的位移計算
            self.assertEqual(lines[1].strip(), "chcp 65001 >nul", name)

    def test_gitattributes_forces_crlf(self):
        path = os.path.join(ROOT, ".gitattributes")
        self.assertTrue(os.path.exists(path), ".gitattributes missing")
        with open(path, encoding="utf-8") as f:
            content = f.read()
        self.assertIn("*.bat text eol=crlf", content)


class TestBatEscaping(unittest.TestCase):
    def test_no_parens_or_unescaped_specials_in_text_lines(self):
        for path in _bat_paths():
            _, lines = _load(path)
            name = os.path.basename(path)
            for i, line in enumerate(lines, 1):
                stripped = line.strip()
                if not (TEXT_LINE.match(stripped)
                        or IF_ECHO_LINE.match(stripped)):
                    continue
                where = "%s:%d %r" % (name, i, stripped)
                # 括號：if 區塊內右括號提前結束區塊，一律禁用
                self.assertNotIn("(", stripped, where)
                self.assertNotIn(")", stripped, where)
                # 未跳脫 & | < > 會被當指令分隔/重導向；
                # 先移除合法的 ^X 跳脫再檢查，殘留 ^ 亦不合格
                unescaped = re.sub(r"\^.", "", stripped)
                for ch in "&|<>^":
                    self.assertNotIn(ch, unescaped, where)
                # ! 在 delayed expansion 下會被展開，禁用
                self.assertNotIn("!", stripped, where)

    def test_percent_expansions_well_formed_in_text_lines(self):
        for path in _bat_paths():
            _, lines = _load(path)
            name = os.path.basename(path)
            for i, line in enumerate(lines, 1):
                stripped = line.strip()
                if not (TEXT_LINE.match(stripped)
                        or IF_ECHO_LINE.match(stripped)):
                    continue
                rest = stripped.replace("%%", "")          # %%F 與 %%
                rest = re.sub(r"%~[a-zA-Z]*\d", "", rest)  # %~dp0
                rest = re.sub(r"%[A-Za-z_][A-Za-z0-9_]*%", "", rest)
                self.assertNotIn(
                    "%", rest,
                    "%s:%d lone %% would expand unpredictably: %r"
                    % (name, i, stripped))

    def test_block_parens_balanced_outside_quotes(self):
        for path in _bat_paths():
            _, lines = _load(path)
            name = os.path.basename(path)
            depth = 0
            for i, line in enumerate(lines, 1):
                # 引號內括號不算區塊結構，如 PowerShell -Command、
                # python -c 與路徑字串
                no_quotes = re.sub(r'"[^"]*"', '""', line)
                depth += no_quotes.count("(") - no_quotes.count(")")
                self.assertGreaterEqual(
                    depth, 0, "%s:%d block closes too early" % (name, i))
            self.assertEqual(depth, 0, name + ": unclosed block")

    def test_every_goto_target_defined(self):
        for path in _bat_paths():
            _, lines = _load(path)
            name = os.path.basename(path)
            labels = {ln.strip()[1:].lower() for ln in lines
                      if ln.strip().startswith(":")}
            for ln in lines:
                for target in re.findall(r"\bgoto\s+:([A-Za-z0-9_]+)",
                                         ln, re.IGNORECASE):
                    self.assertIn(target.lower(), labels,
                                  "%s: goto :%s undefined" % (name, target))


class TestBatLogicPreserved(unittest.TestCase):
    def test_key_commands_present_in_order(self):
        for bat, commands in KEY_COMMANDS.items():
            _, lines = _load(os.path.join(SRC, bat))
            stripped = [ln.strip() for ln in lines]
            positions = []
            for cmd in commands:
                self.assertIn(cmd, stripped, "%s missing %r" % (bat, cmd))
                positions.append(stripped.index(cmd))
            self.assertEqual(positions, sorted(positions),
                             bat + ": key commands out of order")

    def test_setup_all_warning_error_tags(self):
        _, lines = _load(os.path.join(SRC, "setup_all.bat"))
        text = "\n".join(lines)
        # 殘片錯誤的原字串不得以任何形式回到 bat
        self.assertIn("[WARNING] bench", text)
        self.assertIn("[WARNING] calibrate", text)
        self.assertIn("[ERROR] %FAIL_STEP%", text)
        for step in ("[1/7]", "[2/7]", "[3/7]", "[4/7]", "[5/7]", "[6/7]", "[7/7]"):
            self.assertIn(step, text)

    def test_shortcut_names_stay_chinese_via_codepoints(self):
        _, lines = _load(os.path.join(SRC, "install_shortcut.bat"))
        text = "\n".join(lines)
        self.assertIn("function U($s)", text)
        # code point 串必須解回原本三個桌面捷徑中文名，
        # 否則會在桌面多出一組英文名捷徑、舊捷徑變孤兒
        expected = {"5373 6642 8f14 52a9": "即時輔助",
                    "66f4 65b0": "更新",
                    "8a13 7df4": "訓練"}
        for hexs, chinese in expected.items():
            self.assertIn("U '%s'" % hexs, text)
            decoded = "".join(chr(int(h, 16)) for h in hexs.split())
            self.assertEqual(decoded, chinese)


if __name__ == "__main__":
    unittest.main(verbosity=2)
