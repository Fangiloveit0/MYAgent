# -*- coding: utf-8 -*-
"""線LV255：整合完整性守門（merge 殘留標記不得再進 main）。

背景：ladder_sandbox.py 曾兩次帶著 merge 衝突標記進
main，SyntaxError 等到 Nai 啟動沙盒才爆。本測試在測試
階段就紅：
1. 全 repo 追蹤檔掃衝突標記（行首 7 字元標記）；
   單獨的等號分隔線只在同檔已有開/閉標記時才算，
   避免誤報 Markdown setext 標題與字串/文件分隔線
   （.py 內的裸等號線另由語法檢查抓）。
2. 全 .py ast 語法檢查，一次列出所有壞檔。
3. 關鍵入口模組子行程 import smoke（stub 掉 cv2 等
   本機專屬依賴；main.py 需真 PyQt6，只做 ast 檢查）。
"""
import ast
import os
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

_OPEN = "<" * 7
_CLOSE = ">" * 7
_BASE = "|" * 7
_SEP = "=" * 7
_TEXT_EXTS = {".py", ".md", ".txt", ".json", ".bat", ".cfg",
              ".toml", ".yaml", ".yml", ".spec", ".ini"}
_SKIP_DIRS = {".git", "__pycache__", "node_modules"}


def _is_marker(line, marker):
    if not line.startswith(marker):
        return False
    rest = line[len(marker):]
    return rest == "" or rest[0] in " \t\r"


def find_conflict_markers(text):
    """回傳 [(行號, 標記種類)]；等號線需同檔有開/閉標記。"""
    lines = text.splitlines()
    hits = []
    sep_lines = []
    for i, line in enumerate(lines, 1):
        if _is_marker(line, _OPEN):
            hits.append((i, "open"))
        elif _is_marker(line, _CLOSE):
            hits.append((i, "close"))
        elif _is_marker(line, _BASE):
            hits.append((i, "base"))
        elif line.rstrip("\r") == _SEP:
            sep_lines.append(i)
    if hits:
        hits.extend((i, "separator") for i in sep_lines)
        hits.sort()
    return hits


def _tracked_files():
    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "ls-files"],
            capture_output=True, text=True, timeout=30)
        if out.returncode == 0 and out.stdout.strip():
            return [os.path.join(ROOT, p)
                    for p in out.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError):
        pass
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        files.extend(os.path.join(dirpath, f) for f in filenames)
    return files


def _read_text(path):
    with open(path, "rb") as fh:
        return fh.read().decode("utf-8", errors="replace")


class TestConflictMarkerDetector(unittest.TestCase):
    def test_real_conflict_block_flagged(self):
        text = "\n".join([
            "x = 1", _OPEN + " HEAD", "x = 2", _SEP,
            "x = 3", _CLOSE + " branch", "y = 4"])
        kinds = [k for _, k in find_conflict_markers(text)]
        self.assertEqual(kinds, ["open", "separator", "close"])

    def test_diff3_base_marker_flagged(self):
        text = _OPEN + " HEAD\na\n" + _BASE + " base\nb\n" \
            + _SEP + "\nc\n" + _CLOSE + " other"
        kinds = [k for _, k in find_conflict_markers(text)]
        self.assertEqual(
            kinds, ["open", "base", "separator", "close"])

    def test_setext_heading_not_flagged(self):
        self.assertEqual(
            find_conflict_markers("標題\n" + _SEP + "\n內文"), [])

    def test_separator_in_string_not_flagged(self):
        text = 'banner = "' + _SEP + '"\nprint(banner)'
        self.assertEqual(find_conflict_markers(text), [])
        text = "# " + _SEP + "\n# 區段\nx = 1"
        self.assertEqual(find_conflict_markers(text), [])

    def test_longer_runs_not_flagged(self):
        # 8 個以上重複字元是分隔線/裝飾，不是 git 標記
        text = ("<" * 8) + "\n" + ("=" * 40) + "\n" + (">" * 8)
        self.assertEqual(find_conflict_markers(text), [])


class TestRepoIntegrity(unittest.TestCase):
    def test_no_conflict_markers_in_tracked_files(self):
        bad = []
        for path in _tracked_files():
            if os.path.splitext(path)[1].lower() not in _TEXT_EXTS:
                continue
            if not os.path.isfile(path):
                continue
            for lineno, kind in find_conflict_markers(
                    _read_text(path)):
                bad.append("%s:%d %s" % (
                    os.path.relpath(path, ROOT), lineno, kind))
        self.assertEqual(bad, [],
                         "殘留 merge 衝突標記:\n" + "\n".join(bad))

    def test_all_python_files_parse(self):
        bad = []
        count = 0
        for path in _tracked_files():
            if not path.endswith(".py") or not os.path.isfile(path):
                continue
            count += 1
            try:
                ast.parse(_read_text(path), path)
            except SyntaxError as exc:
                bad.append("%s:%s %s" % (
                    os.path.relpath(path, ROOT),
                    exc.lineno, exc.msg))
        self.assertGreater(count, 100)
        self.assertEqual(bad, [],
                         "Python 語法錯誤:\n" + "\n".join(bad))


_ENTRY_MODULES = [
    "ladder_sandbox", "module_2_simulator", "alphazero_search",
    "invariant_audit", "sandbox_replay", "shared_model",
    "lethal", "win_planning", "config", "startup_check",
    "launcher", "control_panel", "targeted_training",
    "league_training",
]

_SMOKE_PRELUDE = (
    "import sys, types\n"
    "for _n in ('cv2', 'httpx', 'imagehash', 'keyboard',\n"
    "           'PyQt6', 'PyQt6.QtWidgets', 'PyQt6.QtCore',\n"
    "           'PyQt6.QtGui'):\n"
    "    sys.modules.setdefault(_n, types.ModuleType(_n))\n"
    "_p = types.ModuleType('pydantic')\n"
    "_p.BaseModel = object\n"
    "_p.Field = lambda *a, **k: None\n"
    "sys.modules.setdefault('pydantic', _p)\n"
    "sys.path.insert(0, %r)\n"
    % os.path.join(ROOT, "sv_ai_v2"))


class TestEntryModuleImportSmoke(unittest.TestCase):
    def test_entry_modules_import(self):
        code = _SMOKE_PRELUDE + "".join(
            "import %s\n" % m for m in _ENTRY_MODULES) \
            + "print('SMOKE_OK')\n"
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True,
            text=True, timeout=120, cwd=ROOT)
        self.assertEqual(
            proc.returncode, 0,
            "入口模組 import 失敗:\n" + proc.stdout[-2000:]
            + proc.stderr[-2000:])
        self.assertIn("SMOKE_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
