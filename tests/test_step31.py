"""Step31 測試：PyInstaller 打包完善 + 首次執行引導。

涵蓋：sv_ai_v2.spec（onedir/datas/hiddenimports/collect_all/
excludes）、build_exe.bat（CRLF、中文提示、PyInstaller 未安裝
自動 pip install、產出路徑提示、資源複製、首次四步）、
startup_check（ensure_data_dirs 目錄建立/失敗不崩潰、
command_prefix exe/python 版、first_run_guide 順序與略過已
就緒步驟、check/format 整合）、config.resource_path fallback、
main --mode compile 入口與 compile resolve_provider/回傳值、
README/PACKAGING 打包章節。
執行：python3 tests/test_step31.py（在 step31/ 目錄下）
實際打包需 Windows 實機驗證，本環境只驗規格與引導邏輯。
"""
import json
import os
import sys
import tempfile
import types
import unittest

SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))
ROOT = os.path.abspath(os.path.join(SRC, ".."))
sys.path.insert(0, SRC)

# pydantic stub（比照 test_step11 起的既有模式）：本環境未裝
# pydantic，compile_effects_llm import 需要 BaseModel/Field。
if "pydantic" not in sys.modules:
    try:
        import pydantic  # noqa: F401
    except ImportError:
        _pydantic = types.ModuleType("pydantic")

        class _BaseModel:
            def __init__(self, **kw):
                for k, v in kw.items():
                    setattr(self, k, v)

        _pydantic.BaseModel = _BaseModel
        _pydantic.Field = lambda default=None, **k: default
        sys.modules["pydantic"] = _pydantic

import startup_check  # noqa: E402
from startup_check import (check_startup, command_prefix,  # noqa: E402
                           ensure_data_dirs, first_run_guide,
                           format_startup_report, run_startup_check)
from config import resource_path  # noqa: E402


def _read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


class TestSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = _read(SRC, "sv_ai_v2.spec")

    def test_onedir_console(self):
        self.assertIn("exclude_binaries=True", self.spec)
        self.assertIn("COLLECT(", self.spec)
        self.assertIn('name="sv_ai_v2"', self.spec)
        self.assertIn("console=True", self.spec)
        self.assertIn("upx=False", self.spec)
        self.assertIn('"main.py"', self.spec)

    def test_datas_readonly_resources(self):
        for name in ("meta_decks", "examples", "README.md",
                     "PACKAGING.md"):
            self.assertIn(name, self.spec)
        # data/ 不打包（使用者資料寫 exe 旁）
        self.assertNotIn('("data"', self.spec)
        self.assertNotIn('"cards.json"', self.spec)

    def test_hiddenimports_actual_imports(self):
        for name in (
                # 本專案延遲 import 模組
                "bench", "build_meta", "class_icon",
                "compile_effects_llm", "curriculum", "explain",
                "ismcts_config", "launcher", "match_log",
                "match_report", "module_1_database",
                "module_2_simulator", "module_3_belief_tracker",
                "module_4_brain", "module_5_perception",
                "module_6_overlay", "module_7_calibrator",
                "mulligan", "startup_check", "token_stats",
                "tracker_panel", "train_eval",
                # 第三方實際 import
                "torch", "torch.nn", "numpy", "cv2", "PIL",
                "imagehash", "PyQt6.QtCore", "PyQt6.QtWidgets",
                "dxcam", "keyboard", "rapidocr_onnxruntime",
                "onnxruntime", "httpx", "playwright.sync_api",
                "pydantic", "google.genai", "openai"):
            self.assertIn(f'"{name}"', self.spec, name)

    def test_no_unused_tkinter_easyocr(self):
        # 實際未使用：tkinter 排除、easyocr 不列 hiddenimports
        self.assertIn('"tkinter"', self.spec.split("excludes=")[1])
        self.assertNotIn('"easyocr"', self.spec)

    def test_collect_all_models_and_driver(self):
        self.assertIn("collect_all", self.spec)
        self.assertIn('"rapidocr_onnxruntime"', self.spec)
        self.assertIn('"playwright"', self.spec)
        self.assertIn("collect_submodules", self.spec)

    def test_all_local_modules_covered(self):
        # sv_ai_v2/ 下每個 .py（除入口 main）都應在 hiddenimports
        for fn in os.listdir(SRC):
            if fn.endswith(".py") and fn != "main.py":
                self.assertIn(f'"{fn[:-3]}"', self.spec, fn)


class TestBuildExeBat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SRC, "build_exe.bat"), "rb") as f:
            cls.raw = f.read()
        cls.bat = cls.raw.decode("utf-8")

    def test_crlf_and_chcp(self):
        self.assertEqual(self.raw.count(b"\n"),
                         self.raw.count(b"\r\n"))
        self.assertIn("chcp 65001", self.bat)
        self.assertIn('cd /d "%~dp0"', self.bat)

    def test_pyinstaller_check_then_auto_install(self):
        check = self.bat.index("python -m PyInstaller --version")
        install = self.bat.index(
            "pip install -r requirements-build.txt")
        self.assertLess(check, install)
        self.assertIn("PyInstaller not installed, installing automatically", self.bat)
        self.assertIn("PyInstaller already installed, skipping install", self.bat)

    def test_deps_check_then_install(self):
        self.assertIn("import torch, PyQt6, cv2", self.bat)
        self.assertIn("pip install -r requirements.txt", self.bat)
        self.assertIn("Runtime dependencies already complete, skipping install", self.bat)

    def test_build_and_verify_output(self):
        self.assertIn(
            "python -m PyInstaller --noconfirm --clean sv_ai_v2.spec",
            self.bat)
        self.assertIn('if not exist "dist\\sv_ai_v2\\sv_ai_v2.exe"',
                      self.bat)
        self.assertIn("Packaging complete", self.bat)
        self.assertIn("%CD%\\dist\\sv_ai_v2\\sv_ai_v2.exe", self.bat)
        self.assertIn("not only the exe", self.bat)
        self.assertIn("pause", self.bat)

    def test_resources_and_data_dirs(self):
        self.assertIn('xcopy /E /I /Y "meta_decks" '
                      '"dist\\sv_ai_v2\\meta_decks"', self.bat)
        self.assertIn('xcopy /E /I /Y "examples" '
                      '"dist\\sv_ai_v2\\examples"', self.bat)
        self.assertIn("dist\\sv_ai_v2\\data\\decks", self.bat)
        self.assertIn("dist\\sv_ai_v2\\data\\class_icons", self.bat)

    def test_first_run_four_steps_in_order(self):
        cmds = ["--mode crawl", "--mode compile --provider local",
                "--mode build-meta", "--mode import-deck"]
        positions = [self.bat.index(c) for c in cmds]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("sv_ai_v2.exe --mode crawl", self.bat)


class TestEnsureDataDirs(unittest.TestCase):
    def test_creates_tree_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "data")
            printed = []
            info = ensure_data_dirs(data, print_fn=printed.append)
            self.assertTrue(info["ok"])
            self.assertEqual(len(info["created"]), 3)
            for sub in ("", "decks", "class_icons"):
                self.assertTrue(os.path.isdir(os.path.join(data, sub)))
            self.assertTrue(any("首次執行" in p for p in printed))
            # 第二次不重複建立、不印訊息
            printed.clear()
            info2 = ensure_data_dirs(data, print_fn=printed.append)
            self.assertTrue(info2["ok"])
            self.assertEqual(info2["created"], [])
            self.assertEqual(printed, [])

    def test_failure_no_crash(self):
        with tempfile.TemporaryDirectory() as d:
            blocker = os.path.join(d, "data")
            with open(blocker, "w") as f:  # 檔案佔用 data 路徑
                f.write("x")
            printed = []
            info = ensure_data_dirs(blocker, print_fn=printed.append)
            self.assertFalse(info["ok"])
            self.assertTrue(info["error"])
            self.assertTrue(any("可寫入" in p for p in printed))

    def test_silent_print_fn_none(self):
        with tempfile.TemporaryDirectory() as d:
            info = ensure_data_dirs(os.path.join(d, "data"),
                                    print_fn=None)
            self.assertTrue(info["ok"])


class TestCommandPrefixAndGuide(unittest.TestCase):
    def test_prefix_python_and_exe(self):
        self.assertEqual(command_prefix(frozen=False),
                         "python main.py")
        self.assertEqual(
            command_prefix(frozen=True,
                           executable=r"C:\sv_ai_v2\sv_ai_v2.exe"),
            "sv_ai_v2.exe")
        self.assertEqual(command_prefix(frozen=True, executable=""),
                         "sv_ai_v2.exe")

    def test_guide_all_missing_order_python(self):
        text = "\n".join(first_run_guide())
        cmds = ["python main.py --mode crawl",
                "python main.py --mode compile --provider local",
                "python main.py --mode build-meta",
                "python main.py --mode import-deck"]
        positions = [text.index(c) for c in cmds]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("不會崩潰", text)

    def test_guide_all_missing_exe(self):
        text = "\n".join(first_run_guide(
            frozen=True, executable=r"C:\x\sv_ai_v2.exe"))
        self.assertIn("sv_ai_v2.exe --mode crawl", text)
        self.assertIn("sv_ai_v2.exe --mode compile", text)
        self.assertNotIn("python main.py", text)

    def _results(self, d, cards=False, meta=False, deck=False):
        paths = {}
        if cards:
            paths["cards_path"] = os.path.join(d, "cards.json")
            json.dump({"1": {}}, open(paths["cards_path"], "w"))
        else:
            paths["cards_path"] = os.path.join(d, "nope.json")
        if meta:
            paths["meta_path"] = os.path.join(d, "meta.json")
            json.dump({"5": []}, open(paths["meta_path"], "w"))
        else:
            paths["meta_path"] = os.path.join(d, "nope2.json")
        decks = os.path.join(d, "decks")
        os.makedirs(decks, exist_ok=True)
        if deck:
            json.dump(["1"], open(os.path.join(decks, "d.json"), "w"))
        paths["decks_dir"] = decks
        paths["weights_path"] = os.path.join(d, "w.pt")
        return check_startup(**paths)

    def test_guide_skips_ready_steps(self):
        with tempfile.TemporaryDirectory() as d:
            # 只缺牌組：只列 import-deck
            text = "\n".join(first_run_guide(
                self._results(d, cards=True, meta=True)))
            self.assertIn("--mode import-deck", text)
            self.assertNotIn("--mode crawl", text)
            self.assertNotIn("--mode compile", text)
            self.assertNotIn("--mode build-meta", text)
            # 只缺 cards：crawl + compile，不列 meta/deck
            text = "\n".join(first_run_guide(
                self._results(d, meta=True, deck=True)))
            self.assertIn("--mode crawl", text)
            self.assertIn("--mode compile", text)
            self.assertNotIn("--mode build-meta", text)
            self.assertNotIn("--mode import-deck", text)
            # 全就緒（權重缺不觸發首次引導）
            self.assertEqual(first_run_guide(
                self._results(d, cards=True, meta=True, deck=True)), [])

    def test_check_fix_prefix_exe(self):
        with tempfile.TemporaryDirectory() as d:
            results = check_startup(
                cards_path=os.path.join(d, "c.json"),
                meta_path=os.path.join(d, "m.json"),
                decks_dir=os.path.join(d, "decks"),
                weights_path=os.path.join(d, "w.pt"),
                frozen=True, executable="sv_ai_v2.exe")
            for r in results:
                self.assertTrue(r["fix"].startswith("sv_ai_v2.exe "),
                                r["fix"])
            self.assertEqual([r["key"] for r in results],
                             ["cards", "meta", "deck", "weights"])

    def test_format_report_includes_guide(self):
        with tempfile.TemporaryDirectory() as d:
            results = self._results(d)
            text = "\n".join(format_startup_report(results))
            self.assertIn("首次資料準備引導", text)
            self.assertIn("--mode compile --provider local", text)
            self.assertIn("降級啟動", text)
            self.assertIn("降級模式", text)  # Step16 警示保留

    def test_run_startup_check_creates_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            decks = os.path.join(d, "data", "decks")
            printed = []
            results = run_startup_check(
                cards_path=os.path.join(d, "data", "cards.json"),
                meta_path=os.path.join(d, "data", "meta.json"),
                decks_dir=decks,
                weights_path=os.path.join(d, "data", "w.pt"),
                print_fn=printed.append)
            self.assertEqual(len(results), 4)
            self.assertTrue(os.path.isdir(decks))
            self.assertTrue(os.path.isdir(
                os.path.join(d, "data", "class_icons")))
            self.assertTrue(any("首次資料準備引導" in p
                                for p in printed))


class TestResourcePath(unittest.TestCase):
    def test_prefers_base_then_meipass_then_default(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "exe_dir")
            mei = os.path.join(d, "_internal")
            os.makedirs(os.path.join(mei, "meta_decks"))
            # exe 旁沒有 -> 退回 _MEIPASS datas
            self.assertEqual(
                resource_path("meta_decks", base=base, meipass=mei),
                os.path.join(mei, "meta_decks"))
            # exe 旁有 -> 優先 exe 旁
            os.makedirs(os.path.join(base, "meta_decks"))
            self.assertEqual(
                resource_path("meta_decks", base=base, meipass=mei),
                os.path.join(base, "meta_decks"))
            # 都沒有 -> 回 exe 旁預設（錯誤訊息指向可補放位置）
            self.assertEqual(
                resource_path("examples", "nai_deck.txt",
                              base=base, meipass=mei),
                os.path.join(base, "examples", "nai_deck.txt"))

    def test_build_meta_uses_resource_path(self):
        src = _read(SRC, "build_meta.py")
        self.assertIn('resource_path("meta_decks")', src)
        self.assertNotIn("os.path.dirname(os.path.abspath(__file__))",
                         src)


class TestCompileMode(unittest.TestCase):
    def test_main_has_compile_mode(self):
        src = _read(SRC, "main.py")
        self.assertIn('"compile"', src)
        self.assertIn('"--provider"', src)
        self.assertIn("batch_compile_database", src)
        self.assertIn("ensure_data_dirs()", src)

    def test_resolve_provider_fallback(self):
        from compile_effects_llm import resolve_provider
        self.assertEqual(resolve_provider("local", environ={}),
                         "local")
        self.assertEqual(resolve_provider("gemini", environ={}),
                         "local")
        self.assertEqual(
            resolve_provider("gemini",
                             environ={"GEMINI_API_KEY": "x"}),
            "gemini")
        self.assertEqual(resolve_provider("openai", environ={}),
                         "local")

    def test_batch_compile_missing_cards_returns_false(self):
        import compile_effects_llm as comp
        old = comp.CARDS_DB_PATH
        try:
            with tempfile.TemporaryDirectory() as d:
                comp.CARDS_DB_PATH = os.path.join(d, "cards.json")
                self.assertFalse(comp.batch_compile_database(
                    "local", "m", 1, False, 25))
        finally:
            comp.CARDS_DB_PATH = old


class TestDocs(unittest.TestCase):
    def test_readme_packaging_chapter(self):
        readme = _read(SRC, "README.md")
        self.assertIn("## 打包成 exe", readme)
        self.assertIn("build_exe.bat", readme)
        self.assertIn("dist\\sv_ai_v2\\sv_ai_v2.exe --mode live",
                      readme)
        self.assertIn("--mode compile", readme)
        root = _read(ROOT, "README.md")
        self.assertIn("打包成 exe", root)
        self.assertIn("build_exe.bat", root)

    def test_packaging_md_updated(self):
        pkg = _read(SRC, "PACKAGING.md")
        self.assertIn("未實機驗證", pkg)
        self.assertIn("自動安裝", pkg)
        self.assertIn("collect_all", pkg)
        self.assertIn("--mode compile --provider local", pkg)
        self.assertIn("ensure_data_dirs", pkg)
        # 首次四步順序
        cmds = ["--mode crawl", "--mode compile",
                "--mode build-meta", "--mode import-deck"]
        positions = [pkg.index(c) for c in cmds]
        self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main(verbosity=2)
