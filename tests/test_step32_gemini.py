"""Step32 測試：Gemini 審查 Step31 採納項（子任務 C）。

涵蓋 G1（build_exe.bat 重打包前備份 dist data、打包後合併回
較新者勝、CRLF 中文提示）、G3（startup_check 抽檢 compiled_v2，
未編譯 guide 只列 compile）、G4（compile workers/save-interval
<=0 clamp、全失敗回 False、provider 預設文件化）、G6 修正
（chromium.launch 未捕捉處友善失敗：crawl 退種子/保留既有、
build_meta fetch 回 {}）、G8 修正（spec 防禦性
collect_dynamic_libs(onnxruntime)）、S1（build_meta draft 缺失
不 traceback、檔案級 resource_path）、S2（bat copy 查
errorlevel）。S3（main 延遲 import）經評估非低風險未實作：
module_3/6 頂層即 import PyQt6、module_4 import torch、
module_5 import cv2/rapidocr，只延遲 keyboard/PyQt6 無法使
compile/crawl 脫離 UI 依賴，全面延遲需改所有 mode 派發。
執行：python3 tests/test_step32_gemini.py（在 step32/ 目錄下）
"""
import contextlib
import inspect
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest

SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))
sys.path.insert(0, SRC)


def _install_stubs():
    """比照既有測試：本環境未裝 cv2/httpx/imagehash/pydantic。"""
    for name in ("cv2", "httpx", "imagehash"):
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            if name == "httpx":
                class _Client:
                    def __init__(self, *a, **k):
                        pass

                    def __enter__(self):
                        return self

                    def __exit__(self, *a):
                        return False

                mod.Client = _Client
                mod.get = lambda *a, **k: None
            elif name == "imagehash":
                mod.phash = lambda img, hash_size=8: None
                mod.hex_to_hash = lambda h: None
            sys.modules[name] = mod
    if "pydantic" not in sys.modules:
        try:
            import pydantic  # noqa: F401
        except ImportError:
            mod = types.ModuleType("pydantic")

            class _BaseModel:
                def __init__(self, **kw):
                    for k, v in kw.items():
                        setattr(self, k, v)

            mod.BaseModel = _BaseModel
            mod.Field = lambda default=None, **k: default
            sys.modules["pydantic"] = mod


_install_stubs()

import build_meta as bm  # noqa: E402
import compile_effects_llm as comp  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from startup_check import (check_startup, first_run_guide,  # noqa: E402
                           format_startup_report)


def _read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as f:
        return f.read()


def _capture(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


class _FakeLaunchFailPlaywright:
    """sync_playwright 替身：chromium.launch 拋未安裝例外。"""

    class _Chromium:
        def launch(self, **kwargs):
            raise RuntimeError(
                "Executable doesn't exist at "
                "/home/user/.cache/ms-playwright/chromium")

    def __enter__(self):
        return types.SimpleNamespace(chromium=self._Chromium())

    def __exit__(self, *args):
        return False


@contextlib.contextmanager
def _playwright_launch_fails():
    saved = {k: sys.modules.get(k)
             for k in ("playwright", "playwright.sync_api")}
    pkg = types.ModuleType("playwright")
    sync_api = types.ModuleType("playwright.sync_api")
    sync_api.sync_playwright = _FakeLaunchFailPlaywright
    pkg.sync_api = sync_api
    sys.modules["playwright"] = pkg
    sys.modules["playwright.sync_api"] = sync_api
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class TestG1S2BuildExeBat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SRC, "build_exe.bat"), "rb") as f:
            cls.raw = f.read()
        cls.bat = cls.raw.decode("utf-8")

    def test_crlf_and_notices(self):  # Step37C: bat 純 ASCII 英文提示
        self.assertEqual(self.raw.count(b"\n"),
                         self.raw.count(b"\r\n"))
        self.assertIn("chcp 65001", self.bat)
        self.assertIn("repackaging first backs up data accumulated in the dist copy", self.bat)
        self.assertIn("Nothing is deleted", self.bat)

    def test_backup_before_pyinstaller_restore_after(self):
        backup = self.bat.index(
            'robocopy "dist\\sv_ai_v2\\data" '
            '"dist_data_backup\\data"')
        build = self.bat.index(
            "python -m PyInstaller --noconfirm --clean sv_ai_v2.spec")
        restore = self.bat.index(
            'robocopy "dist_data_backup\\data" '
            '"dist\\sv_ai_v2\\data"')
        self.assertLess(backup, build)
        self.assertLess(build, restore)
        # 較新者勝（/XO）雙向合併、失敗保留備份（errorlevel 8）
        self.assertIn("/E /XO", self.bat)
        self.assertGreaterEqual(self.bat.count("if errorlevel 8 "
                                               "goto :fail"), 2)
        self.assertIn("Merging back the dist data backed up before packaging, newer file wins",
                      self.bat)
        self.assertIn("dist data merged back, backup cleared", self.bat)
        # 備份前不刪舊備份（上次失敗時可能是唯一副本）
        backup_block = self.bat[backup - 400:backup]
        self.assertNotIn('rmdir /s /q "dist_data_backup"',
                         backup_block)

    def test_s2_copy_errorlevel(self):
        for name in ("README.md", "PACKAGING.md"):
            pattern = (r'copy /Y "' + re.escape(name) +
                       r'" "dist\\sv_ai_v2\\' + re.escape(name) +
                       r'" >nul\r?\nif errorlevel 1 goto :fail')
            self.assertRegex(self.bat, pattern, name)

    def test_first_run_guidance_checks_final_dist_cards(self):
        # 合併回後以 dist 實際 cards.json 判定是否需首次四步
        self.assertIn(
            'if not exist "dist\\sv_ai_v2\\data\\cards.json" (',
            self.bat)
        cmds = ["--mode crawl", "--mode compile --provider local",
                "--mode build-meta", "--mode import-deck"]
        positions = [self.bat.index(c) for c in cmds]
        self.assertEqual(positions, sorted(positions))


class TestG3StartupCompileCheck(unittest.TestCase):
    def _check(self, d, cards):
        cards_path = os.path.join(d, "cards.json")
        if cards is not None:
            with open(cards_path, "w", encoding="utf-8") as f:
                json.dump(cards, f)
        meta_path = os.path.join(d, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"5": []}, f)
        decks = os.path.join(d, "decks")
        os.makedirs(decks, exist_ok=True)
        with open(os.path.join(decks, "d.json"), "w") as f:
            json.dump(["1"], f)
        weights = os.path.join(d, "w.pt")
        with open(weights, "wb") as f:
            f.write(b"x")
        return check_startup(cards_path=cards_path,
                             meta_path=meta_path, decks_dir=decks,
                             weights_path=weights)

    def test_uncompiled_cards_guide_compile_only(self):
        with tempfile.TemporaryDirectory() as d:
            results = self._check(d, {
                "1": {"name": "甲", "cost": 1},
                "2": {"name": "乙", "cost": 2},
            })
            by_key = {r["key"]: r for r in results}
            self.assertTrue(by_key["cards"]["ok"])
            self.assertIn("compile", by_key)
            self.assertFalse(by_key["compile"]["ok"])
            self.assertIn("已編譯 0/2 張", by_key["compile"]["detail"])
            self.assertEqual(
                by_key["compile"]["fix"],
                "python main.py --mode compile --provider local")
            guide = "\n".join(first_run_guide(results))
            self.assertIn("--mode compile --provider local", guide)
            self.assertNotIn("--mode crawl", guide)
            self.assertNotIn("--mode build-meta", guide)
            self.assertNotIn("--mode import-deck", guide)
            report = "\n".join(format_startup_report(results))
            self.assertIn("compiled_v2", report)
            self.assertIn("降級模式", report)

    def test_partially_compiled_flagged_with_ratio(self):
        with tempfile.TemporaryDirectory() as d:
            results = self._check(d, {
                "1": {"name": "甲", "compiled_v2": True},
                "2": {"name": "乙"},
            })
            compile_items = [r for r in results
                             if r["key"] == "compile"]
            self.assertEqual(len(compile_items), 1)
            self.assertIn("已編譯 1/2 張",
                          compile_items[0]["detail"])

    def test_fully_compiled_no_compile_item(self):
        with tempfile.TemporaryDirectory() as d:
            results = self._check(d, {
                "1": {"name": "甲", "compiled_v2": True},
                "2": {"name": "乙", "compiled_v2": True},
            })
            self.assertEqual([r["key"] for r in results],
                             ["cards", "meta", "deck", "weights"])
            self.assertTrue(all(r["ok"] for r in results))
            self.assertEqual(first_run_guide(results), [])

    def test_missing_cards_no_compile_item_but_guide_both(self):
        with tempfile.TemporaryDirectory() as d:
            results = self._check(d, None)
            self.assertNotIn("compile",
                             [r["key"] for r in results])
            guide = "\n".join(first_run_guide(results))
            self.assertIn("--mode crawl", guide)
            self.assertIn("--mode compile", guide)

    def test_empty_shell_cards_not_flagged(self):
        # 佔位空殼條目無辨識欄位，不誤判未編譯（舊格式相容）
        with tempfile.TemporaryDirectory() as d:
            results = self._check(d, {"1": {}, "2": {}})
            self.assertNotIn("compile",
                             [r["key"] for r in results])

    def test_compile_fix_exe_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            cards_path = os.path.join(d, "cards.json")
            with open(cards_path, "w", encoding="utf-8") as f:
                json.dump({"1": {"name": "甲"}}, f)
            results = check_startup(
                cards_path=cards_path,
                meta_path=os.path.join(d, "m.json"),
                decks_dir=os.path.join(d, "decks"),
                weights_path=os.path.join(d, "w.pt"),
                frozen=True, executable=r"C:\x\sv_ai_v2.exe")
            fix = [r["fix"] for r in results
                   if r["key"] == "compile"][0]
            self.assertEqual(
                fix, "sv_ai_v2.exe --mode compile --provider local")


class TestG4CompileGuards(unittest.TestCase):
    def _run_batch(self, d, fake_process, workers, save_interval):
        cards_path = os.path.join(d, "cards.json")
        with open(cards_path, "w", encoding="utf-8") as f:
            json.dump({"1": {"name": "甲"}, "2": {"name": "乙"}}, f)
        old_path = comp.CARDS_DB_PATH
        old_process = comp.process_single_card
        comp.CARDS_DB_PATH = cards_path
        comp.process_single_card = fake_process
        try:
            return _capture(comp.batch_compile_database,
                            "local", "m", workers, False,
                            save_interval)
        finally:
            comp.CARDS_DB_PATH = old_path
            comp.process_single_card = old_process

    def test_clamp_positive(self):
        self.assertEqual(comp._clamp_positive(0, 6), 1)
        self.assertEqual(comp._clamp_positive(-5, 25), 1)
        self.assertEqual(comp._clamp_positive(3, 6), 3)
        self.assertEqual(comp._clamp_positive(None, 6), 6)
        self.assertEqual(comp._clamp_positive("x", 25), 25)

    def test_zero_workers_and_interval_no_crash(self):
        def ok_process(cid, info, provider, model, token_map=None):
            return cid, {**info, "compiled_v2": True}, None

        with tempfile.TemporaryDirectory() as d:
            result, out = self._run_batch(d, ok_process, 0, 0)
            self.assertTrue(result)
            self.assertIn("已自動調整為 workers=1、save-interval=1",
                          out)
            with open(os.path.join(d, "cards.json"),
                      encoding="utf-8") as f:
                saved = json.load(f)
            self.assertTrue(all(c["compiled_v2"]
                                for c in saved.values()))

    def test_negative_values_all_fail_returns_false(self):
        def fail_process(cid, info, provider, model, token_map=None):
            return cid, info, "boom"

        with tempfile.TemporaryDirectory() as d:
            result, out = self._run_batch(d, fail_process, -3, -1)
            self.assertFalse(result)
            self.assertIn("待編譯卡片全數失敗", out)

    def test_partial_failure_returns_true(self):
        def mixed_process(cid, info, provider, model,
                          token_map=None):
            if cid == "1":
                return cid, info, "boom"
            return cid, {**info, "compiled_v2": True}, None

        with tempfile.TemporaryDirectory() as d:
            result, _out = self._run_batch(d, mixed_process, 2, 1)
            self.assertTrue(result)

    def test_provider_default_documented_and_exit_wiring(self):
        main_src = _read(SRC, "main.py")
        self.assertIn("直接執行 ", main_src)
        self.assertIn("compile_effects_llm.py 預設 gemini", main_src)
        # 全失敗回 False -> main compile exit 非 0（既有接線）
        self.assertIn("sys.exit(0 if ok else 1)", main_src)
        comp_src = _read(SRC, "compile_effects_llm.py")
        self.assertIn("main.py --mode compile 預設 local", comp_src)
        self.assertIn("raise SystemExit(0 if ok else 1)", comp_src)


class TestG6ChromiumLaunchFailure(unittest.TestCase):
    def test_crawl_launch_fail_seeds_when_empty(self):
        db = object.__new__(CardDatabase)
        db.cards = {}
        seeded = []
        db.create_starter_seed = lambda: seeded.append(True)
        with _playwright_launch_fails():
            _result, out = _capture(db.crawl_via_playwright)
        self.assertEqual(seeded, [True])
        self.assertIn("無法啟動 Chromium", out)
        self.assertIn("python -m playwright install chromium", out)
        self.assertIn("改用種子卡池", out)

    def test_crawl_launch_fail_keeps_existing_cards(self):
        db = object.__new__(CardDatabase)
        db.cards = {"1": {"name": "既有卡"}}
        seeded = []
        db.create_starter_seed = lambda: seeded.append(True)
        with _playwright_launch_fails():
            _result, out = _capture(db.crawl_via_playwright)
        self.assertEqual(seeded, [])
        self.assertEqual(db.cards, {"1": {"name": "既有卡"}})
        self.assertIn("保留既有卡片庫，不覆寫", out)

    def test_fetch_api_names_launch_fail_returns_empty(self):
        with _playwright_launch_fails():
            result, out = _capture(bm.fetch_api_names, lang="ja")
        self.assertEqual(result, {})
        self.assertIn("無法啟動 Chromium", out)
        self.assertIn("python -m playwright install chromium", out)
        self.assertIn("改以本機對照續行", out)


class TestS1BuildMetaDraft(unittest.TestCase):
    def test_missing_draft_no_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, "meta_archetypes.json")
            result, out = _capture(
                bm.build_meta, offline=True,
                draft_path=os.path.join(d, "nope.json"),
                out_path=out_path,
                cache_path=os.path.join(d, "cache.json"))
            self.assertFalse(result["ok"])
            self.assertTrue(result["problems"])
            self.assertFalse(os.path.exists(out_path))
            self.assertIn("找不到或無法讀取主流構築草稿", out)
            self.assertIn("不要只複製", out)

    def test_corrupt_draft_no_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            draft = os.path.join(d, "draft.json")
            with open(draft, "w", encoding="utf-8") as f:
                f.write("{broken")
            result, _out = _capture(
                bm.build_meta, offline=True, draft_path=draft,
                out_path=os.path.join(d, "out.json"),
                cache_path=os.path.join(d, "cache.json"))
            self.assertFalse(result["ok"])

    def test_file_level_resource_path_falls_back_to_meipass(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "exe_dir")
            mei = os.path.join(d, "internal")
            # exe 旁 meta_decks 目錄存在但缺 draft 檔
            os.makedirs(os.path.join(base, "meta_decks"))
            os.makedirs(os.path.join(mei, "meta_decks"))
            mei_draft = os.path.join(
                mei, "meta_decks", "meta_archetypes_draft.json")
            with open(mei_draft, "w", encoding="utf-8") as f:
                json.dump({}, f)
            self.assertEqual(
                bm.default_draft_path(base=base, meipass=mei),
                mei_draft)
            # exe 旁有檔時優先 exe 旁
            base_draft = os.path.join(
                base, "meta_decks", "meta_archetypes_draft.json")
            with open(base_draft, "w", encoding="utf-8") as f:
                json.dump({}, f)
            self.assertEqual(
                bm.default_draft_path(base=base, meipass=mei),
                base_draft)
            # 皆缺回 exe 旁預設（錯誤訊息指向可補放位置）
            empty_base = os.path.join(d, "empty")
            empty_mei = os.path.join(d, "empty_internal")
            os.makedirs(empty_base)
            os.makedirs(empty_mei)
            self.assertEqual(
                bm.default_draft_path(base=empty_base,
                                      meipass=empty_mei),
                os.path.join(empty_base, "meta_decks",
                             "meta_archetypes_draft.json"))

    def test_default_draft_resolved_at_call_time(self):
        sig = inspect.signature(bm.build_meta)
        self.assertIsNone(sig.parameters["draft_path"].default)
        src = _read(SRC, "build_meta.py")
        self.assertIn('resource_path("meta_decks", '
                      '"meta_archetypes_draft.json"', src)
        # 舊目錄級常數保留相容（test_step31 斷言）
        self.assertIn('resource_path("meta_decks")', src)


class TestG8Spec(unittest.TestCase):
    def test_collect_dynamic_libs_onnxruntime_defensive(self):
        spec = _read(SRC, "sv_ai_v2.spec")
        self.assertIn("collect_dynamic_libs", spec)
        self.assertRegex(
            spec,
            r"try:\s*\n\s*binaries \+= "
            r"collect_dynamic_libs\(\"onnxruntime\"\)\s*\n"
            r"except Exception:\s*\n\s*pass")
        # 不 collect_all onnxruntime（體積/重複，審查建議）
        self.assertNotIn('collect_all("onnxruntime")', spec)
        self.assertNotIn("collect_all('onnxruntime')", spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
