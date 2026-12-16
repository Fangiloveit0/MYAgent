"""線AV254：UI 沙盒設定保存/還原 + 回放尺寸保存稽核。

- 沙盒參數原寫死預設（8/6/10/自動/模型），重開 UI 全遺失；
  改 QSettings 保存、建構還原、啟動/重設/關閉保存。
- 保存值損壞逐欄退預設，不整組丟棄。
- 回放尺寸原只夾下限、字串格式解析錯誤；補上限與解析。
執行：python3 -m unittest tests.test_line_av254 -v
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
import control_panel as cp  # noqa: E402


class FakeSettings:
    store = {}

    def __init__(self, org, app):
        self.org, self.app = org, app

    def value(self, key):
        return self.store.get(key)

    def setValue(self, key, value):
        self.store[key] = value

    def sync(self):
        pass


class TestSanitizeSandboxParams(unittest.TestCase):
    def test_valid_roundtrip(self):
        raw = {"hours": "12.5", "games_per_agent": "4",
               "agents_per_class": "20", "workers": "8",
               "policy": "貪婪",
               "sandbox_mode": "主流專用（僅14套主流）",
               "copies_per_deck": "15"}
        self.assertEqual(cp.sanitize_sandbox_params(raw), raw)

    def test_invalid_fields_fall_back_individually(self):
        out = cp.sanitize_sandbox_params(
            {"hours": "abc", "games_per_agent": "0",
             "agents_per_class": "999", "workers": "x",
             "policy": "???"})
        self.assertEqual(out, cp.SANDBOX_PARAMS_DEFAULTS)
        out = cp.sanitize_sandbox_params(
            {"hours": "-1", "agents_per_class": "20"})
        self.assertEqual(out["hours"], "8")
        self.assertEqual(out["agents_per_class"], "20")

    def test_none_and_workers_value_forms(self):
        self.assertEqual(cp.sanitize_sandbox_params(None),
                         cp.SANDBOX_PARAMS_DEFAULTS)
        self.assertEqual(
            cp.sanitize_sandbox_params({"workers": -1})["workers"],
            "自動")
        self.assertEqual(
            cp.sanitize_sandbox_params(
                {"policy": "heuristic"})["policy"], "貪婪")


class TestSandboxParamsPersistence(unittest.TestCase):
    def setUp(self):
        FakeSettings.store = {}
        self._orig = cp.QSettings
        cp.QSettings = FakeSettings
        self.panel = types.SimpleNamespace(
            sandbox_hours_edit=types.SimpleNamespace(
                text=lambda: "12"),
            sandbox_games_edit=types.SimpleNamespace(
                text=lambda: "4"),
            sandbox_agents_edit=types.SimpleNamespace(
                text=lambda: "20"),
            sandbox_workers_widget=types.SimpleNamespace(
                currentText=lambda: "8"),
            sandbox_policy_widget=types.SimpleNamespace(
                currentText=lambda: "貪婪"))
        # 綁定真方法到假 panel
        self.panel._ui_settings = cp.ControlPanel._ui_settings
        for name in ("_load_sandbox_params",
                     "_current_sandbox_params",
                     "_save_sandbox_params"):
            setattr(self.panel, name,
                    getattr(cp.ControlPanel, name).__get__(
                        self.panel))

    def tearDown(self):
        cp.QSettings = self._orig

    def test_save_then_load(self):
        self.assertTrue(self.panel._save_sandbox_params())
        loaded = self.panel._load_sandbox_params()
        self.assertEqual(loaded, {
            "hours": "12", "games_per_agent": "4",
            "agents_per_class": "20", "workers": "8",
            "policy": "貪婪",
            "sandbox_mode": "一般（主流+變體演化）",
            "copies_per_deck": "10"})

    def test_load_defaults_when_nothing_saved(self):
        self.assertEqual(self.panel._load_sandbox_params(),
                         cp.SANDBOX_PARAMS_DEFAULTS)

    def test_reset_defaults_persist(self):
        self.panel._save_sandbox_params()
        self.panel._save_sandbox_params(
            cp.SANDBOX_PARAMS_DEFAULTS)
        self.assertEqual(self.panel._load_sandbox_params(),
                         cp.SANDBOX_PARAMS_DEFAULTS)

    def test_no_qsettings_is_noop(self):
        cp.QSettings = None
        self.assertFalse(self.panel._save_sandbox_params())
        self.assertEqual(self.panel._load_sandbox_params(),
                         cp.SANDBOX_PARAMS_DEFAULTS)


class TestReplaySizePersistence(unittest.TestCase):
    def test_clamp_upper_bound(self):
        self.assertEqual(
            cp.clamp_replay_dialog_size(9999, 9999),
            cp.REPLAY_DIALOG_MAX_SIZE)
        self.assertEqual(
            cp.clamp_replay_dialog_size(
                1920, 1080, max_width=1366, max_height=728),
            (1366, 728))
        self.assertEqual(cp.clamp_replay_dialog_size(100, 100),
                         (640, 480))

    def test_parse_forms(self):
        self.assertEqual(cp.parse_replay_dialog_size("1200x800"),
                         (1200, 800))
        self.assertEqual(cp.parse_replay_dialog_size([1200, 800]),
                         (1200, 800))
        self.assertEqual(
            cp.parse_replay_dialog_size(
                {"width": 1200, "height": 800}), (1200, 800))
        qsize = types.SimpleNamespace(
            width=lambda: 1200, height=lambda: 800)
        self.assertEqual(cp.parse_replay_dialog_size(qsize),
                         (1200, 800))
        self.assertIsNone(cp.parse_replay_dialog_size("junk"))
        self.assertIsNone(cp.parse_replay_dialog_size(None))


if __name__ == "__main__":
    unittest.main()
