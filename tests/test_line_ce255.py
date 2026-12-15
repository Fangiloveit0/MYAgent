"""線CE255：其他 JSON 設定/狀態 BOM 載入稽核。

Windows 記事本手改 JSON 常加 UTF-8 BOM；原各載入點 encoding="utf-8"
使 json.load 拋 Unexpected UTF-8 BOM，設定靜默回預設/None/{}（selected
回 None 還變全選語意、train_state 步數遺失）。修：讀取改 utf-8-sig
（無 BOM 行為不變）；損壞檔維持既有降級不崩。
"""
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
for _name in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

import calibration  # noqa: E402
import config  # noqa: E402
import io_utils  # noqa: E402
import ladder_sandbox  # noqa: E402
import model_registry  # noqa: E402
import overnight_training  # noqa: E402
import shared_model  # noqa: E402
import startup_check  # noqa: E402

BOM = b"\xef\xbb\xbf"


def _write(base, rel, obj, bom=True):
    path = os.path.join(base, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        if bom:
            f.write(BOM)
        f.write(json.dumps(obj).encode("utf-8"))
    return path


class TestBomConfigLoad(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_overlay_bom_keeps_values(self):
        p = _write(self.d, "ov.json", {"font_size": 14})
        self.assertEqual(config.load_overlay_config(p)["font_size"], 14)

    def test_io_utils_bom_main_and_backup(self):
        p = _write(self.d, "a.json", {"x": 1})
        self.assertEqual(io_utils.read_json_with_backup(p),
                         ({"x": 1}, "main"))
        with open(p, "wb") as f:
            f.write(b"{damaged")
        _write(self.d, "a.json.bak", {"x": 2})
        self.assertEqual(io_utils.read_json_with_backup(p),
                         ({"x": 2}, "backup"))

    def test_state_loaders_bom(self):
        _write(self.d, shared_model.TRAIN_STATE_REL,
               {"total_steps": 123})
        self.assertEqual(
            shared_model.load_train_state(self.d)["total_steps"], 123)
        _write(self.d, os.path.relpath(
            overnight_training.state_path(self.d), self.d),
            {"rounds_completed": 3, "history": [1]})
        state = overnight_training.load_state(self.d)
        self.assertEqual(state["rounds_completed"], 3)
        self.assertEqual(state["history"], [1])
        _write(self.d, os.path.relpath(
            ladder_sandbox.selected_meta_path(self.d), self.d),
            {"selected_slugs": ["abc"]})
        self.assertEqual(ladder_sandbox.load_selected_meta(self.d),
                         {"abc"})
        _write(self.d, os.path.relpath(
            ladder_sandbox.selected_user_decks_path(self.d), self.d),
            {"selected_names": ["deckA"]})
        self.assertEqual(
            ladder_sandbox.load_selected_user_decks(self.d), {"deckA"})
        _write(self.d, os.path.relpath(
            ladder_sandbox.state_path(self.d), self.d),
            {"agents": [{"name": "a"}]})
        self.assertIsNotNone(ladder_sandbox.load_state(self.d))

    def test_registry_calibration_startup_bom(self):
        with open(os.path.join(self.d, "custom.pt"), "wb") as f:
            f.write(b"x")
        _write(self.d, model_registry.SANDBOX_SELECTED_REL,
               {"weights_path": "custom.pt"})
        self.assertTrue(model_registry.load_sandbox_selected_model(
            self.d).endswith("custom.pt"))
        p = _write(self.d, "cal.json",
                   {"method": "platt", "n_samples": 999,
                    "params": {"a": 1.0, "b": 0.0}})
        self.assertIsNotNone(calibration.load_calibration(p))
        p = _write(self.d, "s.json", {"x": 2})
        self.assertEqual(startup_check._load_json(p), {"x": 2})

    def test_damaged_still_degrades_and_plain_unchanged(self):
        p = os.path.join(self.d, "bad.json")
        with open(p, "wb") as f:
            f.write(BOM + b"{not json")
        self.assertEqual(config.load_overlay_config(p),
                         config.default_overlay_config())
        self.assertIsNone(startup_check._load_json(p))
        p = _write(self.d, "plain.json", {"font_size": 12}, bom=False)
        self.assertEqual(config.load_overlay_config(p)["font_size"], 12)


if __name__ == "__main__":
    unittest.main()
