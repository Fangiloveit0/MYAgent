"""Step 15 測試：使用體驗與文件。

執行：python3 tests/test_step15.py（在 step15/ 目錄下）
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))

from startup_check import check_startup, format_startup_report
from class_icon import (load_class_icon_templates, match_class_icon)


class TestStartupCheck(unittest.TestCase):
    def test_all_missing_gives_fix_commands(self):
        with tempfile.TemporaryDirectory() as d:
            results = check_startup(
                cards_path=os.path.join(d, "cards.json"),
                meta_path=os.path.join(d, "meta.json"),
                decks_dir=os.path.join(d, "decks"),
                weights_path=os.path.join(d, "w.pt"))
            self.assertEqual(len(results), 4)
            self.assertTrue(all(not r["ok"] for r in results))
            lines = "\n".join(format_startup_report(results))
            for cmd in ("--mode crawl", "--mode build-meta",
                        "--mode import-deck", "--mode train"):
                self.assertIn(cmd, lines)
            self.assertIn("降級啟動", lines)

    def test_all_present(self):
        with tempfile.TemporaryDirectory() as d:
            cards = os.path.join(d, "cards.json")
            meta = os.path.join(d, "meta.json")
            decks = os.path.join(d, "decks")
            weights = os.path.join(d, "w.pt")
            json.dump({"1": {}, "2": {}}, open(cards, "w"))
            json.dump({"5": []}, open(meta, "w"))
            os.makedirs(decks)
            json.dump(["1"], open(os.path.join(decks, "deck.json"), "w"))
            open(weights, "wb").write(b"x")
            results = check_startup(cards, meta, decks, weights)
            self.assertTrue(all(r["ok"] for r in results))
            self.assertIn("全部就緒",
                          "\n".join(format_startup_report(results)))

    def test_corrupt_json_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            cards = os.path.join(d, "cards.json")
            open(cards, "w").write("{broken")
            results = check_startup(cards_path=cards)
            self.assertFalse(results[0]["ok"])


def _pattern(seed):
    rng = np.random.default_rng(seed)
    return (rng.random((60, 80, 3)) * 255).astype(np.uint8)


class TestClassIcon(unittest.TestCase):
    def test_no_templates_unknown(self):
        self.assertEqual(load_class_icon_templates("/nonexistent"), {})
        r = match_class_icon(_pattern(1), {})
        self.assertEqual(r["opp_class_id"], "unknown")

    def test_match_and_margin(self):
        with tempfile.TemporaryDirectory() as d:
            for cid, seed in (("5", 5), ("2", 2)):
                Image.fromarray(_pattern(seed)).save(
                    os.path.join(d, f"{cid}.png"))
            templates = load_class_icon_templates(d)
            self.assertEqual(set(templates), {"5", "2"})
            r = match_class_icon(_pattern(5), templates)
            self.assertEqual(r["opp_class_id"], "5")
            self.assertGreaterEqual(r["score"], 0.85)

    def test_unrelated_crop_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            Image.fromarray(_pattern(5)).save(os.path.join(d, "5.png"))
            templates = load_class_icon_templates(d)
            r = match_class_icon(_pattern(99), templates)
            self.assertEqual(r["opp_class_id"], "unknown")


class TestDeliverables(unittest.TestCase):
    def test_bat_files_relative_and_pause(self):
        for name in ("start_live.bat", "start_train.bat", "update.bat"):
            path = os.path.join(SRC, name)
            self.assertTrue(os.path.isfile(path), name)
            text = open(path, encoding="utf-8").read()
            self.assertIn("%~dp0", text)
            self.assertIn("pause", text)
            self.assertNotIn("C:\\Users", text)

    def test_readme_modes_and_hotkeys(self):
        text = open(os.path.join(SRC, "README.md"),
                    encoding="utf-8").read()
        for kw in ("live", "diag", "train", "crawl", "import-deck",
                   "build-meta", "Alt+S", "Alt+H", "1920"):
            self.assertIn(kw, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
