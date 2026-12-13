"""Step123：重設失效回歸（now=None 實機路徑必歸零）。

根因：strftime(fmt, None) 炸，備份失敗中止、什麼都沒刪；
舊測試傳固定 now 沒抓到。本測試一律 now=None。
執行：python tests/test_step123.py
"""
import glob
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import ladder_sandbox as ls  # noqa: E402
import model_registry as mr  # noqa: E402


class TestResetRealPath(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        os.makedirs(os.path.join(
            self.base, "meta_decks", "variants", "clue_swordcraft"))
        with open(os.path.join(self.base, "data",
                               "sv_eval_model_v2.pt"), "wb") as f:
            f.write(b"x" * 64)
        old = ls.default_state()
        old.update({"round": 5, "total_games": 8064,
                    "agents_per_class": 10,
                    "agents": [{"id": 1, "cr": 1794.0,
                                "name": "舊變體4595",
                                "deck_ids": [1] * 40}],
                    "eliminated": [{"id": i} for i in range(300)]})
        ls.save_state(old, self.base)
        with open(os.path.join(self.base, "data",
                               "meta_archetypes.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"archetypes": [
                {"name": f"meta{i}", "variants": [{"name": "v"}]}
                for i in range(13)]}, f)
        for i in range(28):
            with open(os.path.join(
                    self.base, "meta_decks", "variants",
                    "clue_swordcraft", f"v{i}.txt"), "w") as f:
                f.write("variant")
        for i in range(13):
            with open(os.path.join(
                    self.base, "meta_decks", f"{i:02d}_meta.txt"),
                    "w") as f:
                f.write("meta")
        with open(os.path.join(self.base, "data", "decks",
                               "mine.txt"), "w") as f:
            f.write("imported")

    def test_backup_now_none(self):
        path = mr.backup_current_model(self.base)  # now=None
        self.assertTrue(path and os.path.isfile(path))

    def test_reset_now_none_zeroes_everything(self):
        result = ls.reset_all_agent_decks(base_dir=self.base)
        self.assertTrue(result["ok"], result["message"])
        state = ls.load_state(self.base)
        self.assertEqual(state["round"], 0)
        self.assertEqual(state["total_games"], 0)
        self.assertEqual(state["agents"], [])
        self.assertEqual(state["eliminated"], [])
        self.assertEqual(state["agents_per_class"], 10)
        variants = glob.glob(os.path.join(
            self.base, "meta_decks", "variants", "**", "*.txt"),
            recursive=True)
        self.assertEqual(variants, [])
        with open(os.path.join(self.base, "data",
                               "meta_archetypes.json"),
                  encoding="utf-8") as f:
            archs = json.load(f)["archetypes"]
        self.assertEqual(len(archs), 13)
        self.assertTrue(all("variants" not in a for a in archs))
        # 保留：主流13、匯入牌組、現役+時間備份
        self.assertEqual(len(glob.glob(os.path.join(
            self.base, "meta_decks", "*.txt"))), 13)
        self.assertTrue(os.path.isfile(os.path.join(
            self.base, "data", "decks", "mine.txt")))
        self.assertTrue(os.path.isfile(os.path.join(
            self.base, "data", "sv_eval_model_v2.pt")))
        self.assertTrue(result["model_backup"]
                        and os.path.isfile(result["model_backup"]))

    def test_ui_refreshes_header_after_reset(self):
        src = open(os.path.join(ROOT, "sv_ai_v2",
                                "control_panel.py"),
                   encoding="utf-8").read()
        handler = src.split("def _on_reset_all_agent_decks")[1]
        handler = handler.split("def _build_evolution_tab")[0]
        self.assertIn("self.refresh_summary()", handler)
        self.assertIn("_sandbox_state_signature = None", handler)


if __name__ == "__main__":
    unittest.main(verbosity=2)
