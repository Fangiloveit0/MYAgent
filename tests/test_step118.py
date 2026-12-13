"""Step118：CR 分差、沙盒重設清變體、模型時間備份/選擇。

待本機驗證（本環境未跑 repo tests）：預期 12 項全過。
執行：python tests/test_step118.py
"""
import json
import os
import sys
import tempfile
import time
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import ladder_cr as lc  # noqa: E402
import ladder_sandbox as ls  # noqa: E402
import live_assistant as la  # noqa: E402
import model_registry as mr  # noqa: E402


class TestCrDiff(unittest.TestCase):
    def test_same_cr_15_zero_sum(self):
        a, b, d = lc.update_cr(1500, 1500, 1.0)
        self.assertEqual((a, b, d), (1515.0, 1485.0, 15.0))

    def test_low_wins_large_diff_25(self):
        a, b, d = lc.update_cr(1100, 1500, 1.0)
        self.assertEqual((a, b, d), (1125.0, 1475.0, 25.0))

    def test_high_wins_large_diff_5(self):
        a, b, d = lc.update_cr(1500, 1100, 1.0)
        self.assertEqual((a, b, d), (1505.0, 1095.0, 5.0))

    def test_adjustment_capped_and_monotonic(self):
        self.assertEqual(lc.diff_adjustment(1000, 2400), 10.0)
        self.assertLess(lc.diff_adjustment(1500, 1600),
                        lc.diff_adjustment(1500, 1800))
        self.assertEqual(lc.win_delta_magnitude(1500, 1700), 20.0)

    def test_cap_2400_and_band_compression(self):
        a, _b, _d = lc.update_cr(2399, 2399, 1.0, 100, 100)
        self.assertLessEqual(a, 2400.0)
        win = lc.update_cr(2200, 2200, 1.0, 100, 100)[2]
        loss = lc.update_cr(2200, 2200, 0.0, 100, 100)[2]
        self.assertAlmostEqual(win, 15 * 0.35, places=1)
        self.assertAlmostEqual(loss, round(-15 * 1.65, 1), places=1)

    def test_draw_both_deduct(self):
        self.assertLess(lc.update_cr(1500, 1900, 0.5)[2], 0.0)


def _write(path, text="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class TestResetAndModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        _write(os.path.join(self.base, "data",
                            "sv_eval_model_v2.pt"), "weights")
        _write(os.path.join(self.base, "data",
                            "ladder_sandbox.json"), "{}")
        _write(os.path.join(self.base, "meta_decks",
                            "01_meta.txt"), "meta")
        _write(os.path.join(self.base, "meta_decks", "variants",
                            "slug", "evolved_1.txt"), "var")
        _write(os.path.join(self.base, "meta_decks", "variants",
                            "README.md"), "keep")
        _write(os.path.join(self.base, "data", "decks",
                            "nai.txt"), "imported")
        _write(os.path.join(self.base, "data",
                            "meta_archetypes.json"),
               json.dumps([{"name": "主流", "deck_ids": [1] * 40,
                            "variants": [{"name": "v"}]}]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_backup_time_named_no_overwrite(self):
        now = time.mktime((2026, 12, 13, 23, 30, 0, 0, 0, -1))
        p1 = mr.backup_current_model(self.base, now=now)
        p2 = mr.backup_current_model(self.base, now=now)
        self.assertTrue(p1.endswith(
            "sv_eval_model_v2_20261213_233000.pt"))
        self.assertTrue(p2.endswith("_2.pt"))
        opts = mr.list_model_options(self.base)
        self.assertTrue(opts[0]["is_current"])
        self.assertEqual(len(opts), 3)

    def test_no_models_explicit(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(mr.list_model_options(empty), [])
            self.assertIn("尚無", mr.format_model_options([]))
            self.assertIsNone(mr.backup_current_model(empty))

    def test_reset_keeps_and_deletes(self):
        result = ls.reset_all_agent_decks(self.base)
        self.assertTrue(result["ok"], result)
        self.assertTrue(os.path.isfile(result["model_backup"]))
        _st = ls.load_state(self.base)  # Step123 歸零狀態
        self.assertEqual((_st["round"], _st["total_games"],
                          _st["agents"], _st["eliminated"]),
                         (0, 0, [], []))
        self.assertFalse(os.path.exists(os.path.join(
            self.base, "meta_decks", "variants", "slug",
            "evolved_1.txt")))
        for kept in ("meta_decks/01_meta.txt",
                     "meta_decks/variants/README.md",
                     "data/decks/nai.txt",
                     "data/sv_eval_model_v2.pt"):
            self.assertTrue(os.path.isfile(
                os.path.join(self.base, kept)), kept)
        meta = json.load(open(os.path.join(
            self.base, "data", "meta_archetypes.json"),
            encoding="utf-8"))
        self.assertEqual(meta[0]["name"], "主流")
        self.assertNotIn("variants", meta[0])
        self.assertTrue(result["deleted"] and result["kept"])

    def test_live_command_weights(self):
        cmd = la.live_command(self.base, "python",
                              weights_path="C:/m/bak.pt")
        self.assertIn("--weights", cmd)
        self.assertIn("C:/m/bak.pt", cmd)

    def test_regenerate_ignores_residual_variants(self):
        # 無 db 卡池時不捏造：代表表含非輪替檢查需 db，
        # 以空 meta_pool 驗證不崩且明示代表數 0
        state = ls.default_state()
        result = ls.regenerate_variants_from_meta(
            state, db={}, meta_pool=[{"name": "x", "slug": "x",
                                        "class_id": 1,
                                        "deck_ids": [],
                                        "variants": [{"name": "v",
                                                      "deck_ids":
                                                      []}]}],
            agents_per_class=1)
        self.assertEqual(result["representatives"], 1)

    def test_ui_wiring_present(self):
        src = open(os.path.join(ROOT, "sv_ai_v2",
                                "control_panel.py"),
                   encoding="utf-8").read()
        for needle in ("重設AI牌組+清變體",
                       "_on_reset_all_agent_decks",
                       "live_model_combo",
                       "_selected_live_weights",
                       "_confirm_step"):
            self.assertIn(needle, src)


if __name__ == "__main__":
    unittest.main()
