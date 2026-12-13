"""Step108 B 線測試（1/2）：沙盒即時速度 / bench 呈現 /
訓練曲線——純函式，不需 Qt。

覆蓋：sandbox_speed_text、format_sandbox_final_speed、
run_bench_for_ui、format_bench_result、load_training_curve、
format_training_curve。
執行：python3 tests/test_step108_b1.py（在 step108/ 目錄下）
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import control_panel as cp  # noqa: E402


class SandboxSpeedTextTest(unittest.TestCase):
    def test_not_running_resets_prev(self):
        text, prev = cp.sandbox_speed_text((60, 1000.0), 120, 1010.0,
                                           running=False)
        self.assertIn("沙盒未執行", text)
        self.assertIsNone(prev)

    def test_no_games_data_keeps_prev(self):
        prev = (60, 1000.0)
        text, new_prev = cp.sandbox_speed_text(prev, None, 1010.0)
        self.assertIn("尚無對局數據", text)
        self.assertEqual(new_prev, prev)

    def test_first_sample_only_reports_waiting(self):
        text, prev = cp.sandbox_speed_text(None, 60, 1000.0)
        self.assertIn("計算中", text)
        self.assertNotIn("局/秒", text)
        self.assertEqual(prev, (60, 1000.0))

    def test_rate_math(self):
        text, prev = cp.sandbox_speed_text((60, 1000.0), 120, 1010.0)
        self.assertIn("6.00 局/秒", text)
        self.assertIn("最近 10 秒新增 60 局", text)
        self.assertIn("累計 120 局", text)
        self.assertEqual(prev, (120, 1010.0))

    def test_zero_new_games_is_zero_rate(self):
        text, _ = cp.sandbox_speed_text((60, 1000.0), 60, 1005.0)
        self.assertIn("0.00 局/秒", text)

    def test_games_decrease_never_invents_rate(self):
        # 狀態重置導致 total_games 倒退：不算負速率，只顯示計算中
        text, prev = cp.sandbox_speed_text((120, 1000.0), 10, 1010.0)
        self.assertIn("計算中", text)
        self.assertNotIn("局/秒", text)
        self.assertEqual(prev, (10, 1010.0))

    def test_zero_dt_never_divides(self):
        text, prev = cp.sandbox_speed_text((60, 1000.0), 70, 1000.0)
        self.assertIn("計算中", text)
        self.assertEqual(prev, (70, 1000.0))


class FormatSandboxFinalSpeedTest(unittest.TestCase):
    def test_average_speed(self):
        text = cp.format_sandbox_final_speed(
            {"games_run": 3600, "elapsed_hours": 1.0})
        self.assertIn("1.00 局/秒", text)
        self.assertIn("共 3600 局", text)
        self.assertIn("耗時 1.00 小時", text)

    def test_missing_or_error_returns_none(self):
        self.assertIsNone(cp.format_sandbox_final_speed({}))
        self.assertIsNone(cp.format_sandbox_final_speed(
            {"games_run": 10, "elapsed_hours": 0.0}))
        self.assertIsNone(cp.format_sandbox_final_speed(
            {"games_run": 10, "elapsed_hours": 1.0,
             "error": "boom"}))
        self.assertIsNone(cp.format_sandbox_final_speed(None))


class RunBenchForUiTest(unittest.TestCase):
    def test_runner_result_passes_through_with_ok(self):
        canned = {"micro": {"clone_us": 1.0}, "recommended_sims": 24}
        result = cp.run_bench_for_ui(
            runner=lambda iters, sims, write_config: canned)
        self.assertTrue(result["ok"])
        self.assertEqual(result["recommended_sims"], 24)

    def test_runner_is_called_with_write_config_false(self):
        seen = {}

        def runner(iters, sims, write_config):
            seen["write_config"] = write_config
            return {}

        cp.run_bench_for_ui(runner=runner)
        self.assertIs(seen["write_config"], False)

    def test_runner_exception_becomes_error_dict(self):
        def boom(iters, sims, write_config):
            raise RuntimeError("no torch here")

        result = cp.run_bench_for_ui(runner=boom)
        self.assertFalse(result["ok"])
        self.assertIn("no torch here", result["error"])

    def test_non_dict_result_becomes_error_dict(self):
        result = cp.run_bench_for_ui(
            runner=lambda iters, sims, write_config: ["not", "a", "dict"])
        self.assertFalse(result["ok"])
        self.assertIn("格式異常", result["error"])


def _full_bench_result():
    return {
        "ok": True,
        "micro": {"clone_us": 12.5, "legal_mask_us": 3.1,
                  "encode_us": 8.0, "clone_step_us": 20.0},
        "train_stub": {"episodes": 3, "sims": 20, "avg_steps": 41.0,
                       "episodes_per_sec": 0.163},
        "stub": {"n": 10, "median_ms": 120.0, "p95_ms": 180.0,
                 "sims": 20},
        "real": {"n": 5, "median_ms": 320.0, "p95_ms": 410.0,
                 "device": "cuda", "weights_loaded": True},
        "recommended_sims": 16, "bench_sims": 20,
        "source": "bench-real", "measured_ms": 410.0,
    }


class FormatBenchResultTest(unittest.TestCase):
    def test_full_result_shows_all_sections(self):
        text = cp.format_bench_result(_full_bench_result())
        self.assertIn("clone 12.5us", text)
        self.assertIn("0.163 episodes/sec", text)
        self.assertIn("不含 NN", text)
        self.assertIn("中位數 120.0ms", text)
        self.assertIn("p95 180.0ms", text)
        self.assertIn("真實模型 cuda", text)
        self.assertIn("權重已載入", text)
        self.assertIn("p95 410.0ms", text)
        self.assertIn("建議 16", text)
        self.assertIn("未寫入", text)

    def test_real_model_skipped_is_explicit(self):
        result = _full_bench_result()
        result["real"] = None
        text = cp.format_bench_result(result)
        self.assertIn("略過", text)
        self.assertIn("--mode bench", text)

    def test_failed_result_is_explicit(self):
        text = cp.format_bench_result(
            {"ok": False, "error": "效能量測失敗：boom"})
        self.assertIn("效能量測未完成", text)
        self.assertIn("boom", text)

    def test_empty_result_invents_nothing(self):
        text = cp.format_bench_result({})
        self.assertIn("略過", text)  # 真實模型缺席要明示略過
        self.assertIn("建議 —", text)


class TrainingCurveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = os.path.join(self.tmp.name, "data")
        os.makedirs(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, records):
        path = os.path.join(self.data, name)
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(rec if isinstance(rec, str)
                        else json.dumps(rec, ensure_ascii=False))
                f.write("\n")
        return path

    def test_empty_dir_reports_no_data(self):
        curve = cp.load_training_curve(self.tmp.name)
        self.assertEqual(curve["eval_points"], [])
        self.assertEqual(curve["match_recent"]["games"], 0)
        text = cp.format_training_curve(curve)
        self.assertIn("尚無 train_eval 紀錄", text)
        self.assertIn("尚無已判定對局紀錄", text)

    def test_eval_trend_and_recent_match_winrate(self):
        evals = [{"time": f"2026-12-13T0{i}:00:00+0800",
                  "episodes": 200 * (i + 1),
                  "vs_old": {"games": 100, "wins": 50 + i,
                             "losses": 50 - i, "draws": 0,
                             "winrate": 0.50 + 0.01 * i},
                  "vs_random": {"games": 100, "wins": 90,
                                "losses": 10, "draws": 0,
                                "winrate": 0.90}}
                 for i in range(3)]
        self._write("train_eval.jsonl", evals)
        matches = ([{"result": "unknown"}] * 5
                   + [{"result": "win"}] * 12
                   + [{"result": "lose"}] * 8)
        self._write("match_log.jsonl", matches)
        curve = cp.load_training_curve(self.tmp.name)
        self.assertEqual(curve["eval_total"], 3)
        self.assertEqual(len(curve["eval_points"]), 3)
        self.assertEqual(curve["match_recent"]["games"], 20)
        self.assertEqual(curve["match_recent"]["wins"], 12)
        self.assertAlmostEqual(curve["match_recent"]["winrate"], 0.6)
        text = cp.format_training_curve(curve)
        self.assertIn("50.0% → 51.0% → 52.0%", text)
        self.assertIn("新 vs 隨機：90.0% → 90.0% → 90.0%", text)
        self.assertIn("趨勢：", text)
        self.assertIn("最近 20 局對局勝率：60.0%（12 勝 / 8 敗）", text)

    def test_bad_lines_counted_not_crash(self):
        self._write("train_eval.jsonl", ["{not json",
                                          {"vs_old": {"winrate": 0.5}}])
        curve = cp.load_training_curve(self.tmp.name)
        self.assertEqual(curve["eval_bad"], 1)
        self.assertEqual(len(curve["eval_points"]), 1)

    def test_recent_limit_keeps_latest(self):
        evals = [{"vs_old": {"winrate": round(0.40 + 0.01 * i, 2)},
                  "vs_random": {"winrate": None}}
                 for i in range(15)]
        self._write("train_eval.jsonl", evals)
        curve = cp.load_training_curve(self.tmp.name)
        # Step114 C：recent 預設 12→50，15 筆全保留，不再截斷
        self.assertEqual(curve["eval_total"], 15)
        self.assertEqual(len(curve["eval_points"]), 15)
        self.assertAlmostEqual(
            curve["eval_points"][0]["vs_old"], 0.40)
        self.assertAlmostEqual(
            curve["eval_points"][-1]["vs_old"], 0.54)

    def test_recent_limit_caps_at_fifty(self):
        # Step114 C：recent 上限 50——60 筆只留最近 50 筆
        evals = [{"vs_old": {"winrate": round(0.40 + 0.01 * i, 2)},
                  "vs_random": {"winrate": None}}
                 for i in range(60)]
        self._write("train_eval.jsonl", evals)
        curve = cp.load_training_curve(self.tmp.name)
        self.assertEqual(curve["eval_total"], 60)
        self.assertEqual(len(curve["eval_points"]), 50)
        self.assertAlmostEqual(
            curve["eval_points"][0]["vs_old"], 0.50)
        self.assertAlmostEqual(
            curve["eval_points"][-1]["vs_old"], 0.99)

    def test_missing_winrate_shows_dash(self):
        self._write("train_eval.jsonl",
                    [{"vs_old": {"games": 0, "winrate": None}}])
        curve = cp.load_training_curve(self.tmp.name)
        text = cp.format_training_curve(curve)
        self.assertIn("—", text)
        # Step114 C：標頭固定存在，loss 趨勢行亦含「趨勢：」；
        # 「只有 1 點無趨勢線」改為斷言無 sparkline 趨勢行
        self.assertIn(
            "訓練評估勝率趨勢（新 vs 舊，最近 1 筆，共 1 筆）：", text)
        self.assertIn("訓練 loss 趨勢：無資料", text)
        self.assertNotIn("\n  趨勢：", text)  # 只有 1 點無 sparkline 趨勢線


class SparklineTest(unittest.TestCase):
    def test_rising_sequence(self):
        spark = cp._sparkline([0.50, 0.55, 0.52])
        self.assertEqual(len(spark), 3)
        self.assertEqual(spark[0], "▁")
        self.assertEqual(spark[1], "█")

    def test_flat_and_short(self):
        self.assertEqual(cp._sparkline([0.5, 0.5]), "▄▄")
        self.assertEqual(cp._sparkline([0.5]), "")
        self.assertEqual(cp._sparkline([]), "")
        self.assertEqual(cp._sparkline([None, None]), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
