"""線CS255：train_eval.jsonl 損壞載入稽核。

損壞行只計 bad 不中斷整份（BOM/壞 UTF-8/深巢狀/截斷/
目錄路徑）；損壞欄位（vs_old 非 dict、勝率 bool/NaN/
Infinity/越界/字串、games 壞字串、loss 巨整數）不崩潰、
不顯示 nan%/150% 假趨勢，視同無資料。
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
import replay_query as rq  # noqa: E402

GOOD = {"time": "t", "episodes": 100,
        "vs_old": {"winrate": 0.6, "games": 30},
        "vs_random": {"winrate": 0.9, "games": 30},
        "loss": 0.5}
GOOD_LINE = (json.dumps(GOOD) + "\n").encode()


class CorruptFileTest(unittest.TestCase):
    def _write(self, data: bytes):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.makedirs(os.path.join(tmp.name, "data"))
        path = os.path.join(tmp.name, "data", "train_eval.jsonl")
        with open(path, "wb") as f:
            f.write(data)
        return tmp.name, path

    def test_bom_first_record_kept(self):
        base, path = self._write(b"\xef\xbb\xbf" + GOOD_LINE
                                 + GOOD_LINE)
        for records, bad in (cp._read_jsonl(path),
                             rq.load_eval_records(path=path)):
            self.assertEqual((len(records), bad), (2, 0))
        self.assertEqual(
            cp.load_training_curve(base)["eval_total"], 2)

    def test_bad_utf8_line_counted_not_fatal(self):
        base, path = self._write(
            GOOD_LINE + b'{"x":"\xff\xfe"}\n' + GOOD_LINE)
        for records, bad in (cp._read_jsonl(path),
                             rq.load_eval_records(path=path)):
            self.assertEqual((len(records), bad), (2, 1))
        curve = cp.load_training_curve(base)
        self.assertEqual((curve["eval_total"],
                          curve["eval_bad"]), (2, 1))

    def test_deep_nested_and_truncated_counted_bad(self):
        deep = b'{"a":' + b"[" * 10000 + b"]" * 10000 + b"}\n"
        base, path = self._write(
            GOOD_LINE + deep + b'{"episodes":200,"vs_')
        for records, bad in (cp._read_jsonl(path),
                             rq.load_eval_records(path=path)):
            self.assertEqual((len(records), bad), (1, 2))
        self.assertEqual(
            rq.eval_summary(
                rq.load_eval_records(path=path)[0])["points"], 1)

    def test_directory_path_no_crash(self):
        with tempfile.TemporaryDirectory() as base:
            os.makedirs(os.path.join(
                base, "data", "train_eval.jsonl"))
            path = os.path.join(base, "data", "train_eval.jsonl")
            self.assertEqual(cp._read_jsonl(path), ([], 0))
            self.assertEqual(rq.load_eval_records(path=path),
                             ([], 0))
            self.assertEqual(
                cp.load_training_curve(base)["eval_total"], 0)


class CorruptFieldsTest(unittest.TestCase):
    def _curve_point(self, record_bytes):
        with tempfile.TemporaryDirectory() as base:
            os.makedirs(os.path.join(base, "data"))
            with open(os.path.join(
                    base, "data", "train_eval.jsonl"), "wb") as f:
                f.write(record_bytes)
            curve = cp.load_training_curve(base)
            text = cp.format_training_curve(curve)
            records = rq.load_eval_records(
                path=os.path.join(
                    base, "data", "train_eval.jsonl"))[0]
            summary = rq.eval_summary(records)
            return curve["eval_points"][0], text, summary

    def test_vs_old_non_dict(self):
        for bad_vs in ('"bad"', "[0.6]", "42"):
            line = ('{"vs_old":%s,"vs_random":"x"}\n'
                    % bad_vs).encode()
            point, text, summary = self._curve_point(line)
            self.assertIsNone(point["vs_old"])
            self.assertIsNone(point["vs_random"])
            self.assertIsNone(point["games"])
            self.assertIsNone(summary["first_vs_old"])
            self.assertIn("—", text)

    def test_winrate_corrupt_values_become_none(self):
        for raw in ('true', '"abc"', 'NaN', 'Infinity',
                    '1.5', '-0.1', '1' + '0' * 400):
            line = ('{"vs_old":{"winrate":%s,"games":30}}\n'
                    % raw).encode()
            point, text, summary = self._curve_point(line)
            self.assertIsNone(point["vs_old"], raw)
            self.assertIsNone(summary["first_vs_old"], raw)
            self.assertNotIn("nan%", text)
            self.assertNotIn("inf%", text)
            self.assertNotIn("150", text)

    def test_winrate_numeric_string_and_bounds_kept(self):
        point, _, summary = self._curve_point(
            b'{"vs_old":{"winrate":"0.6","games":"30"}}\n')
        # CV255 嚴格語意：數字字串不採信（point/summary 一致）
        self.assertIsNone(point["vs_old"])
        self.assertIsNone(point["games"])
        self.assertIsNone(summary["first_vs_old"])
        for bound in (0, 1):
            point, _, _ = self._curve_point(json.dumps(
                {"vs_old": {"winrate": bound,
                            "games": 30}}).encode() + b"\n")
            self.assertEqual(point["vs_old"], float(bound))

    def test_games_and_loss_corrupt_no_crash(self):
        point, _, summary = self._curve_point(
            b'{"vs_old":{"winrate":0.6,"games":"abc"},'
            b'"loss":1' + b"0" * 400 + b"}\n")
        self.assertIsNone(point["games"])
        self.assertIsNone(point["loss"])
        self.assertEqual(summary["points"], 1)
        self.assertEqual(
            rq.regression_decision_mirror(
                {"winrate": 0.6, "games": "abc"}), "unknown")
        self.assertEqual(
            rq.regression_decision_mirror(
                {"winrate": 0.6, "games": True}), "unknown")
        self.assertEqual(
            rq.regression_decision_mirror("bad"), "unknown")


if __name__ == "__main__":
    unittest.main()
