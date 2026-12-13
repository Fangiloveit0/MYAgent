# -*- coding: utf-8 -*-
"""Step73：模型參數重設（setup_all 訓練前備份+從零訓練）。

涵蓋：日期備份命名/碰撞不覆寫、權重/checkpoint/prev/
candidate/calibration 備份後現役清空、沙盒備份後保留
名單牌組只重置 CR 與戰績、模型天梯 CR 重置、缺檔不
捏造、損壞沙盒封存、setup_all 重設在 train 前且不 resume。
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import ladder_cr  # noqa: E402
import ladder_sandbox  # noqa: E402
import reset_model_state as reset  # noqa: E402

STAMP = "20261213-075341"
SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))


def _agent(seq, name, cr, deck_seed):
    deck = [str(deck_seed + i) for i in range(40)]
    return {
        "id": f"agent_{seq:04d}", "name": name, "class_id": 1,
        "class_name": "精靈", "archetype": name, "slug": name,
        "origin": "variant", "parent_names": [], "generation": 2,
        "deck_ids": deck,
        "fingerprint": ladder_sandbox.deck_fingerprint(deck),
        "cr": cr, "games": 120, "wins": 80, "losses": 38,
        "draws": 2, "first_games": 60, "first_wins": 41,
        "vs_class": {"2": {"games": 10, "wins": 7}},
        "created_round": 700, "status": "active",
    }


def _write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode) as f:
        f.write(content)


class TestDatedBackupPath(unittest.TestCase):
    def test_naming_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sv_eval_model_v2.pt")
            backup = reset.dated_backup_path(path, STAMP)
            self.assertEqual(
                os.path.basename(backup),
                f"sv_eval_model_v2.bak-{STAMP}.pt")
            _write(backup, b"old")
            again = reset.dated_backup_path(path, STAMP)
            self.assertEqual(
                os.path.basename(again),
                f"sv_eval_model_v2.bak-{STAMP}-2.pt")

    def test_invalid_stamp_rejected(self):
        with self.assertRaises(ValueError):
            reset.dated_backup_path("x.pt", "../evil")


class TestResetModelState(unittest.TestCase):
    def _seed(self, tmp):
        data = os.path.join(tmp, "data")
        files = {
            "sv_eval_model_v2.pt": b"polluted-weights",
            "sv_eval_model_v2.pt.checkpoint.pt": b"checkpoint",
            "sv_eval_model_v2.pt.prev.pt": b"prev",
            "sv_eval_model_v2.pt.candidate.pt": b"candidate",
            "calibration.json": '{"weights_sha256": "old"}',
        }
        for name, content in files.items():
            _write(os.path.join(data, name), content)
        state = ladder_sandbox.default_state()
        state.update({
            "agents_per_class": 100, "round": 740,
            "total_games": 1428000, "next_agent_seq": 701,
            "agents": [_agent(1, "精靈甲", 2153.0, 1000),
                       _agent(2, "精靈乙", 1420.0, 2000)],
            "eliminated": [{"name": "淘汰者", "cr": 1400.0}],
            "history": [{"round": 740}],
        })
        ladder_sandbox.save_state(state, tmp)
        ladder = ladder_cr.default_state()
        ladder.update({"model_cr": 2150.0, "model_games": 300,
                       "opponents": {"對手": {"cr": 1900.0}},
                       "history": [{"cr_after": 2150.0}]})
        ladder_cr.save_state(ladder, tmp)
        return files

    def test_full_reset_backs_up_and_clears_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = self._seed(tmp)
            result = reset.reset_model_state(tmp, stamp=STAMP)
            self.assertTrue(result["ok"])
            self.assertTrue(result["active_weights_removed"])
            data = os.path.join(tmp, "data")
            for name, content in files.items():
                self.assertFalse(
                    os.path.exists(os.path.join(data, name)), name)
                root, ext = os.path.splitext(name)
                backup = os.path.join(
                    data, f"{root}.bak-{STAMP}{ext}")
                self.assertTrue(os.path.exists(backup), backup)
                with open(backup, "rb") as f:
                    expected = content if isinstance(
                        content, bytes) else content.encode()
                    self.assertEqual(f.read(), expected)
            # 沙盒：名單/牌組/每職業數量保留，CR 與戰績歸零
            sandbox = ladder_sandbox.load_state(tmp)
            self.assertEqual(sandbox["agents_per_class"], 100)
            self.assertEqual(sandbox["round"], 0)
            self.assertEqual(sandbox["total_games"], 0)
            self.assertEqual(sandbox["eliminated"], [])
            self.assertEqual(sandbox["history"], [])
            self.assertEqual(sandbox["next_agent_seq"], 701)
            self.assertEqual(
                [a["name"] for a in sandbox["agents"]],
                ["精靈甲", "精靈乙"])
            for agent in sandbox["agents"]:
                self.assertEqual(agent["cr"], 1500.0)
                self.assertEqual(agent["games"], 0)
                self.assertEqual(agent["wins"], 0)
                self.assertEqual(agent["vs_class"], {})
                self.assertEqual(len(agent["deck_ids"]), 40)
            self.assertEqual(result["sandbox"]["agents_reset"], 2)
            with open(result["sandbox"]["backup"],
                      encoding="utf-8") as f:
                old = json.load(f)
            self.assertEqual(old["round"], 740)
            # 模型天梯 CR 重置
            ladder = ladder_cr.load_state(tmp)
            self.assertEqual(ladder["model_cr"], 1500.0)
            self.assertEqual(ladder["opponents"], {})
            self.assertEqual(ladder["history"], [])
            summary = reset.format_reset_summary(result)
            self.assertIn("從零開始", summary)
            self.assertIn("CR 重置為 1500", summary)

    def test_second_run_same_stamp_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._seed(tmp)
            first = reset.reset_model_state(tmp, stamp=STAMP)
            _write(os.path.join(
                tmp, "data", "sv_eval_model_v2.pt"), b"new")
            second = reset.reset_model_state(tmp, stamp=STAMP)
            self.assertNotEqual(first["weights_backup"],
                                second["weights_backup"])
            with open(first["weights_backup"], "rb") as f:
                self.assertEqual(f.read(), b"polluted-weights")
            with open(second["weights_backup"], "rb") as f:
                self.assertEqual(f.read(), b"new")

    def test_missing_files_do_not_fabricate_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = reset.reset_model_state(tmp, stamp=STAMP)
            self.assertEqual(result["backups"], {})
            self.assertEqual(result["sandbox"]["status"], "missing")
            self.assertEqual(result["ladder"]["status"], "missing")
            self.assertFalse(os.path.exists(os.path.join(
                tmp, "data", "ladder_sandbox.json")))
            self.assertFalse(os.path.exists(os.path.join(
                tmp, "data", "ladder_cr.json")))

    def test_corrupt_sandbox_archived_weights_still_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(
                tmp, "data", "sv_eval_model_v2.pt"), b"w")
            _write(os.path.join(
                tmp, "data", "ladder_sandbox.json"), "{broken")
            result = reset.reset_model_state(tmp, stamp=STAMP)
            self.assertEqual(result["sandbox"]["status"],
                             "corrupt_archived")
            self.assertTrue(os.path.exists(
                result["sandbox"]["backup"]))
            self.assertFalse(os.path.exists(os.path.join(
                tmp, "data", "ladder_sandbox.json")))
            self.assertTrue(result["active_weights_removed"])

    def test_reset_sandbox_cr_is_pure(self):
        state = {"agents": [_agent(1, "甲", 2000.0, 3000)],
                 "round": 9, "total_games": 99,
                 "eliminated": [{"name": "x"}], "history": [1]}
        reset_state = reset.reset_sandbox_cr(
            state, reset_at="2026-12-13T07:53:41")
        self.assertEqual(state["agents"][0]["cr"], 2000.0)
        self.assertEqual(reset_state["agents"][0]["cr"], 1500.0)
        self.assertEqual(reset_state["round"], 0)

    def test_cli_main_temp_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._seed(tmp)
            self.assertEqual(
                reset.main(["--base-dir", tmp]), 0)
            self.assertFalse(os.path.exists(os.path.join(
                tmp, "data", "sv_eval_model_v2.pt")))


class TestSetupAllResetFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(SRC, "setup_all.bat"), "rb") as f:
            cls.raw = f.read()
        cls.bat = cls.raw.decode("ascii")
        cls.lines = [ln.strip() for ln in cls.bat.splitlines()]

    def test_reset_before_train_without_resume(self):
        reset_at = self.lines.index("python reset_model_state.py")
        train_at = self.lines.index(
            "python main.py --mode train --episodes 1000 --workers -1")
        bench_at = self.lines.index("python main.py --mode bench")
        calibrate_at = self.lines.index(
            "python main.py --mode calibrate --games 90")
        self.assertLess(bench_at, reset_at)
        self.assertLess(reset_at, train_at)
        self.assertLess(train_at, calibrate_at)
        self.assertNotIn("--resume", self.bat)
        # 重設失敗為致命停點，不得帶污染權重續跑訓練
        self.assertEqual(self.lines[reset_at + 1],
                         "if errorlevel 1 goto :fail")
        self.assertIn("date suffix", self.bat)
        self.assertIn("resets sandbox CR to 1500", self.bat)
        self.assertIn("without resume", self.bat)

    def test_bat_stays_ascii_crlf(self):
        self.assertEqual(self.raw.count(b"\n"),
                         self.raw.count(b"\r\n"))
        self.raw.decode("ascii")  # 非 ASCII 直接失敗


if __name__ == "__main__":
    unittest.main(verbosity=2)
