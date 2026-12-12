"""Step37B 測試：calibrate 預設局數 60 -> 90。

背景：舊預設 60 局實測僅蒐集 175 樣本（約 2.9 點/局），
未達 MIN_SAMPLES(200) 門檻被拒絕擬合。修法是提高預設
局數至 90（預期約 260 點），不降低門檻、也不加密取樣
（同局取樣點相關，加密不增加有效獨立樣本）。

守門範圍：calibration 常數與函式預設、main --games 預設
引用同一常數、setup_all.bat 明寫 --games 90、README 同步；
並以假環境（每局 3 點，近似實測 2.9 點/局）重現
60 局被拒、預設 90 局通過。
執行：python3 tests/test_step37b.py（在 step37/ 目錄下）
"""
import inspect
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import calibration  # noqa: E402
from calibration import (  # noqa: E402
    DEFAULT_GAMES, DEFAULT_SAMPLE_EVERY, MIN_SAMPLES,
    collect_from_game, collect_self_play_samples, run_calibration)


def _read(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return f.read()


class FakeEnv:
    """假環境：active 逐歩交替，length 步後 winner 定局。"""

    def __init__(self, winner=1, length=30):
        self.active = 0
        self.winner_to_be = winner
        self.length = length
        self.steps = 0
        self.done = False
        self.winner = -1

    def encode_structured_state(self, db=None):
        return (self.active, self.winner_to_be)

    def get_legal_mask(self):
        mask = [0.0] * 160
        mask[0] = 1.0
        mask[158] = 1.0
        return mask

    def step(self, action):
        if action not in (0, 158):
            return False
        self.steps += 1
        if self.steps >= self.length:
            self.done = True
            self.winner = self.winner_to_be
        else:
            self.active = 1 - self.active
        return True


def perspective_evaluator(states):
    """value 為 active 視角：active 將勝 +0.8、將敗 -0.8。"""
    logits, values = [], []
    for active, winner in states:
        row = [0.0] * 160
        row[0] = 10.0
        logits.append(row)
        values.append(0.8 if active == winner else -0.8)
    return logits, values


def _factory_factory():
    counter = {"n": 0}

    def factory(deck0, deck1):
        g = counter["n"]
        counter["n"] += 1
        # length=30、sample_every=10 -> 每局 3 點（步 0/10/20），
        # 近似實測 175/60 ~= 2.9 點/局；勝者逐局交替保兩類均衡
        return FakeEnv(winner=g % 2, length=30)

    return factory


class TestDefaults(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(DEFAULT_GAMES, 90)
        self.assertEqual(DEFAULT_SAMPLE_EVERY, 10)
        # 門檻不降：修法是多跑局數，不是放寬樣本要求
        self.assertEqual(MIN_SAMPLES, 200)

    def test_expected_yield_clears_threshold(self):
        # 實測 60 局 175 點 -> 90 局線性預期 262.5 點，
        # 須高於門檻且留餘裕（>1.25 倍），非貼線通過
        expected = 175 / 60 * DEFAULT_GAMES
        self.assertGreater(expected, MIN_SAMPLES * 1.25)

    def test_function_defaults(self):
        run = inspect.signature(run_calibration).parameters
        self.assertEqual(run["games"].default, DEFAULT_GAMES)
        self.assertEqual(run["sample_every"].default,
                         DEFAULT_SAMPLE_EVERY)
        collect = inspect.signature(
            collect_self_play_samples).parameters
        self.assertEqual(collect["games"].default, DEFAULT_GAMES)
        self.assertEqual(collect["sample_every"].default,
                         DEFAULT_SAMPLE_EVERY)
        one = inspect.signature(collect_from_game).parameters
        self.assertEqual(one["sample_every"].default,
                         DEFAULT_SAMPLE_EVERY)

    def test_main_uses_same_constant(self):
        main_src = _read("main.py")
        self.assertIn(
            "from calibration import DEFAULT_GAMES, "
            "DEFAULT_SAMPLE_EVERY", main_src)
        self.assertIn("default=DEFAULT_GAMES", main_src)
        self.assertIn("default=DEFAULT_SAMPLE_EVERY", main_src)
        self.assertIn("預設 90", main_src)
        self.assertNotIn('"--games", type=int, default=60',
                         main_src)

    def test_setup_all_explicit_90(self):
        bat = _read("setup_all.bat")
        self.assertIn(
            "python main.py --mode calibrate --games 90", bat)

    def test_readme_synced(self):
        readme = _read("README.md")
        self.assertIn("[--games 90]", readme)
        self.assertNotIn("[--games 60]", readme)


class TestDefaultRunBehaviour(unittest.TestCase):
    def test_60_games_rejected_like_measured(self):
        # 重現舊問題：60 局 x 3 點 = 180 < 200，拒絕擬合
        with tempfile.TemporaryDirectory() as tmp:
            result = run_calibration(
                games=60, seed=1,
                path=os.path.join(tmp, "calibration.json"),
                evaluator=perspective_evaluator,
                decks=[["a"], ["b"]],
                env_factory=_factory_factory(),
                print_fn=lambda *a: None)
            self.assertFalse(result["ok"], result)
            self.assertEqual(result["n_samples"], 180)
            self.assertLess(result["n_samples"], MIN_SAMPLES)

    def test_default_games_passes(self):
        # 不傳 games/sample_every：預設 90 局 x 3 點 = 270，
        # 通過門檻並寫檔
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "calibration.json")
            result = run_calibration(
                seed=1, path=path,
                evaluator=perspective_evaluator,
                decks=[["a"], ["b"]],
                env_factory=_factory_factory(),
                print_fn=lambda *a: None)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["n_games"], DEFAULT_GAMES)
            self.assertEqual(result["n_samples"], 270)
            self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
