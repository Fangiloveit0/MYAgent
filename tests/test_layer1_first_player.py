# -*- coding: utf-8 -*-
"""第一層 Batch A：live 後攻座位解耦（first_player）。

訓練/沙盒 first_player 恆 0（先攻 seat0），行為須與舊版一致；
live 我方後攻時 seat0 為後攻、first_player=1，+PP 合法、
g_vec[11]=1、對手（先攻）不反拿 +PP、turn 相位正確。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(first_player=0, active=0, turn=3):
    env = SVHeadlessEnv([], [], seed=7)
    env.first_player = first_player
    env.hands = [[], []]
    env.decks = [[{"name": f"牌{i}", "type": "spell", "cost": 1}
                  for i in range(20)],
                 [{"name": f"敵牌{i}", "type": "spell", "cost": 1}
                  for i in range(20)]]
    env.boards = [[], []]
    env.active = active
    env.turn = turn
    env.cur_pp = [3, 3]
    env.max_pp = [3, 3]
    env.extra_pp_used = [False, False]
    return env


class TestFirstPlayerDefault(unittest.TestCase):
    def test_default_zero_training_semantics(self):
        # (1) first_player=0：先攻 seat0 無 +PP、後攻 seat1 有，
        # g_vec[11] 與舊版一致。
        env = _env(first_player=0, active=0)
        self.assertEqual(env.get_legal_mask()[157], 0.0)
        g, _, _, _, _ids = env.encode_structured_state(None)
        self.assertEqual(float(g[11]), 0.0)
        env.active = 1
        self.assertEqual(env.get_legal_mask()[157], 1.0)
        g, _, _, _, _ids = env.encode_structured_state(None)
        self.assertEqual(float(g[11]), 1.0)

    def test_default_field_is_zero(self):
        self.assertEqual(SVHeadlessEnv([], [], seed=1).first_player, 0)


class TestLiveSecondPlayer(unittest.TestCase):
    def test_root_mask_and_gvec(self):
        # (2) 我方 seat0 後攻（first_player=1）：根節點 +PP 合法、
        # g_vec[11]=1。
        env = _env(first_player=1, active=0)
        self.assertEqual(env.get_legal_mask()[157], 1.0)
        g, _, _, _, _ids = env.encode_structured_state(None)
        self.assertEqual(float(g[11]), 1.0)

    def test_opponent_first_player_no_bonus(self):
        # 對手 seat1 為先攻：輪到對手時不得反拿 +PP、g_vec[11]=0。
        env = _env(first_player=1, active=1)
        self.assertEqual(env.get_legal_mask()[157], 0.0)
        g, _, _, _, _ids = env.encode_structured_state(None)
        self.assertEqual(float(g[11]), 0.0)

    def test_bonus_segment_used(self):
        env = _env(first_player=1, active=0, turn=3)
        env.extra_pp_used = [True, False]
        self.assertEqual(env.get_legal_mask()[157], 0.0)
        env.turn = 6
        self.assertEqual(env.get_legal_mask()[157], 1.0)
        env.extra_pp_used = [True, True]
        self.assertEqual(env.get_legal_mask()[157], 0.0)

    def test_clone_preserves_first_player(self):
        env = _env(first_player=1, active=0)
        self.assertEqual(env.clone().first_player, 1)


class TestTurnPhase(unittest.TestCase):
    def test_live_second_turn_phase(self):
        # (3) 我方後攻第 3 回合結束 -> 對手先攻第 4 回合
        # （turn 遞增）；對手結束 -> 我方第 4 回合（turn 不變）。
        env = _env(first_player=1, active=0, turn=3)
        self.assertTrue(env.step(158))
        self.assertEqual((env.active, env.turn), (1, 4))
        self.assertTrue(env.step(158))
        self.assertEqual((env.active, env.turn), (0, 4))

    def test_training_turn_phase_unchanged(self):
        # first_player=0：先攻結束 turn 不變、後攻結束 turn+1。
        env = _env(first_player=0, active=0, turn=3)
        self.assertTrue(env.step(158))
        self.assertEqual((env.active, env.turn), (1, 3))
        self.assertTrue(env.step(158))
        self.assertEqual((env.active, env.turn), (0, 4))


def _evo_env(first_player, active, turn):
    env = _env(first_player=first_player, active=active, turn=turn)
    env.boards[active] = [Follower(
        {"name": "測試從者", "type": "follower", "cost": 2,
         "atk": 2, "hp": 2}, summon_sick=False)]
    env.ep = [2, 2]
    env.sep = [2, 2]
    env.evolved_this_turn = [False, False]
    return env


class TestEvolveUnlockFirstPlayer(unittest.TestCase):
    def test_live_second_evo_t4_sevo_t6_not_t3(self):
        # 我方 seat0 後攻（first_player=1）：T3 不可進化、
        # T4 可進化、T6 可超進化（mask 與 metric 一致）。
        env = _evo_env(1, 0, 3)
        self.assertEqual(env.get_legal_mask()[117], 0.0)
        self.assertEqual(env._metric("evolve_unlocked", 0), 0)
        env.turn = 4
        self.assertEqual(env.get_legal_mask()[117], 1.0)
        self.assertEqual(env._metric("evolve_unlocked", 0), 1)
        self.assertEqual(env.get_legal_mask()[122], 0.0)
        env.turn = 6
        self.assertEqual(env.get_legal_mask()[122], 1.0)
        self.assertEqual(env._metric("super_evolve_unlocked", 0), 1)

    def test_live_opponent_first_evo_t5_not_t4(self):
        # 對手 seat1 先攻（first_player=1）：T4 不可進化、
        # T5 可；T6 不可超進化、T7 可。
        env = _evo_env(1, 1, 4)
        self.assertEqual(env.get_legal_mask()[117], 0.0)
        self.assertEqual(env._metric("evolve_unlocked", 1), 0)
        env.turn = 5
        self.assertEqual(env.get_legal_mask()[117], 1.0)
        self.assertEqual(env._metric("evolve_unlocked", 1), 1)
        env.turn = 6
        self.assertEqual(env.get_legal_mask()[122], 0.0)
        self.assertEqual(env._metric("super_evolve_unlocked", 1), 0)
        env.turn = 7
        self.assertEqual(env.get_legal_mask()[122], 1.0)
        self.assertEqual(env._metric("super_evolve_unlocked", 1), 1)

    def test_training_first_player_zero_unchanged(self):
        # first_player=0：seat0 先攻 T5/T7、seat1 後攻
        # T4/T6，與舊版逐字等價。
        env = _evo_env(0, 0, 4)
        self.assertEqual(env.get_legal_mask()[117], 0.0)
        env.turn = 5
        self.assertEqual(env.get_legal_mask()[117], 1.0)
        env.turn = 6
        self.assertEqual(env.get_legal_mask()[122], 0.0)
        env.turn = 7
        self.assertEqual(env.get_legal_mask()[122], 1.0)
        env = _evo_env(0, 1, 3)
        self.assertEqual(env.get_legal_mask()[117], 0.0)
        env.turn = 4
        self.assertEqual(env.get_legal_mask()[117], 1.0)
        self.assertEqual(env._metric("evolve_unlocked", 1), 1)
        env.turn = 6
        self.assertEqual(env.get_legal_mask()[122], 1.0)
        self.assertEqual(env._metric("super_evolve_unlocked", 1), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
