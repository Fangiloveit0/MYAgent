# -*- coding: utf-8 -*-
"""線AW254：主戰者屏障狀態/回放/感知顯示（GLOBAL32 不擴充）。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard", "rapidocr_onnxruntime"):
    m=types.ModuleType(_n); m.RapidOCR=object; sys.modules.setdefault(_n, m)
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
for _n in ("PyQt6", "PyQt6.QtWidgets", "PyQt6.QtCore", "PyQt6.QtGui"):
    _m = types.ModuleType(_n)
    _m.__getattr__ = lambda name: object
    sys.modules.setdefault(_n, _m)
_r = sys.modules.get("rapidocr_onnxruntime")
if _r is not None and not hasattr(_r, "RapidOCR"):
    _r.RapidOCR = object
from config import GLOBAL_DIM  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from sandbox_replay import (snapshot_env, replay_board_view,  # noqa: E402
                            _snapshot_lines, _delta_lines)
from module_5_perception import apply_snapshot_state  # noqa: E402
from compile_effects_llm import compile_with_local_heuristic  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=5)
    env.hands = [[], []]; env.decks = [[], []]; env.boards = [[], []]
    return env


class TestLeaderBarrier(unittest.TestCase):
    def test_damage_consumes_barrier_once(self):
        env = _env(); env.leader_barrier = [True, False]
        self.assertEqual(env._damage_leader(0, 5), 0)
        self.assertEqual(env.hp[0], 20)
        self.assertFalse(env.leader_barrier[0])
        self.assertEqual(env._damage_leader(0, 5), 5)
        self.assertEqual(env.hp[0], 15)

    def test_zero_damage_keeps_barrier_and_clone(self):
        env = _env(); env.leader_barrier = [False, True]
        self.assertEqual(env._damage_leader(1, 0), 0)
        self.assertTrue(env.clone().leader_barrier[1])

    def test_gain_keyword_leader_targets(self):
        env = _env()
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"target_mode": "none", "branches": [
                    {"trigger": "fanfare", "condition_type": "none",
                     "actions": [{"action_type": "gain_keyword",
                                  "keyword": "barrier",
                                  "target": "both_leaders"}]}]}}
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.leader_barrier, [True, True])

    def test_snapshot_view_and_text_show_barrier(self):
        env = _env(); env.leader_barrier = [True, False]
        snap = snapshot_env(env)
        self.assertTrue(snap["players"][0]["leader_barrier"])
        self.assertFalse(snap["players"][1]["leader_barrier"])
        replay = {"player_names": ["我", "敵"], "initial": snap,
                  "steps": []}
        view = replay_board_view(replay, -1)
        self.assertTrue(view["bottom"]["leader_barrier"])
        self.assertIn("屏障", view["bottom"]["counters_text"])
        self.assertNotIn("屏障", view["top"]["counters_text"])
        self.assertIn("屏障", "\n".join(_snapshot_lines(replay, snap)))

    def test_delta_lines_gain_and_consume(self):
        env = _env()
        before = snapshot_env(env)
        env.leader_barrier = [True, False]
        gained = snapshot_env(env)
        self.assertIn("屏障獲得",
                      "；".join(_delta_lines({}, before, gained)))
        self.assertIn("屏障消耗",
                      "；".join(_delta_lines({}, gained, before)))

    def test_perception_input_and_global_contract(self):
        env = _env()
        apply_snapshot_state(env, {"leader_barrier": True,
                                   "opp_leader_barrier": False})
        self.assertEqual(env.leader_barrier, [True, False])
        self.assertEqual(GLOBAL_DIM, 32)

    def test_compile_leader_barrier_sentence(self):
        out = compile_with_local_heuristic(
            "入場曲 自己的主戰者獲得【障壁】。", "測試卡")
        acts = [a for b in out["branches"]
                for a in b["actions"]]
        self.assertIn({"action_type": "gain_keyword",
                       "keyword": "barrier", "target": "my_leader"},
                      [{k: a.get(k) for k in
                        ("action_type", "keyword", "target")}
                       for a in acts])


if __name__ == "__main__":
    unittest.main()
