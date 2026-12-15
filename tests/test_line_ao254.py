"""線AO254：choose 模式選擇合法性/啟發式守衛。

- 任選2項（choose_pick=2）逐項選取執行，原標 partial
  整組抑制、效果全失。
- 連鎖深度守衛退回第一選項時須跳過條件不滿足者，
  原首選不合法使整組失效。
- 條件不滿足/無目標選項不被選中（既有行為鎖定）。
"""
import os
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))
for _m in ("cv2", "httpx", "imagehash", "rapidocr_onnxruntime"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")

    class _BM:
        def __init__(self, **k):
            self.__dict__.update(k)

        def model_dump(self):
            return dict(self.__dict__)

    _stub.BaseModel = _BM
    _stub.Field = lambda default=None, default_factory=None, \
        description="": default_factory() if default_factory \
        else default
    sys.modules["pydantic"] = _stub

from compile_effects_llm import (  # noqa: E402
    compile_with_local_heuristic as C, validate_override_effects)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def card(name="x", branches=()):
    return {"id": name, "name": name, "type": "follower",
            "cost": 1, "atk": 2, "hp": 2, "target": "none",
            "keywords": [], "effects": {},
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": list(branches)}}


def branch(actions, cond="none", thresh=0, pick=0):
    br = {"trigger": "fanfare", "condition_type": cond,
          "condition_threshold": thresh, "choose_group": 1,
          "actions": actions}
    if pick:
        br["choose_pick"] = pick
    return br


def make_env():
    e = SVHeadlessEnv.__new__(SVHeadlessEnv)
    e.turn, e.active = 3, 0
    e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
    e.ep, e.sep = [2, 2], [2, 2]
    e.extra_pp_used = [False, False]
    e.combo_count, e.earth_sigils = [0, 0], [0, 0]
    e.graveyard, e.has_super_evolved = [0, 0], [False, False]
    e.hands = [[], []]
    e.decks = [[card(f"d{i}") for i in range(15)],
               [card(f"e{i}") for i in range(15)]]
    e.boards = [[], []]
    e.done, e.winner = False, -1
    e.last_illegal_action, e.illegal_count = None, 0
    e._ensure_state()
    e.rng.seed(7)
    return e


DRAW = [{"action_type": "draw", "value": 1}]
FACE = [{"action_type": "dmg_face", "target": "opp_leader",
         "value": 3}]
HEAL = [{"action_type": "heal_leader", "target": "my_leader",
         "value": 3}]


class TestChoosePickTwo(unittest.TestCase):
    def test_compile_choose_two_not_partial(self):
        r = C("入場曲 任選2項：抽2張牌、"
              "給予敵方主戰者3點傷害、回復自己的主戰者3點生命。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(r["branches"]), 3)
        self.assertTrue(all(b.get("choose_pick") == 2
                            for b in r["branches"]))
        self.assertFalse(any(b.get("partial")
                             for b in r["branches"]))
        # override validator 接受 choose_pick
        validate_override_effects(r)

    def test_choose_two_executes_two_options(self):
        e = make_env()
        e.hp[0] = 10
        c = card(branches=[branch(DRAW, pick=2),
                           branch(FACE, pick=2),
                           branch(HEAL, pick=2)])
        n = e.execute_compiled_branches(c, trigger="fanfare",
                                        owner=0)
        self.assertEqual(n, 2)
        # 三選二：恰兩項生效（抽牌/打臉/回復擇二）
        effects = (len(e.hands[0]) > 0, e.hp[1] < 20,
                   e.hp[0] > 10)
        self.assertEqual(sum(effects), 2, effects)

    def test_choose_two_skips_unmet_condition(self):
        e = make_env()
        c = card(branches=[
            branch(HEAL, cond="combo", thresh=99, pick=2),
            branch(DRAW, pick=2), branch(FACE, pick=2)])
        n = e.execute_compiled_branches(c, trigger="fanfare",
                                        owner=0)
        self.assertEqual(n, 2)
        self.assertEqual(e.hp[1], 17)
        self.assertEqual(len(e.hands[0]), 1)


class TestChooseLegality(unittest.TestCase):
    def test_unmet_first_option_not_chosen(self):
        e = make_env()
        e.hp[0] = 10
        c = card(branches=[
            branch([{"action_type": "heal_leader",
                     "target": "my_leader", "value": 10}],
                   cond="combo", thresh=99),
            branch(DRAW)])
        e.execute_compiled_branches(c, trigger="fanfare", owner=0)
        self.assertEqual(e.hp[0], 10)
        self.assertEqual(len(e.hands[0]), 1)

    def test_depth_guard_skips_unmet_first(self):
        e = make_env()
        e._trigger_depth = 6
        e.hp[0] = 10
        c = card(branches=[
            branch([{"action_type": "heal_leader",
                     "target": "my_leader", "value": 10}],
                   cond="combo", thresh=99),
            branch(DRAW)])
        n = e.execute_compiled_branches(c, trigger="fanfare",
                                        owner=0)
        self.assertEqual(n, 1)
        self.assertEqual(len(e.hands[0]), 1)

    def test_no_target_option_not_chosen_over_draw(self):
        e = make_env()
        c = card(branches=[
            branch([{"action_type": "destroy",
                     "target": "chosen_opp_follower",
                     "value": 1}]),
            branch(DRAW)])
        e.execute_compiled_branches(c, trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 1)


if __name__ == "__main__":
    unittest.main()
