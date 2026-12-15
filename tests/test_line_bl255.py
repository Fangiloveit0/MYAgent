"""線BL255：cost_reduce_self 動態減費隨計數即時重算。"""
import os, sys, types, unittest
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))
for _m in ("cv2", "httpx", "imagehash", "rapidocr_onnxruntime"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
try:
    import pydantic  # noqa
except ModuleNotFoundError:
    _s = types.ModuleType("pydantic")
    class _BM:
        def __init__(self, **k): self.__dict__.update(k)
        def model_dump(self): return dict(self.__dict__)
    _s.BaseModel = _BM
    _s.Field = lambda default=None, default_factory=None, description="": \
        default_factory() if default_factory else default
    sys.modules["pydantic"] = _s
from compile_effects_llm import compile_with_local_heuristic as C
from module_2_simulator import Follower, SVHeadlessEnv

def card(name, cost=6, text=""):
    c = {"id": name, "name": name, "type": "follower", "cost": cost,
         "atk": 2, "hp": 2, "target": "none", "keywords": [],
         "effects": {}}
    if text:
        c["effects_v2"] = C(text, name)
    return c

def env():
    e = SVHeadlessEnv.__new__(SVHeadlessEnv)
    e.turn, e.active = 3, 0
    e.hp, e.max_pp, e.cur_pp = [20, 20], [10, 10], [10, 0]
    e.ep, e.sep = [2, 2], [2, 2]
    e.extra_pp_used = [False, False]
    e.combo_count, e.earth_sigils = [0, 0], [0, 0]
    e.graveyard, e.has_super_evolved = [0, 0], [False, False]
    e.hands, e.boards = [[], []], [[], []]
    e.decks = [[card(f"d{i}", 1) for i in range(10)],
               [card(f"e{i}", 1) for i in range(10)]]
    e.done, e.winner = False, -1
    e.last_illegal_action, e.illegal_count = None, 0
    e._ensure_state(); e.rng.seed(7)
    return e

class TestDynamicCostReduceSelf(unittest.TestCase):
    def _board(self, e, n):
        e.boards[0] = [Follower(card(f"f{i}", 1)) for i in range(n)]

    def test_value_source_recalculated_live(self):
        e = env()
        c = card("x"); c["effects_v2"] = {"branches": [{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "cost_reduce_self",
                         "value": 1,
                         "value_source": "my_board_count"}]}]}
        for n, want in ((0, 6), (1, 5), (3, 3), (2, 4), (0, 6)):
            self._board(e, n)
            self.assertEqual(e._effective_cost(c), want)
        self.assertNotIn("cost_reduction", c)  # 不累積寫回

    def test_compile_per_count_and_equal_and_x(self):
        for text in ("自己的場上從者每有1個，此卡費用-1。",
                     "自己的連携數每增加1，此卡費用-1。",
                     "此卡費用減少等同於自己的場上從者數量。",
                     "此卡費用-X。X為自己的場上從者數量。"):
            r = C(text, "t")
            acts = [a for b in r["branches"] for a in b["actions"]
                    if a["action_type"] == "cost_reduce_self"]
            self.assertEqual(len(acts), 1, (text, r))
            self.assertTrue(acts[0].get("value_source"), (text, acts))
            self.assertFalse(r["needs_llm"], text)

    def test_compiled_card_cost_tracks_board(self):
        e = env()
        c = card("dyn", text="自己的場上從者每有1個，此卡費用-1。")
        e.hands[0] = [c]
        for n, want in ((0, 6), (2, 4), (5, 1), (1, 5)):
            self._board(e, n)
            self.assertEqual(e._effective_cost(c), want)
        # mask/扣費一致：2 從者時 4PP 可打且扣 4
        self._board(e, 2); e.cur_pp[0] = 4
        self.assertTrue(e.step(0))
        self.assertEqual(e.cur_pp[0], 0)

    def test_per_two_not_silent_fixed(self):
        r = C("自己的場上從者每有2個，此卡費用-1。", "t")
        acts = [a for b in r["branches"] for a in b["actions"]
                if a["action_type"] == "cost_reduce_self"]
        # BT255 value_divisor 承載每2個（整合後非靜默固定）
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0]["value_divisor"], 2)
        self.assertEqual(acts[0]["value_source"], "my_board_count")
        self.assertFalse(r["needs_llm"])

    def test_threshold_fixed_still_live(self):
        e = env()
        c = card("big", cost=5,
                 text="若自己的墓地有10張以上的卡片，此卡費用-2。")
        e.graveyard[0] = 9
        self.assertEqual(e._effective_cost(c), 5)
        e.graveyard[0] = 10
        self.assertEqual(e._effective_cost(c), 3)
        e.graveyard[0] = 0
        self.assertEqual(e._effective_cost(c), 5)

if __name__ == "__main__":
    unittest.main()
