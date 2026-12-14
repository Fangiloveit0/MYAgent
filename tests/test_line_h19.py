# -*- coding: utf-8 -*-
"""線H19 回合階段二輪：暫時沉默期間軌。

until_opp_end_of_turn／until_next_turn_end 沉默原未登記
快照變永久（compile「直到敵方回合結束為止失去所有
能力」）；比照關鍵字三軌到期還原。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _card(name, branches=None, kw=None):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 3, "keywords": kw or [],
            "effects_v2": {"branches": branches or [],
                           "keywords": kw or []}}


class TestLineH19(unittest.TestCase):
    def _env(self):
        e = SVHeadlessEnv([], [], seed=19)
        e.hands = [[], []]; e.boards = [[], []]
        e.decks = [[_card(f"d{i}") for i in range(10)]
                   for _ in range(2)]
        e.active = 0; e.cur_pp = [10, 10]
        e.max_pp = [10, 10]; e.hp = [20, 20]; e.turn = 5
        return e

    def _silence(self, e, dur):
        f = Follower(_card("wardy", kw=["ward"]))
        f.entered_this_turn = False
        e.boards[1] = [f]
        src = _card("src", [{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "silence",
                         "target": "chosen_opp_follower",
                         "duration": dur}]}])
        e.execute_compiled_branches(
            src, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertTrue(f.silenced)
        self.assertFalse(f.ward)
        return f

    def test_until_opp_end_silence_expires_holder_end(self):
        e = self._env()
        f = self._silence(e, "until_opp_end_of_turn")
        e.step(158)  # 施放者回合結束不清
        self.assertTrue(f.silenced)
        e.step(158)  # 持有者回合結束到期還原
        self.assertFalse(f.silenced)
        self.assertTrue(f.ward)

    def test_until_next_turn_end_silence_two_holder_ends(self):
        e = self._env()
        f = self._silence(e, "until_next_turn_end")
        e.step(158); self.assertTrue(f.silenced)
        e.step(158); self.assertTrue(f.silenced)
        e.step(158); self.assertTrue(f.silenced)
        e.step(158)
        self.assertFalse(f.silenced)
        self.assertTrue(f.ward)

    def test_resilence_extends_and_permanent_overrides(self):
        e = self._env()
        f = self._silence(e, "until_end_of_turn")
        f.silence("until_opp_end_of_turn")
        e.step(158)  # 原 any 軌本應到期，延長後保留
        self.assertTrue(f.silenced)
        f.silence("")  # 永久沉默取消還原
        e.step(158); e.step(158)
        self.assertTrue(f.silenced)
        self.assertFalse(f.ward)

    def test_clone_keeps_silence_track(self):
        e = self._env()
        self._silence(e, "until_opp_end_of_turn")
        c = e.clone()
        cf = c.boards[1][0]
        c.step(158)
        self.assertTrue(cf.silenced)
        c.step(158)
        self.assertFalse(cf.silenced)
        self.assertTrue(cf.ward)


if __name__ == "__main__":
    unittest.main()
