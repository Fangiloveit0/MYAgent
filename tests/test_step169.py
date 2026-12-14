# -*- coding: utf-8 -*-
"""Step169：主戰者回復觸發（leader_healed）漏分派稽核。

「當自己的主戰者回復生命值時」（10961110 條規成員、
10963110 立誓幹部、焦灰紋章）應涵蓋一切回復來源。舊 sim
只有 heal 動作 target=my_leader 與信仰分配 _y 分派
leader_healed；以下路徑回復了生命卻不觸發：
(1) heal target=opp_leader／both_leaders（敵方回復不觸發
    敵方監視者）；
(2) 戰鬥吸血（打臉／打從者 dealt）；
(3) 舊版 effects heal（_execute_legacy_effects）。

修：統一 _heal_leader(side, amount)（上限截斷、實際回復
>0 才分派該方 leader_healed），上述路徑全改走此漏斗。
gain_max_hp（上限與現值同增）是否屬「回復」未查證，不動。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 2,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _watcher():
    # leader_healed 時抽 1 張（可觀測分派）
    return Follower(_card("回復監視者", branches=[
        {"trigger": "leader_healed", "actions": [
            {"action_type": "draw", "value": 1}]}]),
        summon_sick=False)


def _env():
    env = SVHeadlessEnv([], [], seed=169)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.hp = [15, 15]
    return env


def _heal_card(target):
    return _card("回復卡", branches=[{"trigger": "fanfare",
                                      "actions": [
        {"action_type": "heal", "value": 2, "target": target}]}])


class TestStep169LeaderHealed(unittest.TestCase):
    def test_heal_my_leader_fires(self):
        env = _env()
        env.boards[0] = [_watcher()]
        env.execute_compiled_branches(
            _heal_card("my_leader"), "fanfare", owner=0)
        self.assertEqual(env.hp[0], 17)
        self.assertEqual(len(env.hands[0]), 1)

    def test_heal_full_hp_no_fire(self):
        env = _env()
        env.hp[0] = 20
        env.boards[0] = [_watcher()]
        env.execute_compiled_branches(
            _heal_card("my_leader"), "fanfare", owner=0)
        self.assertEqual(env.hp[0], 20)
        self.assertEqual(len(env.hands[0]), 0)

    def test_heal_opp_leader_fires_opp_watcher(self):
        env = _env()
        env.boards[0] = [_watcher()]
        env.boards[1] = [_watcher()]
        env.execute_compiled_branches(
            _heal_card("opp_leader"), "fanfare", owner=0)
        self.assertEqual(env.hp[1], 17)
        self.assertEqual(len(env.hands[1]), 1)
        self.assertEqual(len(env.hands[0]), 0)

    def test_heal_both_leaders_fires_both(self):
        env = _env()
        env.boards[0] = [_watcher()]
        env.boards[1] = [_watcher()]
        env.execute_compiled_branches(
            _heal_card("both_leaders"), "fanfare", owner=0)
        self.assertEqual(env.hp, [17, 17])
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(len(env.hands[1]), 1)

    def test_drain_face_fires(self):
        env = _env()
        atk = Follower(_card("吸血者", atk=3, hp=3,
                             keywords=["drain"]),
                       summon_sick=False)
        env.boards[0] = [atk, _watcher()]
        env.step(127)  # 攻擊者 0 打臉
        self.assertEqual(env.hp[1], 12)
        self.assertEqual(env.hp[0], 18)
        self.assertEqual(len(env.hands[0]), 1)

    def test_drain_follower_fires(self):
        env = _env()
        atk = Follower(_card("吸血者", atk=3, hp=5,
                             keywords=["drain"]),
                       summon_sick=False)
        env.boards[0] = [atk, _watcher()]
        env.boards[1] = [Follower(_card("防禦者", atk=1, hp=5),
                                  summon_sick=False)]
        env.step(127 + 1)  # 攻擊者 0 打敵從者 0
        self.assertEqual(env.hp[0], 18)
        self.assertEqual(len(env.hands[0]), 1)

    def test_drain_barrier_no_heal_no_fire(self):
        env = _env()
        atk = Follower(_card("吸血者", atk=3, hp=5,
                             keywords=["drain"]),
                       summon_sick=False)
        env.boards[0] = [atk, _watcher()]
        env.boards[1] = [Follower(
            _card("障壁者", atk=1, hp=5, keywords=["barrier"]),
            summon_sick=False)]
        env.step(127 + 1)
        self.assertEqual(env.hp[0], 15)
        self.assertEqual(len(env.hands[0]), 0)

    def test_legacy_heal_fires(self):
        env = _env()
        env.boards[0] = [_watcher()]
        env._execute_legacy_effects(
            _card("舊版回復", effects={"heal": 2}), 0)
        self.assertEqual(env.hp[0], 17)
        self.assertEqual(len(env.hands[0]), 1)


if __name__ == "__main__":
    unittest.main()


class TestGainMaxHpHeal(unittest.TestCase):
    """Step187：gain_max_hp 屬回復，滿血時回復量 0。"""
    def _run(self, hp, max_hp, val):
        env = _env(); env.hp = [hp, 20]
        env.max_hp_leader = [max_hp, 20]
        env.boards[0] = [_watcher()]
        src = {"name": "上限增加", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "gain_max_hp",
                        "value": val}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0)
        return env

    def test_gain_max_triggers_when_not_full(self):
        env = self._run(19, 20, 2)
        self.assertEqual((env.hp[0], env.max_hp_leader[0]), (21, 22))
        self.assertEqual(len(env.hands[0]), 1)   # 監視抽1

    def test_gain_max_full_no_trigger(self):
        env = self._run(20, 20, 2)
        self.assertEqual((env.hp[0], env.max_hp_leader[0]), (22, 22))
        self.assertEqual(len(env.hands[0]), 0)

    def test_heal_capped_at_max(self):
        env = _env(); env.hp = [19, 20]
        self.assertEqual(env._heal_leader(0, 2), 1)
        self.assertEqual(env.hp[0], 20)
