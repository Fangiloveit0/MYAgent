# -*- coding: utf-8 -*-
"""線B2：戰鬥傷害同時交換，follower_damaged 延後分派。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(atk_card, def_card):
    env = SVHeadlessEnv([], [], seed=2)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[Follower(atk_card, summon_sick=False)],
                  [Follower(def_card, summon_sick=False)]]
    env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _card(name, atk, hp, branches=()):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"branches": list(branches),
                           "keywords": [], "target_mode": "none"}}


class TestSimultaneousCombat(unittest.TestCase):
    def test_damaged_buff_not_in_counterattack(self):
        # 防禦者受傷時 +3/+0：反擊應以原攻擊力 2 計，
        # buff 在交換後才生效
        defender = _card("防禦者", 2, 6, [{
            "trigger": "follower_damaged", "actions": [
                {"action_type": "buff_self", "value": 3,
                 "secondary_value": 0}]}])
        env = _env(_card("攻擊者", 3, 6), defender)
        env.step(127 + 1)  # 攻擊敵0
        self.assertEqual(env.boards[0][0].hp, 4)   # 只吃 2
        self.assertEqual(env.boards[1][0].hp, 3)
        self.assertEqual(env.boards[1][0].atk, 5)  # buff 後生效

    def test_damaged_bounce_attacker_still_countered(self):
        # 防禦者受傷時回手攻擊者：反擊已同時結算，
        # 攻擊者回手前已吃反擊傷害（回手還原為印刷值
        # 則至少戰鬥不應再對手牌物件造成額外效果；
        # 以墓地/場面驗證攻擊者確實離場且防禦者存活）
        defender = _card("防禦者", 5, 6, [{
            "trigger": "follower_damaged", "actions": [
                {"action_type": "bounce_follower",
                 "target": "chosen_opp_follower"}]}])
        env = _env(_card("攻擊者", 3, 4), defender)
        env.step(127 + 1)
        # 同時交換：攻擊者吃 5 傷死亡進墓地，不被回手救走
        self.assertEqual(env.boards[0], [])
        self.assertEqual([c["name"] for c in env.hands[0]], [])
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual(env.boards[1][0].hp, 3)


if __name__ == "__main__":
    unittest.main()
