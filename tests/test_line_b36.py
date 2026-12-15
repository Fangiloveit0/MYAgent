# -*- coding: utf-8 -*-
"""線B36：同時結算/觸發順序/離場幽靈邊界稽核。

1. _damage_leader 的 leader_damaged 分派未比照其他分派點
   （_fire_board_triggers 線D6、_fire_entered_triggers 線B13、
   _fire_card_drawn Step211）做在場身分守衛：前一監視者把
   後一監視者回手/破壞/移除後，後者仍幽靈觸發。
2. 回合結束標記消失（vanish_at_own_turn_end）迴圈走快照
   未重查在場：前一消失者的 banished/消失監視把後一標記
   者回手/奪取後，後者仍被 _vanish_follower 幽靈消失
   （banished 分支與雙方消失監視重複分派、消失快照被覆寫；
   被奪取者甚至留在敵場同時「消失」）。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=36)
    e.hands = [[], []]; e.boards = [[], []]
    e.decks = [[{"name": "d", "type": "follower", "cost": 1,
                 "atk": 1, "hp": 1}] * 5 for _ in range(2)]
    e.hp = [10, 20]; e.active = 0
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]; e.turn = 5
    return e


def _f(name, br):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": 2, "hp": 2, "keywords": [],
                     "effects_v2": {"branches": br}}, summon_sick=False)


def _amulet(name, br):
    return {"name": name, "type": "amulet", "cost": 1,
            "effects_v2": {"branches": br}}


class TestLeaderDamagedGhost(unittest.TestCase):
    def test_bounced_follower_watcher_no_ghost(self):
        e = _env()
        w1 = _f("w1", [{"trigger": "leader_damaged", "actions": [
            {"action_type": "bounce_follower",
             "target": "all_my_followers"}]}])
        w2 = _f("w2", [{"trigger": "leader_damaged", "actions": [
            {"action_type": "heal", "value": 5}]}])
        e.boards[0] = [w1, w2]
        e._damage_leader(0, 1)
        self.assertEqual(e.hp[0], 9)  # w2 已回手不得幽靈回復
        self.assertEqual(e.boards[0], [])

    def test_destroyed_amulet_watcher_no_ghost(self):
        e = _env()
        e._enter_amulet_entity(0, _amulet("A", [
            {"trigger": "leader_damaged", "actions": [
                {"action_type": "destroy_amulet", "value": 1,
                 "target": "chosen_my_amulet"}]}]))
        e._enter_amulet_entity(0, _amulet("B", [
            {"trigger": "leader_damaged", "actions": [
                {"action_type": "heal", "value": 5}]}]))
        e._damage_leader(0, 1)
        self.assertEqual(e.hp[0], 9)
        self.assertEqual([x["card"]["name"]
                          for x in e.amulet_entities[0]], ["A"])

    def test_removed_emblem_watcher_no_ghost(self):
        e = _env()
        e.emblems[0] = [
            {"name": "紋章：A", "effects_v2": {"branches": [
                {"trigger": "leader_damaged", "actions": [
                    {"action_type": "remove_emblems",
                     "side": "my", "filter_name": "B"}]}]}},
            {"name": "紋章：B", "effects_v2": {"branches": [
                {"trigger": "leader_damaged", "actions": [
                    {"action_type": "heal", "value": 5}]}]}}]
        e._damage_leader(0, 1)
        self.assertEqual(e.hp[0], 9)
        self.assertEqual([x["name"] for x in e.emblems[0]], ["紋章：A"])

    def test_normal_watcher_still_fires(self):
        e = _env()
        w = _f("w", [{"trigger": "leader_damaged", "actions": [
            {"action_type": "heal", "value": 3}]}])
        e.boards[0] = [w]
        e._damage_leader(0, 2)
        self.assertEqual(e.hp[0], 11)


class TestTurnEndVanishGhost(unittest.TestCase):
    def test_bounced_marked_no_ghost_vanish(self):
        e = _env()
        m1 = _f("m1", [{"trigger": "banished", "actions": [
            {"action_type": "bounce_follower",
             "target": "all_my_followers"}]}])
        m2 = _f("m2", [{"trigger": "banished", "actions": [
            {"action_type": "heal", "value": 5}]}])
        m1.vanish_at_own_turn_end = True
        m2.vanish_at_own_turn_end = True
        e.boards[0] = [m1, m2]
        e.step(158, skip_validation=True)
        # m2 已被 m1 的 banished 回手：不得再消失/幽靈回復，
        # 消失快照應為 m1 而非被 m2 覆寫。
        self.assertEqual(e.hp[0], 10)
        self.assertIn("m2", [c["name"] for c in e.hands[0]])
        self.assertEqual(
            e._last_vanished_opp_follower["card"]["name"], "m1")

    def test_normal_marked_still_vanishes(self):
        e = _env()
        m = _f("m", [{"trigger": "banished", "actions": [
            {"action_type": "heal", "value": 3}]}])
        m.vanish_at_own_turn_end = True
        e.boards[0] = [m]
        e.step(158, skip_validation=True)
        self.assertEqual(e.hp[0], 13)
        self.assertEqual(e.boards[0], [])


if __name__ == "__main__":
    unittest.main()
