# -*- coding: utf-8 -*-
"""Step225：同時結算/抽牌邊界四項（cron 機制批次）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def env():
    e = SVHeadlessEnv([], [], seed=225)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 5; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [10, 20]; e.max_hp_leader = [20, 20]
    return e


def fol(name, atk=3, hp=5, kw=(), branches=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": list(kw),
                     "effects_v2": {"branches": list(branches),
                                    "keywords": list(kw)}},
                    summon_sick=False)


def act(e, action, self_follower=None):
    e.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [
            {"trigger": "fanfare", "actions": [action]}]}},
        trigger="fanfare", owner=0, self_follower=self_follower)


class Test225(unittest.TestCase):
    def test_combat_drain_after_simultaneous_exchange(self):
        # 3/3 吸血打 3/5：同時交換應死；leader_healed 全體
        # +0/+5 不可夾在反擊前救活攻擊者，回復本身照發。
        e = env()
        watcher = fol("監視", 1, 5, branches=[{
            "trigger": "leader_healed", "actions": [{
                "action_type": "buff_all_ally", "value": 0,
                "secondary_value": 5, "target": "all_my_followers"}]}])
        atk = fol("吸血攻", 3, 3, kw=["drain"])
        e.boards[0] = [atk, watcher]
        e.boards[1] = [fol("守", 3, 5)]
        e.step(127 + 1)
        self.assertEqual([f.name for f in e.boards[0]], ["監視"])
        self.assertEqual(e.hp[0], 13)

    def test_simultaneous_dead_registered_before_last_words(self):
        # 同時死 2 隻：第一隻謝幕曲死靈術 2 門檻須成立
        # （同批死者先全數進墓地），消耗後墓地歸 0。
        e = env()
        lw = [{"trigger": "last_words",
               "condition_type": "necromancy",
               "condition_threshold": 2,
               "actions": [{"action_type": "heal",
                            "value": 5}]}]
        a = fol("甲", 1, 1, branches=lw); a.hp = 0
        b = fol("乙", 1, 1); b.hp = 0
        e.boards[0] = [a, b]
        e._cleanup_dead_followers(0)
        self.assertEqual(e.hp[0], 15)
        self.assertEqual(e.graveyard[0], 0)  # 死靈術已消耗 2

    def test_draw_until_rechecks_hand_each_draw(self):
        # 手牌 2 抽到 5；每抽生成 1 入手。逐張判定：
        # 抽2（手牌 2->4->6，生成後達標即停），不再超抽。
        e = env()
        watcher = fol("監視", 1, 5, branches=[{
            "trigger": "card_drawn", "actions": [{
                "action_type": "add_to_hand", "value": 1,
                "token_name": "生成"}]}])
        e.boards[0] = [watcher]
        e.hands[0] = [{"name": "a"}, {"name": "b"}]
        e.decks[0] = [{"name": f"d{i}", "type": "spell", "cost": 1}
                      for i in range(10)]
        act(e, {"action_type": "draw_until", "value": 5})
        self.assertEqual(len(e.decks[0]), 8)
        self.assertEqual(len(e.hands[0]), 6)

    def test_draw_stops_after_nested_lethal(self):
        # 抽 3 張、第 1 張觸發打臉致死：後續抽牌停止，
        # 不續抽、不重複觸發。
        e = env(); e.hp = [20, 2]
        watcher = fol("監視", 1, 5, branches=[{
            "trigger": "card_drawn", "actions": [{
                "action_type": "dmg_face", "value": 2,
                "target": "opp_leader"}]}])
        e.boards[0] = [watcher]
        e.decks[0] = [{"name": f"d{i}", "type": "spell", "cost": 1}
                      for i in range(10)]
        drawn = e._draw_cards(0, 3)
        self.assertEqual(len(drawn), 1)
        self.assertEqual(e.hp[1], 0)


if __name__ == "__main__":
    unittest.main()
