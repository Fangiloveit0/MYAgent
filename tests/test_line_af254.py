# -*- coding: utf-8 -*-
"""線AF254：謝幕曲/離場觸發順序稽核。

官方語意（shadowverse.gg keywords、效果處理wiki）：
謝幕曲僅破壞時發動，消失不發動；同時誘發以回合玩家
優先；謝幕曲先於「其他卡被破壞時」監視；破壞先於消失。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def card(name, trig, act):
    return {"name": name, "type": "follower", "cost": 1, "atk": 1,
            "hp": 1, "keywords": [],
            "effects_v2": {"branches": [
                {"trigger": trig, "condition_type": "none",
                 "actions": [act]}], "keywords": [],
                "target_mode": "none"}}


def env_both(active):
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.decks = [[], []]
    env.active = active; env.turn = 5; env.hp = [10, 10]
    order = []
    orig = SVHeadlessEnv.execute_compiled_branches
    def spy(self, card_, trigger=None, owner=None, **kw):
        if trigger in ("last_words", "ally_follower_destroyed",
                       "opp_follower_destroyed"):
            order.append((trigger, owner, (card_ or {}).get("name")))
        return orig(self, card_, trigger=trigger, owner=owner, **kw)
    SVHeadlessEnv.execute_compiled_branches = spy
    boards = []
    for side in (0, 1):
        lw = Follower(card("LW%d" % side, "last_words",
                           {"action_type": "dmg_face",
                            "target": "opp_leader", "value": 1}),
                      summon_sick=False)
        w = Follower(card("W%d" % side, "ally_follower_destroyed",
                          {"action_type": "heal_leader",
                           "target": "my_leader", "value": 1}),
                     summon_sick=False)
        w.hp = 5
        boards.append([lw, w])
    env.boards = boards
    env.boards[0][0].hp = 0; env.boards[1][0].hp = 0
    return env, order, orig


class TestAF254(unittest.TestCase):
    def tearDown(self):
        if hasattr(self, "_orig"):
            SVHeadlessEnv.execute_compiled_branches = self._orig

    def test_simultaneous_turn_player_lw_first_then_watchers(self):
        # active=1：原逐方 cleanup 先結算 side0 且監視夾在
        # 對方謝幕曲前；修正後 LW1→LW0→W1→W0
        env, order, self._orig = env_both(active=1)
        owner = env._begin_simultaneous_damage()
        env._flush_simultaneous_damage(owner)
        self.assertEqual(order, [
            ("last_words", 1, "LW1"), ("last_words", 0, "LW0"),
            ("ally_follower_destroyed", 1, "W1"),
            ("ally_follower_destroyed", 0, "W0")])

    def test_simultaneous_active0_order(self):
        env, order, self._orig = env_both(active=0)
        env._cleanup_dead_both(0)
        self.assertEqual([o[2] for o in order],
                         ["LW0", "LW1", "W0", "W1"])

    def test_dead_watcher_no_ghost(self):
        # 監視源同批死亡：謝幕曲照發，被破壞監視不幽靈發動
        env, order, self._orig = env_both(active=0)
        env.boards[0][1].hp = 0  # W0 同批死（無謝幕曲分支）
        env._cleanup_dead_both(0)
        self.assertNotIn(("ally_follower_destroyed", 0, "W0"), order)
        self.assertIn(("last_words", 0, "LW0"), order)

    def test_leave_field_not_compiled_as_last_words(self):
        r = C("離場時，抽1張牌。")
        trigs = [b.get("trigger") for b in r["branches"]]
        self.assertNotIn("last_words", trigs)
        self.assertIn("left_field", trigs)  # AK254 已建模

    def test_destroyed_still_last_words(self):
        r = C("此從者被破壞時，抽1張牌。")
        self.assertIn("last_words",
                      [b.get("trigger") for b in r["branches"]])


if __name__ == "__main__":
    unittest.main()
