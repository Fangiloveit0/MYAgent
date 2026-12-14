# -*- coding: utf-8 -*-
"""線B14 手牌觸發稽核：事件時快照＋巢狀分派。

修前：手牌觸發在事件結算後才分派給當下手牌，結算中
抽入/加入手牌者誤收該事件（打出抽牌法術抽到香風減費、
進化抽到嫣花減費、進場/策動抽到對應卡減費、增幅中
抽入者收剩餘增幅次數）；且 _in_hand_trigger 全域旗標
吞掉手牌分支內新事件的手牌觸發（增幅計數有加但
【魔力增幅時】分支不發、巢狀進化手牌不減費）。
同 Step115C 出牌場上快照、Step211 card_drawn 快照。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, cost=5, branches=None, typ="follower"):
    return {"id": name, "name": name, "type": typ, "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}


def _red(trigger, value=1):
    return {"trigger": trigger, "condition_type": "none",
            "actions": [{"action_type": "cost_reduce_self",
                         "value": value}]}


def _draw_branch(trigger):
    return {"trigger": trigger, "condition_type": "none",
            "actions": [{"action_type": "draw", "value": 1}]}


class TestLineB14(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=14)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)]
                     for _ in range(2)]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.ep = [2, 2]; env.sep = [2, 2]
        env.turn = 8
        return env

    def _hand(self, env, name):
        return next(c for c in env.hands[0] if c["name"] == name)

    def test_card_played_drawn_card_not_triggered(self):
        env = self._env()
        env.decks[0].append(_card("抽到的香風", 4,
                                  [_red("hand_card_played")]))
        stayed = _card("原本在手", 4, [_red("hand_card_played")])
        env.hands[0] = [_card("抽牌法術", 1,
                               [_draw_branch("fanfare")], "spell"),
                        stayed]
        env.step(0)
        self.assertEqual(
            self._hand(env, "抽到的香風").get("cost_reduction"),
            None)
        self.assertEqual(stayed.get("cost_reduction"), 1)

    def test_evolve_drawn_card_not_triggered(self):
        env = self._env()
        env.decks[0].append(_card("抽到的嫣花", 4,
                                  [_red("hand_ally_evolved")]))
        stayed = _card("原本在手", 4, [_red("hand_ally_evolved")])
        env.hands[0] = [stayed]
        env.boards[0] = [Follower(
            _card("進化抽牌", 2, [_draw_branch("evolve")]))]
        env.step(117)
        self.assertEqual(
            self._hand(env, "抽到的嫣花").get("cost_reduction"),
            None)
        self.assertEqual(stayed.get("cost_reduction"), 1)

    def test_entered_and_act_drawn_card_not_triggered(self):
        env = self._env()
        env.decks[0].append(_card("抽到的天斧", 4,
                                  [_red("hand_ally_entered")]))
        entered = Follower(_card("進場抽牌", 2,
                                 [_draw_branch("self_entered")]))
        env.boards[0] = [entered]
        env._record_follower_entered(0, entered)
        self.assertEqual(
            self._hand(env, "抽到的天斧").get("cost_reduction"),
            None)

        env = self._env()
        env.decks[0].append(_card("抽到的諮詢員", 4,
                                  [_red("hand_amulet_act")]))
        amu = _card("策動護符", 1, [{
            "trigger": "act", "act_cost": 0,
            "condition_type": "none",
            "actions": [{"action_type": "draw", "value": 1}]}],
            "amulet")
        env.amulet_entities[0] = [{"card": amu, "countdown": None}]
        self.assertEqual(env._try_act(amu, owner=0, manual=True), 1)
        self.assertEqual(
            self._hand(env, "抽到的諮詢員").get("cost_reduction"),
            None)

    def test_spellboost_drawn_card_not_triggered(self):
        env = self._env()
        env.decks[0].append(_card("抽到的增幅", 4,
                                  [_red("hand_spellboost")]))
        env.hands[0] = [_card("增幅抽牌", 4,
                               [_draw_branch("hand_spellboost")])]
        env._apply_spellboost_to_hand(0, 2)
        # Step237：增幅2次為逐次結算，第一次抽入者吃第二次
        # 計數與【魔力增幅時】觸發（原快照使計數/觸發不一致）
        drawn = self._hand(env, "抽到的增幅")
        self.assertEqual(drawn.get("spellboost_count"), 1)
        self.assertEqual(drawn.get("cost_reduction"), 1)

    def test_nested_hand_triggers_dispatch(self):
        # 手牌分支內增幅：計數與【魔力增幅時】分支皆發
        env = self._env()
        sb = _card("增幅減費", 4, [_red("hand_spellboost")])
        tc = _card("使用觸發增幅", 4, [{
            "trigger": "hand_card_played", "condition_type": "none",
            "actions": [{"action_type": "spellboost_hand",
                         "value": 1}]}])
        env.hands[0] = [_card("打出的卡", 1), tc, sb]
        env.step(0)
        got = self._hand(env, "增幅減費")
        self.assertEqual(got.get("spellboost_count"), 1)
        self.assertEqual(got.get("cost_reduction"), 1)

        # 手牌分支內進化：手牌進化觸發照常減費
        env = self._env()
        ev = _card("進化減費", 4, [_red("hand_ally_evolved")])
        tc = _card("使用觸發進化", 4, [{
            "trigger": "hand_card_played", "condition_type": "none",
            "actions": [{"action_type": "evolve_follower",
                         "value": 0,
                         "target": "chosen_my_follower"}]}])
        env.boards[0] = [Follower(_card("場上", 2))]
        env.hands[0] = [_card("打出的卡", 1), tc, ev]
        env.step(0)
        self.assertTrue(env.boards[0][0].evolved)
        self.assertEqual(ev.get("cost_reduction"), 1)


if __name__ == "__main__":
    unittest.main()
