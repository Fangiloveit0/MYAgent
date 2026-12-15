# -*- coding: utf-8 -*-
"""線CF255 敵方使用護符/從者監視分派。

修前（base 0ed7843 實測）：「敵方使用護符（卡）時／
從者（卡）時」compile 一律 unsupported 漏發；手牌版
「手牌中，當敵方使用從者卡時」誤歸 fanfare 打出即發
且 needs_llm=False；sim 無 opp_card_played 分派，覆寫
手寫亦永不發動。

修後：compile 映射 opp_card_played／
hand_opp_card_played + event_filter_type
（amulet 含倒數、明示倒數限 countdown_amulet、
follower）；sim 出牌時快照對方場上/護符/紋章/手牌
分派，owner=監視者側，context_follower=剛打出從者。
敵方使用法術/卡片（無類型限定）與雙方/任何玩家版
不在本線範圍，維持 unsupported 抑制。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _branches(text):
    return C(text, "測試", "follower").get("branches", [])


def _card(name, cost=1, branches=None, typ="follower", **kw):
    c = {"id": name, "name": name, "type": typ, "cost": cost,
         "atk": 2, "hp": 2, "keywords": [],
         "effects_v2": {"branches": branches or []}}
    c.update(kw)
    return c


def _watch(filter_type, action=None, trigger="opp_card_played"):
    br = {"trigger": trigger, "condition_type": "none",
          "actions": [action or {"action_type": "draw",
                                 "value": 1}]}
    if filter_type:
        br["event_filter_type"] = filter_type
    return br


class TestCompileCF255(unittest.TestCase):
    def test_opp_amulet_follower_phrases(self):
        for text, want in (
                ("敵方使用護符時，抽1張牌。", "amulet"),
                ("敵方使用護符卡時，抽1張牌。", "amulet"),
                ("當敵方使用護符卡時，抽1張牌。", "amulet"),
                ("每當敵方使用倒數護符卡時，抽1張牌。",
                 "countdown_amulet"),
                ("敵方使用倒數護符時，抽1張牌。",
                 "countdown_amulet"),
                ("敵方使用從者時，抽1張牌。", "follower"),
                ("敵方使用從者卡時，抽1張牌。", "follower"),
                ("當敵方使用從者卡時，抽1張牌。", "follower"),
                ("對手使用護符卡時，抽1張牌。", "amulet"),
                ("對手使用從者卡時，抽1張牌。", "follower")):
            r = C(text, "測試", "follower")
            bs = r.get("branches", [])
            self.assertEqual(len(bs), 1, text)
            self.assertEqual(bs[0]["trigger"],
                             "opp_card_played", text)
            self.assertEqual(bs[0].get("event_filter_type"),
                             want, text)
            self.assertFalse(r["needs_llm"], text)

    def test_hand_opp_phrases_not_fanfare(self):
        for text, want in (
                ("手牌中敵方使用護符卡時，抽1張牌。", "amulet"),
                ("手牌中，當敵方使用從者卡時，抽1張牌。",
                 "follower"),
                ("手牌中：每當對手使用倒數護符時，此卡費用-1。",
                 "countdown_amulet")):
            r = C(text, "測試", "follower")
            bs = r.get("branches", [])
            self.assertEqual(len(bs), 1, text)
            self.assertEqual(bs[0]["trigger"],
                             "hand_opp_card_played", text)
            self.assertEqual(bs[0].get("event_filter_type"),
                             want, text)
            self.assertFalse(r["needs_llm"], text)

    def test_out_of_scope_still_suppressed(self):
        # 敵方使用法術/卡片（無類型）、雙方/任何玩家、
        # 自己使用護符卡：不在本線範圍，維持抑制不誤發
        # 敵方使用卡片 BG255、自己使用護符 BZ/BU255 已建模
        for text in ("敵方使用法術卡時，抽1張牌。",
                     "雙方使用護符卡時，抽1張牌。",
                     "任何玩家使用從者卡時，抽1張牌。"):
            self.assertEqual(
                [b["trigger"] for b in _branches(text)],
                ["unsupported"], text)


class TestSimCF255(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=255)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)]
                     for _ in range(2)]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.ep = [2, 2]
        env.sep = [2, 2]; env.turn = 8
        return env

    def _play(self, env, card):
        env.hands[0] = [card]
        self.assertTrue(env.step(0))

    def test_board_watcher_amulet_only(self):
        env = self._env()
        env.boards[1] = [Follower(_card(
            "監視者", branches=[_watch("amulet")]))]
        self._play(env, _card("普通護符", typ="amulet"))
        self.assertEqual(len(env.hands[1]), 1)  # 監視者側抽牌
        self._play(env, _card("普通從者"))
        self._play(env, _card("普通法術", typ="spell"))
        self.assertEqual(len(env.hands[1]), 1)

    def test_board_watcher_follower_and_context(self):
        env = self._env()
        # 使其獲得守護：context_follower 須為剛打出從者
        env.boards[1] = [Follower(_card("監視者", branches=[
            _watch("follower", {
                "action_type": "gain_keyword",
                "keyword": "ward",
                "target": "entered_follower"})]))]
        self._play(env, _card("被監視從者"))
        self.assertTrue(env.boards[0][0].ward)
        self._play(env, _card("普通護符", typ="amulet"))
        self.assertEqual(len(env.amulet_entities[0]), 1)

    def test_countdown_filter_matrix(self):
        # amulet 監視含倒數護符；countdown_amulet 監視
        # 只認帶倒數者（type=3／countdown 欄位）
        env = self._env()
        env.boards[1] = [
            Follower(_card("護符監視",
                           branches=[_watch("amulet")])),
            Follower(_card("倒數監視", branches=[
                _watch("countdown_amulet")]))]
        self._play(env, _card("普通護符", typ="amulet"))
        self.assertEqual(len(env.hands[1]), 1)
        self._play(env, _card("倒數護符", typ=3, countdown=2))
        self.assertEqual(len(env.hands[1]), 3)

    def test_amulet_and_emblem_watchers(self):
        env = self._env()
        amu = _card("監視護符", typ="amulet",
                    branches=[_watch("follower")])
        env._enter_amulet_entity(1, amu)
        env.emblems[1] = [_card("監視紋章", typ="spell",
                                branches=[_watch("follower")])]
        self._play(env, _card("普通從者"))
        self.assertEqual(len(env.hands[1]), 2)
        self._play(env, _card("普通護符", typ="amulet"))
        self.assertEqual(len(env.hands[1]), 2)

    def test_hand_watcher_and_own_side_not_triggered(self):
        env = self._env()
        held = _card("手牌監視", cost=4, branches=[
            _watch("amulet",
                   {"action_type": "cost_reduce_self",
                    "value": 1},
                   trigger="hand_opp_card_played")])
        env.hands[1] = [held]
        # 自己側手牌同名分支不應被自己出牌觸發
        own = _card("自己手牌", cost=4, branches=[
            _watch("amulet",
                   {"action_type": "cost_reduce_self",
                    "value": 1},
                   trigger="hand_opp_card_played")])
        env.hands[0] = [_card("普通護符", typ="amulet"), own]
        self.assertTrue(env.step(0))
        self.assertEqual(held.get("cost_reduction"), 1)
        self.assertIsNone(own.get("cost_reduction"))

    def test_watcher_removed_during_fanfare_no_fire(self):
        env = self._env()
        env.boards[1] = [Follower(_card(
            "監視者", branches=[_watch("follower")]))]
        killer = _card("入場破壞", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "destroy_follower",
                         "target": "chosen_opp_follower"}]}])
        env.hands[0] = [killer]
        # action 2 = c_idx0, t_idx2（指定敵方場上第1格）
        self.assertTrue(env.step(2))
        self.assertEqual(len(env.hands[1]), 0)


if __name__ == "__main__":
    unittest.main()
