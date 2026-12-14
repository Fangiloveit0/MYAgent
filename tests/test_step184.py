# -*- coding: utf-8 -*-
"""Step184：進化/超進化觸發區分（Nai 確認）。

【進化時】括號＝須使用進化點（普通+超進化皆算，超進化
同時觸發【進化時】與【超進化時】）；無括號「進化時」
監視包含自動進化（兔子）與超進化。兔子無手牌可消失
照樣進化。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=184)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 7
    env.ep = [2, 2]; env.sep = [2, 2]
    return env


def _watcher(env):
    card = {"name": "進化監視者", "type": "follower", "cost": 2,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "ally_evolved", "actions": [
                    {"action_type": "heal", "value": 1,
                     "target": "my_leader"}]}],
                "keywords": [], "target_mode": "none"}}
    f = Follower(card, summon_sick=False)
    env.boards[0].append(f)
    return f


def _hand_card(env):
    card = {"name": "手牌進化減費", "type": "spell", "cost": 5,
            "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"branches": [
                {"trigger": "hand_ally_evolved", "actions": [
                    {"action_type": "cost_reduce_self",
                     "value": 1}]},
                {"trigger": "hand_ally_super_evolved", "actions": [
                    {"action_type": "cost_reduce_self",
                     "value": 2}]}],
                "keywords": [], "target_mode": "none"}}
    env.hands[0].append(card)
    return card


def _target(env):
    card = {"name": "進化對象", "type": "follower", "cost": 3,
            "atk": 3, "hp": 3, "keywords": [],
            "effects_v2": {"branches": [
                {"trigger": "evolve", "actions": [
                    {"action_type": "dmg_face", "value": 2,
                     "target": "opp_leader"}]},
                {"trigger": "super_evolve", "actions": [
                    {"action_type": "dmg_face", "value": 3,
                     "target": "opp_leader"}]}],
                "keywords": [], "target_mode": "none"}}
    f = Follower(card, summon_sick=False)
    env.boards[0].append(f)
    return f


class TestEvolveTriggers(unittest.TestCase):
    def test_point_super_fires_both(self):
        env = _env(); env.hp = [18, 20]
        _watcher(env); hand = _hand_card(env); _target(env)
        self.assertTrue(env.step(122 + 1))  # 超進化第2隻
        self.assertEqual(env.hp[1], 15)     # 【進化時】2+【超】3
        self.assertEqual(env.hp[0], 19)     # ally_evolved 監視
        self.assertEqual(hand.get("cost_reduction"), 3)  # 1+2

    def test_auto_evolve_no_bracket_but_watcher(self):
        env = _env(); env.hp = [18, 20]
        _watcher(env); hand = _hand_card(env); f = _target(env)
        src = {"name": "自動進化來源", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "evolve_follower",
                        "target": "chosen_my_follower"}]}],
                   "keywords": [], "target_mode": "my_follower"}}
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0, self_follower=f)
        self.assertTrue(f.evolved)
        self.assertEqual(env.hp[1], 20)     # 【進化時】不觸發
        self.assertEqual(env.hp[0], 19)     # 進化時監視觸發
        self.assertEqual(hand.get("cost_reduction"), 1)

    def test_auto_super_no_bracket_super(self):
        # 【超進化時】最嚴格：一定要用超進化點，效果自動
        # 超進化不觸發【進化時】/【超進化時】，只觸發無括號監視
        env = _env(); env.hp = [18, 20]
        _watcher(env); hand = _hand_card(env); f = _target(env)
        src = {"name": "自動超進化來源", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "super_evolve_follower",
                        "target": "chosen_my_follower"}]}],
                   "keywords": [], "target_mode": "my_follower"}}
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0, self_follower=f)
        self.assertTrue(f.super_evolved)
        self.assertEqual(env.hp[1], 20)     # 括號分支皆不觸發
        self.assertEqual(env.hp[0], 19)     # ally_evolved 監視
        self.assertEqual(hand.get("cost_reduction"), 3)

    def test_rabbit_evolves_with_empty_hand(self):
        env = _env()
        hit = lookup_token("地害之兔")
        card = {"name": "地害之兔", "type": "follower", "cost": 2,
                "atk": 1, "hp": 1, "keywords": [],
                "effects_v2": hit["effects_v2"]}
        f = Follower(card, summon_sick=True)
        env.boards[0] = [f]
        env.hands[0] = []                   # 無手牌可消失
        env._record_follower_entered(0, f)
        self.assertTrue(f.evolved)
        self.assertEqual((f.atk, f.hp), (3, 3))


if __name__ == "__main__":
    unittest.main()
