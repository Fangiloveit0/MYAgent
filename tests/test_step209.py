# -*- coding: utf-8 -*-
"""Step209 大批（四線稽核）：
1. 效果進化不進化已離場/死亡者；指定/隨機目標排除已進化者。
2. 回合開始/結束同時誘發：結算前離場者不幽靈觸發。
3. 紋章到期不進墓地身分池。
4. 策動條件未滿足不進合法 mask。
5. 單張手牌減費（secondary_value=1）只改 1 張。
6. 暫時減攻 clamp 後到期還原原值，不多還。
7. 複製體不繼承 once_per_turn 已用與策動已用。
8. 變身解除舊 cannot_attack 封鎖（未攻擊者依新形態）。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, atk=2, hp=5, branches=None, kw=None):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": atk, "hp": hp, "keywords": kw or [],
            "effects_v2": {"branches": branches or [],
                           "keywords": kw or [],
                           "target_mode": "none"}}


def _env():
    env = SVHeadlessEnv([], [], seed=209)
    env.hands = [[], []]
    env.decks = [[{"name": "牌%d" % i, "type": "spell", "cost": 1}
                  for i in range(10)],
                 [{"name": "敵牌", "type": "spell", "cost": 1}
                  for _ in range(10)]]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    env.amulet_entities = [[], []]; env.emblems = [[], []]
    return env


def _f(c):
    f = Follower(c, summon_sick=False)
    f.can_attack = True; f.can_face = True
    f.entered_this_turn = False
    return f


def _act(env, action, owner=0):
    src = {"name": "來源", "type": "spell", "cost": 1,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": [action]}],
               "keywords": [], "target_mode": "none"}}
    env.execute_compiled_branches(src, trigger="fanfare", owner=owner)


class TestEvolveGuard(unittest.TestCase):
    def test_dead_target_not_evolved(self):
        env = _env()
        watch = _f(_card("監視者", branches=[{
            "trigger": "ally_evolved", "actions": [{
                "action_type": "destroy_follower",
                "target": "chosen_my_follower"}]}]))
        a, b = _f(_card("甲")), _f(_card("乙", atk=10, hp=10))
        env.boards[0] = [a, b, watch]
        # 進化甲 -> 監視破壞最佳目標乙 -> 乙不應再被進化計數
        _act(env, {"action_type": "evolve_follower",
                   "target": "all_my_followers"})
        self.assertNotIn(b, env.boards[0])
        self.assertFalse(b.evolved)
        self.assertEqual(env.evolve_count[0], 2)  # 甲+監視者

    def test_chosen_skips_evolved(self):
        env = _env()
        big = _f(_card("大", atk=10, hp=10)); big.evolved = True
        small = _f(_card("小", atk=1, hp=1))
        env.boards[0] = [big, small]
        _act(env, {"action_type": "evolve_follower",
                   "target": "chosen_my_follower"})
        self.assertTrue(small.evolved)
        self.assertEqual(env.evolve_count[0], 1)


class TestGhostTriggers(unittest.TestCase):
    def test_end_of_turn_destroyed_no_ghost(self):
        env = _env()
        killer = _f(_card("殺手", branches=[{
            "trigger": "end_of_turn", "actions": [{
                "action_type": "destroy_follower",
                "target": "chosen_my_follower"}]}]))
        victim = _f(_card("受害", atk=10, hp=1, branches=[{
            "trigger": "end_of_turn", "actions": [{
                "action_type": "dmg_face", "value": 3,
                "target": "opp_leader"}]}]))
        env.boards[0] = [killer, victim]
        env.step(158)  # 結束回合
        self.assertEqual(env.hp[1], 20)

    def test_emblem_expire_not_in_graveyard_pool(self):
        env = _env()
        emb = {"name": "紋章：測試", "type": "amulet", "cost": 0,
               "countdown": 1,
               "effects_v2": {"branches": [{
                   "trigger": "last_words", "actions": [{
                       "action_type": "dmg_face", "value": 2,
                       "target": "opp_leader"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.emblems[0] = [emb]
        env._expire_emblem(0, emb)
        self.assertEqual(env.hp[1], 18)
        self.assertNotIn(emb, env.graveyard_cards[0])


class TestEngageCondition(unittest.TestCase):
    def test_unmet_condition_not_legal(self):
        env = _env()
        card = {"name": "策動護符", "type": "amulet", "cost": 2,
                "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": {"branches": [{
                    "trigger": "act", "act_cost": 1,
                    "condition_type": "threshold",
                    "condition_metric": "my_hand_count",
                    "condition_op": ">=",
                    "condition_threshold": 99,
                    "actions": [{"action_type": "draw",
                                 "value": 1}]}],
                    "keywords": [], "target_mode": "none"}}
        env.amulet_entities[0] = [{"card": card, "countdown": None}]
        self.assertEqual(env.get_legal_mask()[160], 0.0)


class TestCostReduceSingle(unittest.TestCase):
    def test_secondary_one_only_one_card(self):
        env = _env()
        env.hands[0] = [{"name": "卡%d" % i, "type": "follower",
                         "cost": 5, "atk": 5, "hp": 5}
                        for i in range(3)]
        _act(env, {"action_type": "cost_reduce_hand", "value": 2,
                   "secondary_value": 1, "target_count": 1})
        costs = sorted(env._effective_cost(c) for c in env.hands[0])
        self.assertEqual(costs, [3, 5, 5])


class TestTempBuffClamp(unittest.TestCase):
    def test_negative_temp_buff_restores_exact(self):
        env = _env()
        f = _f(_card("弱", atk=1, hp=5))
        env.boards[0] = [f]
        _act(env, {"action_type": "buff_follower", "value": -2,
                   "secondary_value": 0,
                   "target": "chosen_my_follower",
                   "duration": "until_end_of_turn"})
        self.assertEqual(f.atk, 0)
        f.remove_temp_effects(own_turn_end=True)
        self.assertEqual(f.atk, 1)


class TestCopyAndTransform(unittest.TestCase):
    def test_copy_resets_once_and_acted(self):
        env = _env()
        f = _f(_card("原體"))
        f.once_used_branches = {("ally_follower_entered", 0, 0)}
        f.acted_this_turn = True
        env.boards[0] = [f]
        _act(env, {"action_type": "copy_follower", "value": 1,
                   "target": "chosen_my_follower"})
        self.assertEqual(len(env.boards[0]), 2)
        clone = env.boards[0][1]
        self.assertEqual(clone.once_used_branches, set())
        self.assertFalse(clone.acted_this_turn)

    def test_transform_clears_cannot_attack_block(self):
        env = _env()
        f = _f(_card("被封"))
        f.apply_keyword("cannot_attack")
        f.can_attack = False; f.can_face = False
        env.boards[0] = [f]
        _act(env, {"action_type": "transform_follower",
                   "target": "chosen_my_follower",
                   "token_name": "壯麗大神隼", "value": 4,
                   "hp_value": 4, "keyword": "storm"})
        new_f = env.boards[0][0]
        self.assertFalse(new_f.cannot_attack)
        self.assertTrue(new_f.can_attack)
        self.assertTrue(new_f.can_face)


if __name__ == "__main__":
    unittest.main()
