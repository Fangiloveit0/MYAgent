# -*- coding: utf-8 -*-
"""線V254：回合開始/結束、倒數、紋章、超進化保護刷新序。

官方/公開來源：超進化者在自己回合中受傷歸零且不被能力
破壞（不限超進化當回合，GameWith 超進化指南）；倒數於
持有者回合開始遞減。sim 真相為 _is_invincible 衍生判定，
immune_turn 為編碼通道旗標，兩者刷新須一致（Step207
先沉默後超進化特性仍生效，旗標不得以 silenced 誤清）。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(active=0):
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[{"name": "牌", "type": "spell", "cost": 1}
                  for _ in range(10)] for _ in range(2)]
    env.active = active; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.hp = [20, 20]
    env.amulet_entities = [[], []]; env.emblems = [[], []]
    env.amulet_count = [0, 0]
    return env


def _card(name, atk=2, hp=5, branches=None, **extra):
    d = {"name": name, "type": "follower", "cost": 2,
         "atk": atk, "hp": hp, "keywords": [],
         "effects_v2": {"branches": branches or [],
                        "keywords": [], "target_mode": "none"}}
    d.update(extra)
    return d


def _f(c):
    f = Follower(c, summon_sick=False)
    f.can_attack = True; f.can_face = True
    f.entered_this_turn = False
    return f


def _super(env, side=0, hp=5):
    a = _f(_card("超進化者", 2, hp))
    a.super_evolved = True; a.super_traits_active = True
    a.evolved = True
    a.immune_turn = side == env.active
    env.boards[side] = [a]
    return a


class TestSuperProtectionRefresh(unittest.TestCase):
    def test_silence_then_super_flag_survives_next_own_turn(self):
        env = _env()
        a = _f(_card("被沉默者")); a.silence()
        env.boards[0] = [a]
        env.step(122)  # 超進化
        self.assertTrue(a.immune_turn)
        env.step(158)  # 敵方回合：保護關閉
        self.assertFalse(a.immune_turn)
        self.assertFalse(env._is_invincible(0, a))
        env.step(158)  # 自己下一回合：保護與旗標皆恢復
        self.assertTrue(env._is_invincible(0, a))
        self.assertTrue(a.immune_turn)

    def test_effect_super_evolve_on_opp_turn_flag_off(self):
        # 敵方回合中效果超進化己方從者：當下非自己回合，
        # 不免傷、旗標不得亮；輪到自己回合才亮。
        env = _env(active=1)
        a = _f(_card("待超進化"))
        env.boards[0] = [a]
        src = {"name": "來源", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "super_evolve_follower",
                       "value": 1,
                       "target": "chosen_my_follower"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertTrue(a.super_evolved)
        self.assertFalse(env._is_invincible(0, a))
        self.assertFalse(a.immune_turn)
        env.step(158)  # 自己回合開始
        self.assertTrue(env._is_invincible(0, a))
        self.assertTrue(a.immune_turn)

    def test_end_phase_opp_trigger_cannot_hurt_super(self):
        # 自己回合結束階段仍屬自己回合：敵方 opp_end_of_turn
        # 紋章傷害/破壞不得傷超進化者。
        env = _env()
        a = _super(env)
        env.emblems[1] = [{
            "name": "紋章：敵", "effects_v2": {"branches": [{
                "trigger": "opp_end_of_turn", "actions": [
                    {"action_type": "dmg_all_opp_followers",
                     "value": 99},
                    {"action_type": "destroy_all_opp_followers",
                     "value": 1}]}],
                "keywords": [], "target_mode": "none"}}]
        env.step(158)
        self.assertEqual([(x.name, x.hp) for x in env.boards[0]],
                         [("超進化者", 5)])

    def test_start_phase_countdown_last_words_cannot_hurt(self):
        # 自己回合開始：倒數護符歸零謝幕曲全體傷害，
        # 超進化保護已刷新，不得受傷。
        env = _env(active=1)
        a = _super(env)
        am = {"name": "倒數護符", "type": "amulet", "cost": 2,
              "atk": 0, "hp": 0, "keywords": [],
              "effects_v2": {"branches": [{
                  "trigger": "last_words", "actions": [{
                      "action_type": "dmg_all_my_followers",
                      "value": 99}]}],
                  "keywords": [], "target_mode": "none"}}
        env.amulet_entities[0] = [{"card": am, "countdown": 1}]
        env.amulet_count[0] = 1
        env.step(158)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual([(x.name, x.hp) for x in env.boards[0]],
                         [("超進化者", 5)])
        self.assertTrue(a.immune_turn)

    def test_attack_bane_no_damage_no_destroy(self):
        # Nai 定版：超進化者攻擊敵從者不受傷害、不被必殺破壞。
        env = _env()
        a = _super(env)
        foe = _f(_card("必殺者", 9, 2))
        foe.bane = True
        env.boards[1] = [foe]
        env.step(128)
        self.assertEqual([(x.name, x.hp) for x in env.boards[0]],
                         [("超進化者", 5)])
        self.assertEqual(env.boards[1], [])


class TestCountdownOrder(unittest.TestCase):
    def test_start_trigger_before_countdown_decrement(self):
        # 紋章/護符回合開始效果先於倒數遞減（倒數1者
        # 開始效果仍發動，之後才到期）。
        env = _env(active=1)
        env.emblems[0] = [{
            "name": "紋章：甲", "countdown": 1,
            "effects_v2": {"branches": [
                {"trigger": "start_of_turn", "actions": [{
                    "action_type": "dmg_face", "value": 2,
                    "target": "opp_leader"}]},
                {"trigger": "last_words", "actions": [{
                    "action_type": "dmg_face", "value": 3,
                    "target": "opp_leader"}]}],
                "keywords": [], "target_mode": "none"}}]
        am = {"name": "倒數護符", "type": "amulet", "cost": 2,
              "atk": 0, "hp": 0, "keywords": [],
              "effects_v2": {"branches": [
                  {"trigger": "start_of_turn", "actions": [{
                      "action_type": "heal", "value": 1}]},
                  {"trigger": "last_words", "actions": [{
                      "action_type": "dmg_face", "value": 1,
                      "target": "opp_leader"}]}],
                  "keywords": [], "target_mode": "none"}}
        env.amulet_entities[0] = [{"card": am, "countdown": 1}]
        env.amulet_count[0] = 1
        env.hp[0] = 10
        env.step(158)
        self.assertEqual(env.hp[1], 20 - 2 - 3 - 1)
        self.assertEqual(env.hp[0], 11)
        self.assertEqual(env.emblems[0], [])
        self.assertEqual(env.amulet_entities[0], [])


if __name__ == "__main__":
    unittest.main()
