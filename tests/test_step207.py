# -*- coding: utf-8 -*-
"""Step207 大批（三線稽核）：
1. 墓地回收 filter/token_name 無符合者不憑空生成、不扣墓地。
2. 先沉默後超進化：超進化系統特性（無敵/追擊）仍生效；
   先超進化後沉默則失去。
3. 戰鬥傷害同時結算（Step205 已修，本檔鎖回歸）：
   防禦者/攻擊者受傷增攻不放大本次交換。
4. 融合卡回手 fused_count 歸零，無素材重打不觸發融合條件；
   手牌拉怪保留手牌融合狀態。
5. 紋章 once_per_turn / sequence 狀態跟隨 env clone。
（變身攻擊權官方依據未查證，不翻 Step72B 定版。）
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, atk=2, hp=5, kw=None, **extra):
    d = {"name": name, "type": "follower", "cost": 2,
         "atk": atk, "hp": hp, "keywords": kw or []}
    d.update(extra)
    return d


def _env():
    env = SVHeadlessEnv([], [], seed=207)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[{"name": "牌%d" % i, "type": "spell", "cost": 1}
                  for i in range(10)],
                 [{"name": "敵牌", "type": "spell", "cost": 1}
                  for _ in range(10)]]
    env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 7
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


class TestGraveyardRecoverNoMatch(unittest.TestCase):
    def test_filter_type_no_match_no_phantom(self):
        env = _env()
        env.graveyard = [1, 0]
        env.graveyard_cards = [[_card("墓地從者")], []]
        _act(env, {"action_type": "add_to_hand", "value": 1,
                   "source": "graveyard", "filter_type": "spell"})
        self.assertEqual(env.hands[0], [])
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual([c["name"] for c in env.graveyard_cards[0]],
                         ["墓地從者"])

    def test_token_name_no_match_no_phantom(self):
        env = _env()
        env.graveyard = [1, 0]
        env.graveyard_cards = [[_card("甲")], []]
        _act(env, {"action_type": "add_to_hand", "value": 1,
                   "source": "graveyard", "token_name": "乙"})
        self.assertEqual(env.hands[0], [])
        self.assertEqual(env.graveyard[0], 1)

    def test_match_still_recovers(self):
        env = _env()
        env.graveyard = [1, 0]
        env.graveyard_cards = [[_card("墓地從者")], []]
        _act(env, {"action_type": "add_to_hand", "value": 1,
                   "source": "graveyard", "filter_type": "follower"})
        self.assertEqual([c["name"] for c in env.hands[0]], ["墓地從者"])
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.graveyard_cards[0], [])

    def test_shadow_follower_beyond_identities_generates(self):
        # 影子計數1、身分清單只有剛打出的法術：未識別從者
        # 仍在墓地，回收從者維持生成近似（step22 情境）。
        env = _env()
        env.graveyard = [1, 0]
        env.graveyard_cards = [[{"name": "法術", "type": "spell",
                                  "cost": 1}], []]
        _act(env, {"action_type": "add_to_hand", "value": 1,
                   "source": "graveyard", "filter_type": "follower"})
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.graveyard[0], 0)

    def test_shadow_only_still_generates(self):
        # 身分清單空、只有影子計數：既有文件化近似維持生成
        env = _env()
        env.graveyard = [1, 0]
        env.graveyard_cards = [[], []]
        _act(env, {"action_type": "add_to_hand", "value": 1,
                   "source": "graveyard", "filter_type": "spell"})
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.graveyard[0], 0)


class TestSilenceThenSuperEvolve(unittest.TestCase):
    def test_invincible_and_pursuit_after_silence(self):
        env = _env()
        a = _f(_card("被沉默者", 2, 5)); a.silence()
        env.boards[0] = [a]
        env.boards[1] = [_f(_card("守", 4, 4))]
        env.step(122)  # 超進化 -> 5/8
        self.assertTrue(env._is_invincible(0, a))
        env.step(128)  # 攻擊 4/4
        self.assertEqual([(x.name, x.hp) for x in env.boards[0]],
                         [("被沉默者", 8)])
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 19)  # 追擊 1 傷

    def test_silence_after_super_evolve_loses_traits(self):
        env = _env()
        a = _f(_card("超進化者", 2, 5))
        env.boards[0] = [a]
        env.boards[1] = [_f(_card("守", 4, 4))]
        env.step(122)
        a.silence()
        self.assertFalse(env._is_invincible(0, a))
        env.step(128)
        self.assertEqual(env.boards[0][0].hp, 4)  # 8-4
        self.assertEqual(env.hp[1], 20)  # 無追擊

    def test_effect_super_evolve_after_silence(self):
        env = _env()
        a = _f(_card("被沉默者", 2, 5)); a.silence()
        env.boards[0] = [a]
        _act(env, {"action_type": "super_evolve_follower", "value": 1,
                   "target": "chosen_my_follower"})
        self.assertTrue(a.super_evolved)
        self.assertTrue(env._is_invincible(0, a))


class TestCombatSimultaneous(unittest.TestCase):
    def test_defender_damaged_buff_not_amplify_counter(self):
        c = _card("受傷增攻", 2, 10, effects_v2={"branches": [{
            "trigger": "follower_damaged",
            "actions": [{"action_type": "buff_self", "value": 5,
                         "secondary_value": 0}]}],
            "keywords": [], "target_mode": "none"})
        env = _env()
        a = _f(_card("攻", 3, 10)); d = _f(c)
        env.boards[0] = [a]; env.boards[1] = [d]
        env.step(128)
        self.assertEqual(a.hp, 8)   # 反擊以原 atk 2 計
        self.assertEqual((d.atk, d.hp), (7, 7))  # 增攻仍結算

    def test_attacker_damaged_trigger_after_exchange(self):
        c = _card("攻受傷增攻", 3, 10, effects_v2={"branches": [{
            "trigger": "follower_damaged",
            "actions": [{"action_type": "buff_self", "value": 5,
                         "secondary_value": 0}]}],
            "keywords": [], "target_mode": "none"})
        env = _env()
        a = _f(c); d = _f(_card("守", 2, 10))
        env.boards[0] = [a]; env.boards[1] = [d]
        env.step(128)
        self.assertEqual(d.hp, 7)   # 攻擊傷害以原 atk 3 計
        self.assertEqual((a.atk, a.hp), (8, 8))


class TestFusionBounceReset(unittest.TestCase):
    def _fusion_env(self):
        env = _env()
        fusion = {"name": "融合者", "type": "follower", "cost": 2,
                  "atk": 2, "hp": 2, "keywords": [],
                  "effects_v2": {"fusion_target": "卡片", "branches": [
                      {"trigger": "fanfare",
                       "condition_type": "threshold",
                       "condition_metric": "fused_count",
                       "condition_threshold": 1,
                       "actions": [{"action_type": "dmg_face", "value": 3,
                                    "target": "opp_leader"}]}],
                      "keywords": [], "target_mode": "none"}}
        mat = {"name": "素材", "type": "follower", "cost": 1,
               "atk": 1, "hp": 1, "keywords": []}
        env.hands[0] = [fusion, mat]
        return env

    def test_bounce_replay_no_free_fusion(self):
        env = self._fusion_env()
        env.step(165 + 1)  # Step206 融合自選：融合者融素材
        env.step(0)  # 打出已融合者
        self.assertEqual(env.hp[1], 17)
        _act(env, {"action_type": "bounce_follower", "value": 1,
                   "target": "chosen_my_follower"})
        self.assertEqual(env.hands[0][0].get("fused_count", 0), 0)
        env.cur_pp[0] = 10
        env.step(0)  # 無素材重打
        self.assertEqual(env.hp[1], 17)

    def test_hand_pull_keeps_fused_state(self):
        env = _env()
        fused = _card("已融合", 2, 2)
        fused["fused_count"] = 1
        env.hands[0] = [fused]
        _act(env, {"action_type": "summon_from_deck", "value": 1,
                   "source": "hand"})
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(
            env.boards[0][0].card_data.get("fused_count"), 1)


class TestEmblemCloneOnce(unittest.TestCase):
    def test_once_per_turn_survives_clone(self):
        env = _env()
        emblem = {"name": "紋章：測試", "type": "amulet", "cost": 0,
                  "atk": 0, "hp": 0, "keywords": [],
                  "effects_v2": {"is_emblem": True, "branches": [
                      {"trigger": "leader_healed",
                       "once_per_turn": True,
                       "actions": [{"action_type": "dmg_face",
                                    "value": 2,
                                    "target": "opp_leader"}]}],
                      "keywords": [], "target_mode": "none"}}
        env.emblems[0] = [emblem]; env.hp = [10, 20]
        env._heal_leader(0, 1)
        self.assertEqual(env.hp, [11, 18])
        clone = env.clone()
        clone._heal_leader(0, 1)
        self.assertEqual(clone.hp, [12, 18])  # 不重複觸發
        env._heal_leader(0, 1)
        self.assertEqual(env.hp, [12, 18])


if __name__ == "__main__":
    unittest.main()
