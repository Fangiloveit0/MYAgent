# -*- coding: utf-8 -*-
"""Step111 B 組草稿測試：戰鬥與關鍵字（未執行，待協調員整合後跑）。

覆蓋 REPORT_B.md 修復清單 B-1／B-2／B-3a／B-3b／B-4 與兩項回歸鎖定
（守護＋潛行、吸血僅攻擊時）。B-5 測試以 skip 標記（修復後啟用）。
測試預期皆以官方規則為依據，見各方法 docstring 來源標註。

注意：本檔置於 step111_B/ 草稿目錄，未寫入共用 tests/；整合時移入
tests/test_step111_b.py 並跑全量測試。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "step111", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(card_id, name, cost=1, atk=1, hp=1, **extra):
    card = {
        "card_id": card_id,
        "name": name,
        "type": "follower",
        "cost": cost,
        "atk": atk,
        "hp": hp,
        "life": hp,
        "keywords": [],
        "effects_v2": {"branches": []},
    }
    card.update(extra)
    return card


def _follower(card, summon_sick=False):
    return Follower(card, summon_sick=summon_sick)


def _env(my_board, opp_board, turn=5, hp0=20, hp1=20):
    env = SVHeadlessEnv([], [])
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [my_board, opp_board]
    env.active = 0
    env.turn = turn
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.hp = [hp0, hp1]
    env.max_hp_leader = [20, 20]
    return env


def _attack_action(att_idx, tgt_idx):
    """tgt_idx：0=打臉，1..5=敵方從者序+1。"""
    return 127 + att_idx * 6 + tgt_idx


def _target_follower(side="opp_follower"):
    """指定型入場曲從者（mask 用）：無合法目標時本體仍可無目標進場。"""
    return _card("t_fol", "指定從者", cost=1, atk=1, hp=1,
                 target=side,
                 effects_v2={"branches": [{"trigger": "fanfare", "actions": [
                     {"action_type": "dmg_follower",
                      "target": "chosen_opp_follower" if side == "opp_follower"
                      else "chosen_my_follower", "value": 1}]}]})


class TestBaneIgnoresZeroDamage(unittest.TestCase):
    """B-1：必殺不看實際傷害（GameWith 必殺說明／SV Evolve 12.14.2.1）。"""

    def test_bane_kills_through_barrier_attacker(self):
        env = _env(
            [_follower(_card("b1", "必殺者", atk=2, hp=6,
                             keywords=["bane"]))],
            [_follower(_card("d1", "障壁者", atk=5, hp=5,
                             keywords=["barrier"]))])
        env.step(_attack_action(0, 1))
        self.assertEqual(len(env.boards[1]), 0)  # 防禦方被必殺破壞
        self.assertEqual(env.boards[0][0].hp, 1)  # 攻擊方受 5 反擊存活

    def test_bane_kills_attacker_through_barrier(self):
        env = _env(
            [_follower(_card("a1", "障壁攻擊者", atk=5, hp=5,
                             keywords=["barrier"]))],
            [_follower(_card("b2", "必殺防禦者", atk=2, hp=2,
                             keywords=["bane"]))])
        env.step(_attack_action(0, 1))
        # 攻擊方雖被障壁擋下反擊傷害（0 傷），仍被防禦方必殺破壞；
        # 防禦方被 5 傷破壞。
        self.assertEqual(len(env.boards[0]), 0)
        self.assertEqual(len(env.boards[1]), 0)


class TestZeroAttackCanAttack(unittest.TestCase):
    """B-2：攻擊力 0 的從者仍可攻擊（GameWith 必殺說明／SV Evolve Q&A）。"""

    def test_zero_attack_follower_can_attack(self):
        env = _env([_follower(_card("z1", "零攻者", atk=0, hp=3))], [])
        mask = env.get_legal_mask()
        self.assertEqual(mask[_attack_action(0, 0)], 1.0)  # 打臉合法
        env.step(_attack_action(0, 0))
        self.assertEqual(env.hp[1], 20)  # 0 傷
        self.assertFalse(env.boards[0][0].can_attack)

    def test_zero_attack_bane_kills(self):
        env = _env(
            [_follower(_card("z2", "零攻必殺", atk=0, hp=3,
                             keywords=["bane"]))],
            [_follower(_card("d2", "大怪", atk=5, hp=5))])
        env.step(_attack_action(0, 1))
        self.assertEqual(len(env.boards[1]), 0)  # 必殺破壞
        self.assertEqual(len(env.boards[0]), 0)  # 攻擊方被 5 反擊破壞


class TestAmbushTargeting(unittest.TestCase):
    """B-3a：潛行不可被敵方能力指定（Fandom／Champion's Battle Glossary）。"""

    def test_ambush_cannot_be_targeted_by_enemy(self):
        env = _env([], [_follower(_card("am1", "潛行者", atk=2, hp=2,
                                        keywords=["ambush"]))])
        act = {"action_type": "dmg_follower",
               "target": "chosen_opp_follower"}
        got = env._resolve_targets(act, 0, 2, 0, -1, None, None, "")
        self.assertEqual(got, [])

    def test_ambush_can_be_hit_by_random_and_aoe(self):
        # 非指定類效果可命中潛行者（巴哈姆特：隨機／全場可解）。
        env = _env([], [_follower(_card("am2", "潛行者", atk=2, hp=2,
                                        keywords=["ambush"]))])
        act = {"action_type": "dmg_follower",
               "target": "random_opp_follower"}
        got = env._resolve_targets(act, 0, 2, -1, -1, None, None, "")
        self.assertEqual(len(got), 1)
        act_all = {"action_type": "dmg_all_opp",
                   "target": "all_opp_followers"}
        got_all = env._resolve_targets(act_all, 0, 2, -1, -1,
                                       None, None, "")
        self.assertEqual(len(got_all), 1)

    def test_ambush_can_be_targeted_by_own(self):
        env = _env([_follower(_card("am3", "己方潛行", atk=2, hp=2,
                                    keywords=["ambush"]))], [])
        act = {"action_type": "dmg_follower",
               "target": "chosen_my_follower"}
        got = env._resolve_targets(act, 0, 8, -1, 0, None, None, "")
        self.assertEqual(len(got), 1)

    def test_ambush_not_in_enemy_target_mask(self):
        env = _env([], [_follower(_card("am4", "潛行者", atk=2, hp=2,
                                        keywords=["ambush"]))])
        env.hands = [[_target_follower("opp_follower")], []]
        env.cur_pp = [10, 10]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13 + 2], 0.0)  # 不可指定潛行敵從
        self.assertEqual(mask[0 * 13 + 0], 1.0)  # 從者本體仍可無目標打出


class TestAmbushLostAfterEffectDamage(unittest.TestCase):
    """B-3b：潛行以能力造成傷害後解除（Fandom Ambush）。池內無實例，
    以合成卡驗引擎。"""

    def test_ambush_lost_after_effect_damage(self):
        # Step115C：合成卡須標 target="opp_follower"，否則 mask 只開
        # 無目標出牌（action 0），step(2) 會因非法動作直接回 False、
        # 從者根本未進場（見 get_legal_mask tgt_mode 分派）。
        card = _card("am5", "潛行打傷者", cost=2, atk=2, hp=2,
                     keywords=["ambush"],
                     target="opp_follower",
                     effects_v2={"branches": [{"trigger": "fanfare",
                                                "actions": [
                         {"action_type": "dmg_follower",
                          "target": "chosen_opp_follower", "value": 1}]}]})
        env = _env([], [_follower(_card("t1", "目標", atk=1, hp=3))])
        env.hands = [[card], []]
        env.cur_pp = [10, 10]
        self.assertTrue(env.step(2))  # 手牌 0、指定敵方從者 0（t=2）
        played = env.boards[0][0]
        self.assertFalse(played.ambush)
        self.assertEqual(env.boards[1][0].hp, 2)


class TestAuraTargeting(unittest.TestCase):
    """B-4：光紋不可被敵方能力指定（官方 GNN／shadowverse.gg Aura）。"""

    def test_aura_cannot_be_targeted_by_enemy(self):
        env = _env([], [_follower(_card("au1", "光紋者", atk=2, hp=2,
                                        keywords=["light_rune"]))])
        act = {"action_type": "dmg_follower",
               "target": "chosen_opp_follower"}
        got = env._resolve_targets(act, 0, 2, 0, -1, None, None, "")
        self.assertEqual(got, [])

    def test_aura_can_be_targeted_by_own(self):
        env = _env([_follower(_card("au2", "己方光紋", atk=2, hp=2,
                                    keywords=["light_rune"]))], [])
        act = {"action_type": "dmg_follower",
               "target": "chosen_my_follower"}
        got = env._resolve_targets(act, 0, 8, -1, 0, None, None, "")
        self.assertEqual(len(got), 1)

    def test_aura_not_in_enemy_target_mask(self):
        env = _env([], [_follower(_card("au3", "光紋者", atk=2, hp=2,
                                        keywords=["light_rune"]))])
        env.hands = [[_target_follower("opp_follower")], []]
        env.cur_pp = [10, 10]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13 + 2], 0.0)


class TestRegressionLocks(unittest.TestCase):
    """現行已正確者，鎖定回歸。"""

    def test_ward_ambush_negates_ward(self):
        # 守護＋潛行：守護失效，可直接打臉（Fandom Ward／巴哈姆特）。
        env = _env(
            [_follower(_card("r1", "打手", atk=3, hp=3))],
            [_follower(_card("w1", "潛行守護", atk=1, hp=4,
                             keywords=["ward", "ambush"]))])
        mask = env.get_legal_mask()
        self.assertEqual(mask[_attack_action(0, 0)], 1.0)

    def test_drain_only_on_attack(self):
        # 吸血防禦時不回復（Fandom Glossary）。
        env = _env(
            [_follower(_card("r2", "攻擊者", atk=4, hp=3))],
            [_follower(_card("d3", "吸血防禦者", atk=3, hp=5,
                             keywords=["drain"]))])
        env.step(_attack_action(0, 1))
        self.assertEqual(env.hp[1], 20)  # 防禦方主戰者未回復
        self.assertEqual(len(env.boards[0]), 0)  # 攻擊方被反擊破壞

    def test_drain_heals_on_attack(self):
        env = _env(
            [_follower(_card("r3", "吸血攻擊者", atk=3, hp=3,
                             keywords=["drain"]))],
            [_follower(_card("d4", "目標", atk=2, hp=5))],
            hp0=17)
        env.step(_attack_action(0, 1))
        self.assertEqual(env.hp[0], 20)  # 回復 3（封頂 20）
        self.assertEqual(env.boards[0][0].hp, 1)  # 受 2 反擊


@unittest.skip("B-5 未修復：謝幕曲／破壞觸發順序待重構，見 REPORT_B.md")
class TestLastWordsOrder(unittest.TestCase):
    """B-5：同時死亡時，雙方謝幕曲先於「被破壞時」觸發（GameWith 謝幕曲一覽）。

    設計：我方謝幕曲從者 L1 與敵方謝幕曲從者 L2 同時死亡；
    我方倖存者 S 的 ally_follower_destroyed 隨機打 2 傷。
    正確順序：L2 謝幕曲先召 1/1 衍生物，S 再打死它 → 敵方場空。
    現行順序：S 在 L2 謝幕曲前發動，無目標 → 衍生物存活。
    """

    def test_destroyed_trigger_after_both_last_words(self):
        lw_summon = {"trigger": "last_words", "actions": [
            {"action_type": "summon_follower",
             "token_name": "測試衍生物"}]}
        survivor = _card(
            "sv1", "倖存者", atk=1, hp=5,
            effects_v2={"branches": [{"trigger": "ally_follower_destroyed",
                                       "actions": [
                {"action_type": "dmg_follower",
                 "target": "random_opp_follower", "value": 2}]}]})
        l1 = _card("lw1", "我方謝幕曲", atk=2, hp=2,
                   effects_v2={"branches": [lw_summon]})
        l2 = _card("lw2", "敵方謝幕曲", atk=2, hp=2,
                   effects_v2={"branches": [lw_summon]})
        env = _env([_follower(survivor), _follower(l1)],
                   [_follower(l2)])
        # 以 L1（場上序 1）攻擊 L2：雙方同歸於盡（2 攻互撞）。
        env.step(_attack_action(1, 1))
        self.assertEqual(len(env.boards[1]), 0)  # 衍生物應被 S 打死


if __name__ == "__main__":
    unittest.main()
