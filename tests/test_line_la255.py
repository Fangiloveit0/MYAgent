# -*- coding: utf-8 -*-
"""線LA255：信仰值未增加判讀＋四信仰觸發掃描。

Nai 截圖 149-150 步：天劍信仰值 6，149 策動神域物證抽牌、
150 打出安穩的收藏家（6費，PP9->3）召喚純真報童x2、
連攜31->34，信仰未增加。官方天劍信仰（GameWith
Yidmetra, Eld Sword / shadowverse.gg 10624120）：信仰值由0
開始，自己以爆能強化使用卡片時+1。證據策動/連攜/召喚皆非
爆能，不增加正確。

真漏觸發：爆能費已於出牌預覽總付，但 enhance_played 原只在
爆能分支實際執行時分派；分支因融合素材不足/evolved_only/
sequence 未輪到被跳過時，信仰與爆能監視紋章漏觸發。修為
結算末補分派一次。四信仰：天槍進化+1、天劍爆能+1、
天晶魔手進場+1、天書護符破壞+1。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import FAITH_SOURCES, Follower, SVHeadlessEnv  # noqa: E402


def _card(cid, name, cost=1, ctype="follower", branches=None):
    return {"card_id": cid, "name": name, "type": ctype,
            "cost": cost, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or [],
                           "keywords": [], "target_mode": "none"}}


def _env(faith_id):
    deck = [_card(faith_id, FAITH_SOURCES[faith_id][0], 2)] + \
        [_card(10000000 + i, "填充") for i in range(39)]
    env = SVHeadlessEnv(deck, [], seed=255)
    env.active = 0; env.turn = 8
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[_card(20000000 + i, "抽牌") for i in range(20)],
                 [_card(21000000 + i, "抽牌") for i in range(20)]]
    return env


class TestFaithTriggers(unittest.TestCase):
    def test_screenshot_non_enhance_no_gain(self):
        # 安穩收藏家型：6費入場召喚2，非爆能，信仰不增
        env = _env(10624120); env.faith_count[0] = 6
        env.cur_pp[0] = 9
        env.hands[0] = [_card(11023110, "安穩的收藏家", 6, branches=[
            {"trigger": "fanfare", "condition_type": "none",
             "actions": [{"action_type": "summon_follower",
                          "value": 2, "hp_value": 1,
                          "secondary_value": 2,
                          "token_name": "純真的報童"}]}])]
        self.assertTrue(env.step(0))
        self.assertEqual(env.faith_count[0], 6)
        self.assertEqual(env.cur_pp[0], 3)

    def test_enhance_play_gains_faith(self):
        env = _env(10624120); env.faith_count[0] = 6
        env.hands[0] = [_card(1, "爆能卡", 1, branches=[
            {"trigger": "fanfare", "condition_type": "enhance",
             "condition_threshold": 3,
             "actions": [{"action_type": "draw", "value": 1}]}])]
        self.assertTrue(env.step(0))
        self.assertEqual(env.faith_count[0], 7)

    def test_enhance_branch_skipped_still_gains(self):
        for label, extra in (
                ("fuse", {"actions": [
                    {"action_type": "fuse", "value": 2},
                    {"action_type": "draw", "value": 1}]}),
                ("evolved_only", {"evolved_only": True, "actions": [
                    {"action_type": "draw", "value": 1}]}),
                ("sequence", {"sequence_index": 2, "actions": [
                    {"action_type": "draw", "value": 1}]})):
            with self.subTest(label=label):
                env = _env(10624120); env.faith_count[0] = 6
                br = {"trigger": "fanfare",
                      "condition_type": "enhance",
                      "condition_threshold": 3}
                br.update(extra)
                env.hands[0] = [_card(1, "爆能卡", 1, branches=[br])]
                self.assertTrue(env.step(0))
                self.assertEqual(env.faith_count[0], 7)
                self.assertEqual(env.cur_pp[0], 7)  # 爆能總付3

    def test_one_enhance_card_gains_exactly_one(self):
        # Nai定版：用一張爆能卡只+1，不依爆能金額/段數。
        # 截圖32-33步純真報童2費爆能4信仰2->4(+2)為bug。
        for thresh in (4, 9):
            env = _env(10624120); env.faith_count[0] = 2
            env.hands[0] = [_card(11021110, "純真的報童", 2,
                                  branches=[
                {"trigger": "fanfare",
                 "condition_type": "enhance",
                 "condition_threshold": thresh,
                 "actions": [{"action_type": "copy_follower",
                              "value": 1}]}])]
            self.assertTrue(env.step(0))
            self.assertEqual(env.faith_count[0], 3, thresh)

    def test_same_card_refire_no_double_gain(self):
        env = _env(10624120); env.faith_count[0] = 2
        card = _card(1, "爆能卡", 2, branches=[
            {"trigger": "fanfare", "condition_type": "enhance",
             "condition_threshold": 4,
             "actions": [{"action_type": "draw", "value": 1}]}])
        env.hands[0] = [card]
        self.assertTrue(env.step(0))
        self.assertEqual(env.faith_count[0], 3)
        # 同卡實例入場曲重發（複製體共用/重入）不得再+1
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env.faith_count[0], 3)

    def test_two_enhance_cards_each_gain_one(self):
        env = _env(10624120); env.faith_count[0] = 2
        for _ in range(2):
            env.hands[0] = [_card(1, "爆能卡", 1, branches=[
                {"trigger": "fanfare",
                 "condition_type": "enhance",
                 "condition_threshold": 3,
                 "actions": [{"action_type": "draw",
                              "value": 1}]}])]
            self.assertTrue(env.step(0))
        self.assertEqual(env.faith_count[0], 4)

    def test_lance_evolve_gains(self):
        env = _env(10614120)
        env.boards[0] = [Follower(_card(1, "友軍"),
                                  summon_sick=False)]
        env.ep = [2, 2]
        self.assertTrue(env.step(117))
        self.assertEqual(env.faith_count[0], 1)

    def test_crystalspawn_entered_gains(self):
        env = _env(10634120)
        env.hands[0] = [_card(2, "天晶的魔手", 1)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.faith_count[0], 1)

    def test_tome_amulet_destroyed_gains(self):
        env = _env(10664120)
        ent = env._enter_amulet_entity(
            0, _card(3, "測試護符", 1, ctype="amulet"))
        env._destroy_amulet_entity(0, ent)
        self.assertEqual(env.faith_count[0], 1)


if __name__ == "__main__":
    unittest.main()
