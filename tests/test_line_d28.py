# -*- coding: utf-8 -*-
"""線D28 compile 觸發四輪：證據策動/我方/其他/消失變體。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def branches(text):
    return C(text, "測試", "follower").get("branches", [])


def trig(text):
    return [b.get("trigger") for b in branches(text)]


class TestD28(unittest.TestCase):
    def test_evidence_act_watchers(self):
        # 原無標記誤歸 fanfare（打出即發），敵方版亦然
        self.assertEqual(
            trig("手牌中自己策動證據護符時，抽1張牌。"),
            ["hand_evidence_act"])
        self.assertEqual(
            trig("手牌中：當自己進行證據護符策動時，抽1張牌。"),
            ["hand_evidence_act"])
        self.assertEqual(trig("手牌中證據策動時，抽1張牌。"),
                         ["hand_evidence_act"])
        self.assertEqual(
            trig("自己進行證據護符策動時，抽1張牌。"),
            ["evidence_act"])
        self.assertEqual(trig("敵方策動證據護符時，抽1張牌。"),
                         ["unsupported"])
        self.assertEqual(trig("自己策動護符時，抽1張牌。"),
                         ["amulet_act"])
        self.assertEqual(trig("手牌中自己策動護符時，抽1張牌。"),
                         ["hand_amulet_act"])
        self.assertEqual(
            trig("入場曲：抽1張牌。自己進行證據護符策動時，抽1張牌。"),
            ["fanfare", "evidence_act"])

    def test_ally_attack_and_entered_other(self):
        # 我方從者攻擊原誤歸自身 strike；其他原 unsupported
        # 或 event_other 遺失（自身事件亦觸發）
        b = branches("自己的其他從者攻擊時，抽1張牌。")[0]
        self.assertEqual(b["trigger"], "ally_attack")
        self.assertTrue(b.get("event_other"))
        self.assertEqual(trig("我方從者攻擊時，抽1張牌。"),
                         ["ally_attack"])
        b = branches("我方其他從者攻擊時，抽1張牌。")[0]
        self.assertTrue(b.get("event_other"))
        self.assertEqual(trig("敵方其他從者攻擊時，抽1張牌。"),
                         ["unsupported"])
        self.assertEqual(trig("我方從者進入戰場時，抽1張牌。"),
                         ["ally_follower_entered"])
        b = branches("自己的其他從者進入戰場時，抽1張牌。")[0]
        self.assertEqual(b["trigger"], "ally_follower_entered")
        self.assertTrue(b.get("event_other"))
        self.assertEqual(trig("敵方其他從者進入戰場時，抽1張牌。"),
                         ["opp_follower_entered"])

    def test_my_side_and_hand_variants(self):
        # 手牌中我方原誤歸場上觸發；我方主語原殘渣誤標
        self.assertEqual(trig("手牌中我方從者進化時，抽1張牌。"),
                         ["hand_ally_evolved"])
        self.assertEqual(trig("手牌中我方使用卡片時，抽1張牌。"),
                         ["hand_card_played"])
        self.assertEqual(trig("手牌中我方的回合結束時，抽1張牌。"),
                         ["hand_end_of_turn"])
        for text, want in (
                ("我方主戰者回復生命時，抽1張牌。", "leader_healed"),
                ("我方使用法術時，抽1張牌。", "spell_played"),
                ("我方進行融合時，抽1張牌。", "fusion_performed")):
            r = C(text, "測試", "follower")
            self.assertEqual([b["trigger"] for b in r["branches"]],
                             [want], text)
            self.assertFalse(r["needs_llm"], text)

    def test_self_entered_and_vanished(self):
        self.assertEqual(trig("此卡進入戰場時，抽1張牌。"),
                         ["self_entered"])
        self.assertEqual(trig("這張卡進場時，抽1張牌。"),
                         ["self_entered"])
        self.assertEqual(trig("此從者進場時，抽1張牌。"),
                         ["self_entered"])
        b = branches("自己的從者消失時，抽1張牌。")[0]
        self.assertEqual(b["trigger"], "ally_card_vanished")
        self.assertEqual(b.get("event_filter_type"), "follower")
        b = branches("自己的護符消失時，抽1張牌。")[0]
        self.assertEqual(b.get("event_filter_type"), "amulet")
        b = branches("自己的卡片消失時，抽1張牌。")[0]
        self.assertEqual(b["trigger"], "ally_card_vanished")
        self.assertNotIn("event_filter_type", b)
        self.assertEqual(trig("此從者消失時，抽1張牌。"),
                         ["banished"])
        self.assertEqual(trig("這張卡被捨棄時，抽1張牌。"),
                         ["discarded"])

    def test_vanish_type_filter_sim(self):
        # 從者消失監視不因護符消失誤發，反之亦然
        def watcher(text):
            br = branches(text)
            return {"name": "W", "type": "follower", "cost": 2,
                    "atk": 2, "hp": 2,
                    "effects_v2": {"branches": br}}
        for text, vanish_amulet, want in (
                ("自己的從者消失時，抽1張牌。", True, 0),
                ("自己的從者消失時，抽1張牌。", False, 1),
                ("自己的護符消失時，抽1張牌。", True, 1),
                ("自己的護符消失時，抽1張牌。", False, 0)):
            env = SVHeadlessEnv([], [], seed=28)
            env.hands = [[], []]
            env.decks = [[{"name": "x", "type": "spell",
                           "cost": 1}] * 9, []]
            env.boards[0] = [Follower(watcher(text))]
            if vanish_amulet:
                am = {"name": "AM", "type": "amulet", "cost": 1,
                      "effects_v2": {"branches": []}}
                ent = env._enter_amulet_entity(0, am)
                env._banish_amulet_entity(0, ent)
            else:
                f = Follower({"name": "F", "type": "follower",
                              "cost": 1, "atk": 1, "hp": 1,
                              "effects_v2": {"branches": []}})
                env.boards[0].append(f)
                env._vanish_follower(0, f)
            self.assertEqual(len(env.hands[0]), want, text)


if __name__ == "__main__":
    unittest.main()
