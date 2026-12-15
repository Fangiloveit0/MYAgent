# -*- coding: utf-8 -*-
"""線C35：觸發分派預過濾（效能，行為不變）。

量測（process_time best-of-7x3000，合成局面：我方5從者
+1護符+1紋章、手牌9張僅1張匹配）：
board 無匹配 22.5->5.6us/call（-75%）、敵方 17.9->4.3us、
hand 1/9 匹配 43->25.5us（-41%）。整體訓練速度未實測。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=35)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.hp = [10, 20]; e.active = 0; e.cur_pp = [10, 10]
    e.max_pp = [10, 10]; e.turn = 5
    return e


def _card(name, branches):
    return {"name": name, "type": "follower", "cost": 2, "atk": 2,
            "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches}}


def _f(name, branches):
    return Follower(_card(name, branches), summon_sick=False)


HEAL1 = [{"trigger": "ally_evolved",
          "actions": [{"action_type": "heal", "value": 1}]}]
NOMATCH = [{"trigger": "fanfare",
            "actions": [{"action_type": "heal", "value": 5}]},
           {"trigger": "last_words",
            "actions": [{"action_type": "heal", "value": 5}]}]


class TestC35(unittest.TestCase):
    def test_board_match_fires_nomatch_skipped(self):
        e = _env()
        e.boards[0] = [_f("a", NOMATCH), _f("b", HEAL1),
                       _f("c", NOMATCH)]
        e._fire_board_triggers(0, "ally_evolved")
        self.assertEqual(e.hp[0], 11)  # 只有 b 發動

    def test_board_nomatch_ctx_preserved(self):
        e = _env(); ctx = {"name": "ctx"}
        e.boards[0] = [_f("a", NOMATCH)]
        e._fire_board_triggers(0, "ally_evolved", context_card=ctx)
        self.assertIs(e._ctx_card, ctx)

    def test_board_silenced_no_ctx_no_fire(self):
        e = _env(); ctx = {"name": "ctx"}
        f = _f("a", HEAL1); f.silence()
        e.boards[0] = [f]
        e._fire_board_triggers(0, "ally_evolved", context_card=ctx)
        self.assertEqual(e.hp[0], 10)
        self.assertIsNone(e._ctx_card)

    def test_board_unsupported_no_ctx(self):
        e = _env(); ctx = {"name": "ctx"}
        e.boards[0] = [_f("a", [{"trigger": "unsupported",
                                 "actions": [
                                     {"action_type": "heal",
                                      "value": 5}]}])]
        e._fire_board_triggers(0, "unsupported", context_card=ctx)
        self.assertEqual(e.hp[0], 10)
        self.assertIsNone(e._ctx_card)

    def test_amulet_emblem_match_and_ctx(self):
        e = _env(); ctx = {"name": "ctx"}
        am = {"name": "am", "type": "amulet", "cost": 1,
              "effects_v2": {"branches": HEAL1}}
        e._enter_amulet_entity(0, dict(am))
        e.emblems[0] = [{"name": "紋章：X",
                         "effects_v2": {"branches": NOMATCH}}]
        e._fire_board_triggers(0, "ally_evolved", context_card=ctx)
        self.assertEqual(e.hp[0], 11)
        self.assertIs(e._ctx_card, ctx)

    def test_ghost_guard_still(self):
        # 先發動者破壞後發護符，後者不幽靈觸發（線D6）
        e = _env()
        a = {"name": "A", "type": "amulet", "cost": 1,
             "effects_v2": {"branches": [
                 {"trigger": "ally_evolved", "actions": [
                     {"action_type": "destroy_amulet", "value": 1,
                      "target": "chosen_my_amulet"}]}]}}
        b = {"name": "B", "type": "amulet", "cost": 1,
             "effects_v2": {"branches": HEAL1}}
        e._enter_amulet_entity(0, dict(a))
        e._enter_amulet_entity(0, dict(b))
        e._fire_board_triggers(0, "ally_evolved")
        self.assertEqual(e.hp[0], 10)

    def test_hand_match_and_skip_ctx(self):
        e = _env(); ctx = {"name": "ctx"}
        e.hands[0] = [_card("h1", NOMATCH),
                      _card("h2", [{"trigger": "hand_ally_evolved",
                                    "actions": [
                                        {"action_type": "heal",
                                         "value": 2}]}]),
                      _card("h3", NOMATCH)]
        e._fire_hand_triggers(0, "hand_ally_evolved",
                              context_card=ctx)
        self.assertEqual(e.hp[0], 12)
        self.assertIs(e._ctx_card, ctx)

    def test_hand_nomatch_ctx_unchanged(self):
        e = _env(); ctx = {"name": "ctx"}
        e.hands[0] = [_card("h1", NOMATCH)]
        e._fire_hand_triggers(0, "hand_ally_evolved",
                              context_card=ctx)
        self.assertEqual(e.hp[0], 10)
        self.assertIsNone(e._ctx_card)

    def test_has_trigger_branch(self):
        h = SVHeadlessEnv._has_trigger_branch
        self.assertTrue(h(_card("x", HEAL1), "ally_evolved"))
        self.assertFalse(h(_card("x", HEAL1), "fanfare"))
        self.assertFalse(h({}, "fanfare"))
        self.assertFalse(h({"effects_v2": None}, "fanfare"))
        self.assertFalse(h({"effects_v2": {"branches": None}},
                           "fanfare"))


if __name__ == "__main__":
    unittest.main()
