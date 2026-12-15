# -*- coding: utf-8 -*-
"""線BJ255 敵方使用護符/從者監視：opp_card_played 分派+編譯標記。

原「敵方使用護符/從者時」compile 一律 unsupported、sim 無
分派（只有敵方從者進場 opp_follower_entered，召喚亦觸發，
與「使用」語意不同）。修：opp_card_played +
event_filter_type（比照 card_played 從者卡先例），出牌路徑
分派給對手出牌時已在場的從者/護符/紋章。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from compile_effects_llm import compile_with_local_heuristic  # noqa


def card(name, ctype="follower", branches=None, cost=1):
    return {"name": name, "type": ctype, "cost": cost, "atk": 2,
            "hp": 2, "effects_v2": {"branches": branches or []}}


def watcher(evtype=None, trigger="opp_card_played"):
    br = {"trigger": trigger, "condition_type": "none",
          "actions": [{"action_type": "heal", "value": 1}]}
    if evtype:
        br["event_filter_type"] = evtype
    return Follower(card("W", branches=[br]))


class TestBJ255(unittest.TestCase):
    def env(self):
        e = SVHeadlessEnv([], [], seed=255)
        e.turn = 7; e.active = 0; e.hp = [10, 10]
        e.cur_pp = [10, 10]; e.max_pp = [10, 10]
        return e

    def test_opp_amulet_play_fires_amulet_watcher_only(self):
        e = self.env()
        e.boards[1] = [watcher("amulet"), watcher("follower")]
        e.hands[0] = [card("A", "amulet")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp, [10, 11])

    def test_opp_follower_play_fires_follower_watcher_only(self):
        e = self.env()
        e.boards[1] = [watcher("amulet"), watcher("follower")]
        e.hands[0] = [card("F")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp, [10, 11])

    def test_opp_spell_play_no_typed_watcher(self):
        e = self.env()
        e.boards[1] = [watcher("amulet"), watcher("follower")]
        e.hands[0] = [card("S", "spell")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp, [10, 10])

    def test_own_play_does_not_fire_own_opp_watcher(self):
        e = self.env()
        e.boards[0] = [watcher("amulet")]
        e.hands[0] = [card("A", "amulet")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp, [10, 10])

    def test_amulet_and_emblem_watchers_receive(self):
        e = self.env()
        br = {"trigger": "opp_card_played", "condition_type": "none",
              "event_filter_type": "follower",
              "actions": [{"action_type": "heal", "value": 1}]}
        e.amulet_entities[1] = [{
            "card": card("護符監視", "amulet", [dict(br)]),
            "countdown": None}]
        e.emblems[1] = [card("紋章監視", "amulet", [dict(br)])]
        e.hands[0] = [card("F")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp, [10, 12])

    def test_summon_entry_is_not_use(self):
        # 進場（召喚）只觸發 opp_follower_entered，
        # 不觸發使用監視 opp_card_played
        e = self.env()
        e.boards[1] = [watcher("follower"),
                       watcher(trigger="opp_follower_entered")]
        entered = Follower(card("召喚物"))
        e.boards[0] = [entered]
        e._fire_entered_triggers(0, entered)
        self.assertEqual(e.hp, [10, 11])

    def test_compile_markers(self):
        for text, evtype in [
                ("每當敵方使用1張護符時，回復自己的主戰者1點生命。",
                 "amulet"),
                ("敵方使用護符卡時，抽1張卡片。", "amulet"),
                ("每當敵方使用1張從者時，回復自己的主戰者1點生命。",
                 "follower"),
                ("當敵方使用一張從者卡時，抽1張卡片。", "follower")]:
            out = compile_with_local_heuristic(text)
            brs = [b for b in out.get("branches", [])
                   if b.get("trigger") == "opp_card_played"]
            self.assertTrue(brs, (text, out))
            self.assertEqual(brs[0].get("event_filter_type"), evtype)
            self.assertFalse(out.get("needs_llm"), (text, out))

    def test_compile_out_of_scope_stays_unsupported(self):
        # BG255 敵方法術/卡片、BU255 自己護符已建模（整合後）
        for text, want in (("敵方使用法術時，抽1張卡片。",
                            "opp_spell_played"),
                           ("敵方使用卡片時，抽1張卡片。",
                            "opp_card_played"),
                           ("自己使用護符時，抽1張卡片。",
                            "card_played")):
            out = compile_with_local_heuristic(text)
            self.assertEqual(
                [b.get("trigger") for b in out.get("branches", [])],
                [want], (text, out))


if __name__ == "__main__":
    unittest.main()
