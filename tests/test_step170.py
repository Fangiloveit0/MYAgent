# -*- coding: utf-8 -*-
"""Step170：地害之兔進場使手牌消失（非破壞）區分。

- 被召喚的兔子帶 self_entered：隨機消失 1 張消費最低
  手牌（不進墓地/已破壞池、不觸發捨棄/謝幕曲）並進化；
  謝幕曲打臉 2。此前 token 表無兔子，召喚體無效果。
- 回放 board_changes 區分手牌消失（非破壞）/進墓地/
  洗回牌庫，打出的牌不誤標；change 影格橫幅顯示。
"""
import json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import sandbox_replay as sr  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=170)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    return env


def _victim():
    return {"name": "最低費犧牲者", "type": 1, "cost": 1,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [
                {"trigger": "discarded", "actions": [
                    {"action_type": "draw", "value": 1}]},
                {"trigger": "last_words", "actions": [
                    {"action_type": "dmg_face", "value": 5,
                     "target": "opp_leader"}]}],
                "keywords": [], "target_mode": "none"}}


class TestRabbitBanishHand(unittest.TestCase):
    def test_token_entry_has_effects(self):
        hit = lookup_token("地害之兔")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"]), (1, 1))
        triggers = [b["trigger"]
                    for b in hit["effects_v2"]["branches"]]
        self.assertEqual(triggers, ["self_entered", "last_words"])

    def test_summoned_rabbit_banishes_not_destroys(self):
        env = _env()
        env.hands[0] = [_victim(),
                        {"name": "保留卡", "type": 4, "cost": 3,
                         "atk": 0, "hp": 0, "keywords": []}]
        env.decks[0] = [{"name": "牌庫卡", "type": 1, "cost": 2,
                         "atk": 2, "hp": 2, "keywords": []}]
        # 走召喚路徑（荒廢的繁殖式 summon_follower 動作）
        env.execute_compiled_branches(
            {"name": "荒廢的繁殖", "type": 4, "cost": 3,
             "effects_v2": {"branches": [{
                 "trigger": "fanfare", "condition_type": "none",
                 "actions": [{"action_type": "summon_follower",
                              "token_name": "地害之兔",
                              "value": 1, "secondary_value": 1,
                              "hp_value": 1, "side": "my"}]}],
                 "keywords": [], "target_mode": "none"}},
            trigger="fanfare", owner=0)
        rabbits = [f for f in env.boards[0]
                   if f.name == "地害之兔"]
        self.assertEqual(len(rabbits), 1)
        rabbit = rabbits[0]
        # 手牌消失：最低費者離開、保留卡還在
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["保留卡"])
        # 非破壞/非捨棄：墓地與已破壞池皆空、無觸發
        self.assertEqual(env.graveyard, [0, 0])
        self.assertEqual(env.graveyard_cards, [[], []])
        self.assertEqual(env.destroyed_followers, [[], []])
        self.assertEqual(env.destroyed_cards, [[], []])
        self.assertEqual(env.hp, [20, 20])  # 謝幕曲/捨棄未觸發
        self.assertEqual(len(env.decks[0]), 1)  # 捨棄抽牌未觸發
        # 兔子進化 1/1 -> 3/3
        self.assertTrue(rabbit.evolved)
        self.assertEqual((rabbit.atk, rabbit.hp), (3, 3))

    def test_rabbit_last_words_face2(self):
        env = _env()
        hit = lookup_token("地害之兔")
        card = {"name": "地害之兔", "type": 1, "cost": 2,
                "atk": 1, "hp": 1, "keywords": [],
                "effects_v2": hit["effects_v2"]}
        env.execute_compiled_branches(
            card, trigger="last_words", owner=0)
        self.assertEqual(env.hp[1], 18)


def _player(hand=(), deck=30, grave=0):
    return {"hp": 20, "cur_pp": 5, "max_pp": 5, "ep": 2,
            "sep": 2, "hand": list(hand),
            "hand_count": len(hand), "board": [], "amulets": [],
            "deck_count": deck, "graveyard": grave, "combo": 0,
            "earth_sigils": 0, "evidence": 0, "rally": 0,
            "fusion": 0}


def _snap(p0):
    return {"turn": 5, "active": 0, "done": False, "winner": -1,
            "players": [p0, _player()]}


class TestReplayHandLeftKinds(unittest.TestCase):
    def test_banished_vs_discarded_vs_shuffled(self):
        hand = [{"name": "甲", "cost": 1}, {"name": "乙", "cost": 2}]
        before = _snap(_player(hand=hand, deck=30, grave=0))
        # 消失：墓地/牌庫不變
        after = _snap(_player(hand=hand[1:], deck=30, grave=0))
        kinds = {(c["kind"], c["name"])
                 for c in sr.board_changes(before, after)}
        self.assertIn(("banished_hand", "甲"), kinds)
        # 捨棄：墓地 +1
        after = _snap(_player(hand=hand[1:], deck=30, grave=1))
        kinds = {(c["kind"], c["name"])
                 for c in sr.board_changes(before, after)}
        self.assertIn(("discarded", "甲"), kinds)
        # 洗回：牌庫 +1
        after = _snap(_player(hand=hand[1:], deck=31, grave=0))
        kinds = {(c["kind"], c["name"])
                 for c in sr.board_changes(before, after)}
        self.assertIn(("shuffled_back", "甲"), kinds)

    def test_played_card_not_marked_banished(self):
        hand = [{"name": "打出的牌", "cost": 2},
                {"name": "被消失的牌", "cost": 1}]
        before = _snap(_player(hand=hand))
        after = _snap(_player(hand=[]))
        changes = sr.board_changes(before, after, played=(0, 0))
        texts = [c["text"] for c in changes]
        self.assertIn("手牌消失（非破壞）：被消失的牌", texts)
        self.assertNotIn("手牌消失（非破壞）：打出的牌", texts)

    def test_animation_banner_shows_banish(self):
        before = _snap(_player(hand=[{"name": "甲", "cost": 1}]))
        after = _snap(_player(hand=[]))
        replay = {"player_names": ["我方", "對手"],
                  "a_is_first": True, "initial": before,
                  "steps": [{"actor": 0, "actor_name": "我方",
                             "action": 158, "label": "結束回合",
                             "turn": 5, "snapshot": after}],
                  "turns": 5, "winner_name": "我方"}
        frames = sr.animation_frames(replay, 0)
        banners = [f["banner"] for f in frames]
        self.assertTrue(any("手牌消失（非破壞）：甲" in b
                            for b in banners), banners)


if __name__ == "__main__":
    unittest.main()
