# -*- coding: utf-8 -*-
"""線LC255：降費標示（Nai 截圖 167 步）。

葛洛達特VS杰德標 8 費但 PP 4→2 只付 2，降費未標。
修：快照存 original/effective_cost，動作/手牌/文字版
標「2費（原8費・降費）」；爆能門檻/總付、結晶/激奏
替代費不衝突，實際以替代形態打出標替代費不冒充本體。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402
import sandbox_replay as sr  # noqa: E402


def _env(pp=4):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.turn = 17
    env.cur_pp = [pp, 0]; env.max_pp = [10, 10]
    env.hp = [11, 16]
    return env


def _card(name="葛洛達特VS杰德", cost=8, **kw):
    card = {"name": name, "type": 1, "cost": cost,
            "atk": 8, "hp": 8, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}
    card.update(kw)
    return card


class TestReducedCostLabel(unittest.TestCase):
    def test_screenshot_action_label_and_deduction(self):
        env = _env(pp=4)
        env.hands[0] = [_card(cost_reduction=6)]
        label = sr.describe_replay_action(env, 0)
        self.assertIn("葛洛達特VS杰德（2費（原8費・降費））", label)
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 2)  # PP 4→2 與標示一致

    def test_snapshot_hand_and_view(self):
        env = _env(pp=4)
        env.hands[0] = [_card(cost_reduction=6)]
        snap = sr.snapshot_env(env)
        hand = snap["players"][0]["hand"][0]
        self.assertEqual(hand["cost"], 8)  # 印刷費相容
        self.assertEqual(hand["original_cost"], 8)
        self.assertEqual(hand["effective_cost"], 2)
        self.assertIn("2費（原8費・降費）葛洛達特VS杰德",
                      sr._format_hand([hand]))
        view = sr.replay_board_view(
            {"initial": snap, "steps": [],
             "player_names": ["A", "B"]}, -1)
        vcard = view["players"][0]["hand"][0]
        self.assertEqual(vcard["cost_label"], "2費（原8費・降費）")
        self.assertTrue(vcard["playable"])  # 有效費2<=PP4
        import control_panel as cp
        text = cp.ControlPanel._hand_card_text(vcard)
        # 長標籤獨立一行、卡名次行、體質三行，不裁切
        self.assertEqual(text.split("\n"),
                         ["2費（原8費・降費）",
                          "葛洛達特VS杰德", "⚔8 ♥8"])

    def test_temp_and_set_cost_and_increase(self):
        self.assertEqual(
            sr.cost_label(_card(cost=5, cost_reduction_temp=2)),
            "3費（原5費・降費）")
        self.assertEqual(
            sr.cost_label(_card(cost=5, _set_cost=1)),
            "1費（原5費・降費）")
        self.assertEqual(
            sr.cost_label(_card(cost=5, cost_reduction=-2)),
            "7費（原5費・增費）")
        self.assertEqual(sr.cost_label(_card(cost=5)), "5費")
        # 舊快照無 effective 欄位不捏造降費
        self.assertEqual(
            sr.cost_label({"name": "舊卡", "cost": 8}), "8費")

    def test_static_dynamic_opponent_hand(self):
        # 靜態動態減費以持有者狀態評估：對手墓地10才-2，
        # 不得用行動方墓地誤判；snapshot 後 active 還原。
        env = _env()
        card = _card(name="動態卡", cost=5)
        card["effects_v2"] = {"branches": [{
            "trigger": "fanfare", "condition_type": "threshold",
            "condition_metric": "my_graveyard",
            "condition_op": ">=", "condition_threshold": 10,
            "actions": [{"action_type": "cost_reduce_self",
                         "value": 2}]}]}
        env.hands[1] = [card]
        env.graveyard = [99, 0]
        snap = sr.snapshot_env(env)
        self.assertEqual(
            snap["players"][1]["hand"][0]["effective_cost"], 5)
        env.graveyard = [0, 10]
        snap = sr.snapshot_env(env)
        self.assertEqual(
            snap["players"][1]["hand"][0]["effective_cost"], 3)
        self.assertEqual(env.active, 0)


class TestEnhanceAltNoConflict(unittest.TestCase):
    def _enhance_card(self, **kw):
        card = _card(name="爆能卡", cost=6, **kw)
        card["effects_v2"] = {"branches": [{
            "trigger": "fanfare", "condition_type": "enhance",
            "condition_threshold": 7, "actions": []}],
            "keywords": [], "target_mode": "none"}
        return card

    def test_enhance_with_reduction(self):
        card = self._enhance_card(cost_reduction=4)
        self.assertEqual(sr.cost_label(card),
                         "2費（原6費・降費）・爆能7")
        self.assertEqual(sr.cost_label(card, cur_pp=7),
                         "2費（原6費・降費）・爆能強化7，總付7PP")
        self.assertEqual(sr.cost_label(card, cur_pp=2),
                         "2費（原6費・降費），未爆能（爆能7）")
        # 無降費爆能標示不變（JR255 相容）
        self.assertEqual(sr.enhance_cost_label(
            self._enhance_card()), "6費・爆能7")

    def test_crystallize_action_and_hand(self):
        env = _env(pp=2)
        env.hands[0] = [_card(name="淵底上校", id=10952110,
                              cost=6, atk=4, hp=6)]
        label = sr.describe_replay_action(env, 0)
        self.assertIn("淵底上校（2費・結晶（原6費））", label)
        snap = sr.snapshot_env(env)
        hand = snap["players"][0]["hand"][0]
        self.assertEqual(hand["alt_form"],
                         {"cost": 2, "kind": "crystallize"})
        self.assertIn("6費・結晶2", sr._format_hand([hand]))
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)  # 實際付結晶2

    def test_accelerate_action(self):
        env = _env(pp=1)
        env.hands[0] = [_card(name="邃古的獄卒", id=10901110,
                              cost=5, atk=3, hp=3)]
        self.assertIn("邃古的獄卒（1費・激奏（原5費））",
                      sr.describe_replay_action(env, 0))
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)

    def test_body_play_not_alt_label(self):
        # PP 足本體不可自選替代形態，標本體費不標結晶
        env = _env(pp=6)
        env.hands[0] = [_card(name="淵底上校", id=10952110,
                              cost=6, atk=4, hp=6)]
        label = sr.describe_replay_action(env, 0)
        self.assertIn("淵底上校（6費）", label)
        self.assertNotIn("結晶", label)


    def test_animation_cost_change_uses_effective(self):
        def snap(eff):
            return {"players": [
                {"hand": [{"name": "A", "cost": 8,
                           "original_cost": 8,
                           "effective_cost": eff}],
                 "board": [], "amulets": [], "emblems": []},
                {"hand": [], "board": [], "amulets": [],
                 "emblems": []}]}
        changes = sr.board_changes(snap(8), snap(2))
        self.assertEqual([(c["kind"], c["text"]) for c in changes],
                         [("cost_changed", "費用變化：A 8費→2費")])


if __name__ == "__main__":
    unittest.main()
