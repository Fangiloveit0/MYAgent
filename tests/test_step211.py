# -*- coding: utf-8 -*-
"""Step211 四線稽核+pending變身：回合/攻擊/費用/抽牌。"""
import json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    e = SVHeadlessEnv([], [], seed=211)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 7; e.cur_pp = [10, 10]
    e.max_pp = [10, 10]; e.hp = [20, 20]
    return e


def _card(name, atk=2, hp=5, kw=(), branches=(), cost=2, typ="follower"):
    return {"name": name, "type": typ, "cost": cost, "atk": atk,
            "hp": hp, "keywords": list(kw),
            "effects_v2": {"branches": list(branches),
                           "keywords": list(kw),
                           "target_mode": "none"}}


def _f(name, **kw):
    sick = kw.pop("sick", False)
    return Follower(_card(name, **kw), summon_sick=sick)


def _src(actions, trigger="fanfare"):
    return {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": trigger, "condition_type": "none",
                "actions": actions}], "keywords": [],
                "target_mode": "none"}}


def _br(trigger, actions, **kw):
    d = {"trigger": trigger, "condition_type": "none",
         "actions": actions}
    d.update(kw); return d


class TestStep211(unittest.TestCase):
    def test_no_turn_start_trigger_in_overrides(self):
        with open(os.path.join(ROOT, "sv_ai_v2",
                               "effect_overrides.json"),
                  encoding="utf-8") as fh:
            data = json.load(fh)
        text = json.dumps(data, ensure_ascii=False)
        self.assertNotIn('"turn_start"', text)

    def test_copy_lost_storm_not_revived(self):
        e = _env(); a = _f("a", kw=["storm"], sick=True)
        a.remove_keyword("storm"); e.boards[0] = [a]
        e.execute_compiled_branches(_src([{
            "action_type": "copy_follower",
            "target": "chosen_my_follower", "value": 1}]),
            trigger="fanfare", owner=0)
        self.assertEqual(len(e.boards[0]), 2)
        self.assertFalse(e.boards[0][1].can_attack)
        self.assertFalse(e.boards[0][1].can_face)

    def test_storm_granted_mid_double_attack_can_face(self):
        e = _env()
        atk = _f("atk", kw=["rush", "double_attack"], branches=[
            _br("strike", [{"action_type": "gain_keyword",
                            "keyword": "storm", "target": "self",
                            "duration": "until_end_of_turn"}])])
        e.boards = [[atk], [_f("d", hp=9)]]
        e.step(128)  # 第一打從者，strike 授予疾馳
        self.assertTrue(atk.can_attack)
        self.assertTrue(atk.can_face)

    def test_transform_summon_sick_unless_storm_rush(self):
        for kw, exp in (([], (False, False)),
                        (["storm"], (True, True)),
                        (["rush"], (True, False))):
            e = _env(); e.boards[0] = [_f("old")]
            e.execute_compiled_branches(_src([{
                "action_type": "transform_follower",
                "target": "chosen_my_follower", "value": 3,
                "hp_value": 3, "keyword": kw[0] if kw else "",
                "token_name": "新形態"}]),
                trigger="fanfare", owner=0)
            nf = e.boards[0][0]
            self.assertEqual((nf.can_attack, nf.can_face), exp, kw)
            self.assertTrue(nf.entered_this_turn)
            self.assertFalse(nf.attacked_this_turn)

    def test_transform_after_attack_storm_can_attack_again(self):
        e = _env(); old = _f("old")
        old.attacked_this_turn = True
        old.can_attack = old.can_face = False
        e.boards[0] = [old]
        e.execute_compiled_branches(_src([{
            "action_type": "transform_follower",
            "target": "chosen_my_follower", "value": 3,
            "hp_value": 3, "keyword": "storm",
            "token_name": "新形態"}]),
            trigger="fanfare", owner=0)
        self.assertTrue(e.boards[0][0].can_face)

    def test_enhance_tier_locked_despite_mid_pp_change(self):
        e = _env(); e.cur_pp = [2, 10]  # 已付基礎5，爆能7
        card = _card("爆能卡", cost=5, branches=[
            _br("fanfare", [{"action_type": "restore_pp",
                             "value": -2}]),
            {"trigger": "fanfare", "condition_type": "enhance",
             "condition_threshold": 7,
             "actions": [{"action_type": "dmg_face", "value": 3,
                          "target": "opp_leader"}]}])
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(e.hp[1], 17)

    def test_cost_reduce_self_next_turn_pending(self):
        e = _env()
        card = _card("手牌卡", cost=5)
        e.hands[0] = [card]
        src = _src([{"action_type": "cost_reduce_self", "value": 2,
                     "duration": "next_turn"}],
                   trigger="hand_spellboost")
        e.execute_compiled_branches(src, trigger="hand_spellboost",
                                    owner=0)
        # src 本身非手牌實例，改以 card 為執行卡驗證
        e2 = _env(); c2 = _card("手牌卡", cost=5, branches=[
            _br("hand_spellboost",
                [{"action_type": "cost_reduce_self", "value": 2,
                  "duration": "next_turn"}])])
        e2.hands[0] = [c2]
        e2.execute_compiled_branches(c2, trigger="hand_spellboost",
                                     owner=0)
        self.assertEqual(e2._effective_cost(c2), 5)
        self.assertEqual(c2.get("cost_reduction_next_pending"), 2)

    def test_card_drawn_ghost_and_new_emblem(self):
        e = _env()
        a = _f("甲", branches=[_br("card_drawn", [{
            "action_type": "bounce_follower",
            "target": "all_my_followers"}])])
        b = _f("乙", branches=[_br("card_drawn", [{
            "action_type": "dmg_face", "value": 3,
            "target": "opp_leader"}])])
        e.boards[0] = [a, b]
        e.decks[0] = [_card("抽到", typ="spell", cost=1)]
        e._draw_cards(0, 1)
        self.assertEqual(e.hp[1], 20)  # 乙已回手不幽靈觸發

    def test_deck_out_stops_faith_deduction(self):
        e = _env(); e.faith_count = [7, 0]; e.decks[0] = []
        card = _card("來源", typ="spell", cost=1, branches=[
            _br("fanfare", [{"action_type": "draw", "value": 1}]),
            {"trigger": "fanfare", "condition_type": "faith",
             "condition_threshold": 5,
             "actions": [{"action_type": "dmg_face", "value": 3,
                          "target": "opp_leader"}]}])
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(e.faith_count[0], 7)
        self.assertEqual(e.hp[1], 20)

    def test_shuffle_no_card_no_shuffle(self):
        e = _env()
        e.decks[0] = [_card("d%d" % i, typ="spell", cost=1)
                      for i in range(10)]
        before = [c["name"] for c in e.decks[0]]
        e.execute_compiled_branches(_src([{
            "action_type": "shuffle_hand_to_deck", "value": 1}]),
            trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in e.decks[0]], before)

    def test_tutor_distinct_includes_burned(self):
        e = _env()
        e.hands[0] = [_card("h%d" % i, typ="spell", cost=1)
                      for i in range(9)]
        e.decks[0] = [_card("異名法術", typ="spell", cost=1),
                      _card("同名法術", typ="spell", cost=1),
                      _card("同名法術", typ="spell", cost=1)]
        e.execute_compiled_branches(_src([{
            "action_type": "tutor", "value": 2,
            "distinct_name": True, "counts_as_draw": True,
            "filter_type": "spell", "filter_cost": 1}]),
            trigger="fanfare", owner=0)
        burned = sorted(c["name"] for c in e.burned_cards[0])
        self.assertEqual(burned, ["同名法術", "異名法術"])

    def test_once_per_turn_reset_before_turn_draw(self):
        e = _env(); e.hp = [15, 20]
        emb = {"name": "紋章", "type": "emblem",
               "effects_v2": {"branches": [
                   _br("card_drawn",
                       [{"action_type": "heal", "value": 1,
                         "target": "my_leader"}],
                       once_per_turn=True)],
                   "keywords": [], "target_mode": "none"}}
        e.emblems[0] = [emb]
        e.decks = [[_card("x", typ="spell", cost=1)] * 5,
                   [_card("y", typ="spell", cost=1)] * 5]
        e._draw_cards(0, 1)
        self.assertEqual(e.hp[0], 16)
        e.step(158); e.step(158)  # 雙方結束，回到自己回合抽牌
        self.assertEqual(e.hp[0], 17)

    def test_bane_ability_damage_no_destroy(self):
        # pending 查證鎖定：必殺僅交戰，能力傷害不破壞
        e = _env()
        src_f = _f("必殺者", kw=["bane"], branches=[
            _br("fanfare", [{"action_type": "dmg_follower",
                             "value": 1,
                             "target": "chosen_opp_follower"}])])
        e.boards = [[src_f], [_f("敵", hp=5)]]
        e.execute_compiled_branches(
            src_f.card_data, trigger="fanfare", owner=0,
            self_follower=src_f)
        self.assertEqual(len(e.boards[1]), 1)
        self.assertEqual(e.boards[1][0].hp, 4)


if __name__ == "__main__":
    unittest.main()
