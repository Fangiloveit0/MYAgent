# -*- coding: utf-8 -*-
"""線LK255B：指定內護符通用機制稽核。

清單來源：repo 無 data/cards.json（本機檔），指定 516 張
全清單無法在此環境重建；可查來源為 effect_overrides.json
（474 條/475 card_id，其中倒數或策動護符條目 27）+
compile（type2 護符/3 倒數護符正規化、【倒數_N】解析）
+ ALT_FORMS 結晶 5/激奏 5。通用機制逐項實跑：倒數遞減
時機/歸零破壞、策動費用與次數、謝幕曲、結晶替代形態
不洩漏、護符破壞觸發天書信仰+1、滿場/領袖區上限、
消失 vs 破壞。

真 bug（本線修）：結晶/激奏替代形態離場未還原原卡——
回手後仍是 1 費倒數護符可重打、已破壞池複製/召喚洩漏
護符形態、洗回牌堆被從者過濾排除、激奏墓地身分為法術。
修法：打出時暫存原身分，_restore_alt_form 於回手/入
已破壞池/墓地身分/複製入手/印刷身分還原時還原。
"""
import copy, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402

LW = [{"trigger": "last_words", "condition_type": "none",
       "actions": [{"action_type": "dmg_face",
                    "target": "opp_leader", "value": 2}]}]


def _card(name="護符", cost=1, ctype="amulet", branches=None,
          cd=None, cid=999, atk=0, hp=0):
    c = {"card_id": cid, "name": name, "type": ctype,
         "cost": cost, "atk": atk, "hp": hp, "keywords": [],
         "effects_v2": {"branches": branches or [],
                        "keywords": [], "target_mode": "none"}}
    if cd is not None:
        c["effects_v2"]["countdown"] = cd
        c["countdown"] = cd
    return c


def _env(pp=5):
    e = SVHeadlessEnv([], [], seed=3)
    e.hands = [[], []]; e.boards = [[], []]
    e.decks = [[{"name": f"d{i}", "type": "spell", "cost": 1,
                 "effects_v2": {"branches": []}}
                for i in range(20)] for _ in range(2)]
    e.active = 0; e.turn = 8
    e.cur_pp = [pp, 7]; e.max_pp = [8, 7]; e.hp = [20, 20]
    return e


def _faith(e, side=0):
    e.emblems[side].append({
        "name": "信仰：古老天書‧莉安托絲", "is_faith": True,
        "type": "amulet", "cost": 0, "countdown": None,
        "effects_v2": {"branches": [{
            "trigger": "ally_amulet_destroyed",
            "condition_type": "none",
            "actions": [{"action_type": "gain_faith",
                         "value": 1}]}]}})


def _crystallize(e):
    e.hands[0] = [_card("崇敬的塗抹者", 4, "follower",
                        cid=10662110, atk=5, hp=3)]
    assert e.step(0)
    return e.amulet_entities[0][0]


class TestCountdown(unittest.TestCase):
    def test_decrement_owner_turn_start_only_and_zero_destroy(self):
        e = _env(); _faith(e)
        e.hands[0] = [_card("倒數1", 1, cd=1,
                            branches=copy.deepcopy(LW))]
        self.assertTrue(e.step(0))
        e.step(158)  # 敵方回合開始不遞減
        self.assertEqual(len(e.amulet_entities[0]), 1)
        self.assertEqual(e.hp, [20, 20])
        e.step(158)  # 自己回合開始歸零破壞+謝幕+信仰
        self.assertEqual(len(e.amulet_entities[0]), 0)
        self.assertEqual(e.hp, [20, 18])
        self.assertEqual(e.faith_count[0], 1)
        self.assertEqual(e.amulet_count[0], 0)

    def test_start_of_turn_fires_before_expire(self):
        e = _env()
        br = [{"trigger": "start_of_turn",
               "condition_type": "none",
               "actions": [{"action_type": "draw",
                            "value": 1}]}] + copy.deepcopy(LW)
        e._enter_amulet_entity(0, _card("倒數1", 1, cd=1,
                                        branches=br))
        e.step(158); e.step(158)
        self.assertEqual(len(e.hands[0]), 2)  # 回合抽+開始抽
        self.assertEqual(len(e.amulet_entities[0]), 0)
        self.assertEqual(e.hp[1], 18)

    def test_adjust_countdown_plus_delays(self):
        e = _env(); _faith(e)
        ent = e._enter_amulet_entity(
            0, _card("倒數1", 1, cd=1,
                     branches=copy.deepcopy(LW)))
        src = _card("倒數+1", 1, "spell", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "adjust_countdown",
                         "target": "all_my_followers",
                         "value": 1}]}])
        e.execute_compiled_branches(src, trigger="fanfare",
                                    owner=0)
        self.assertEqual(ent["countdown"], 2)
        e.step(158); e.step(158)
        self.assertEqual(e.amulet_entities[0][0]["countdown"], 1)
        self.assertEqual(e.hp[1], 20)


class TestEngage(unittest.TestCase):
    def test_cost_once_and_reset_next_own_turn(self):
        e = _env(pp=5)
        br = [{"trigger": "act", "condition_type": "none",
               "act_cost": 1,
               "actions": [{"action_type": "draw", "value": 1}]}]
        e.hands[0] = [_card("策動護符", 1, branches=br)]
        self.assertTrue(e.step(0))
        self.assertEqual(e.get_legal_mask()[160], 1.0)
        self.assertTrue(e.step(160))
        self.assertEqual(e.cur_pp[0], 3)
        self.assertEqual(e.get_legal_mask()[160], 0.0)
        e.step(158); e.step(158)
        self.assertEqual(e.get_legal_mask()[160], 1.0)

    def test_repeatable_until_pp_out(self):
        e = _env(pp=2)
        br = [{"trigger": "act", "condition_type": "none",
               "act_cost": 1, "act_repeatable": True,
               "actions": [{"action_type": "draw", "value": 1}]}]
        e._enter_amulet_entity(0, _card("重複策動", 1,
                                        branches=br))
        self.assertTrue(e.step(160))
        self.assertTrue(e.step(160))
        self.assertEqual(e.get_legal_mask()[160], 0.0)
        self.assertFalse(e.step(160))
        self.assertEqual(len(e.hands[0]), 2)

    def test_act_self_destroy_faith(self):
        e = _env(); _faith(e)
        br = [{"trigger": "act", "condition_type": "none",
               "act_cost": 1,
               "actions": [{"action_type": "destroy_amulet",
                            "target": "self"}]}]
        e._enter_amulet_entity(0, _card("自毀策動", 1,
                                        branches=br))
        self.assertTrue(e.step(160))
        self.assertEqual(len(e.amulet_entities[0]), 0)
        self.assertEqual(e.faith_count[0], 1)


class TestVanishVsDestroy(unittest.TestCase):
    def test_banish_no_last_words_no_faith(self):
        e = _env(); _faith(e)
        ent = e._enter_amulet_entity(
            0, _card("謝幕護符", 1, branches=copy.deepcopy(LW)))
        e._banish_amulet_entity(0, ent)
        self.assertEqual(e.hp, [20, 20])
        self.assertEqual(e.faith_count[0], 0)
        self.assertEqual(e.destroyed_cards[0], [])

    def test_destroy_last_words_and_faith(self):
        e = _env(); _faith(e)
        ent = e._enter_amulet_entity(
            0, _card("謝幕護符", 1, branches=copy.deepcopy(LW)))
        e._destroy_amulet_entity(0, ent)
        self.assertEqual(e.hp, [20, 18])
        self.assertEqual(e.faith_count[0], 1)
        self.assertEqual(len(e.destroyed_cards[0]), 1)

    def test_transform_no_last_words_no_faith(self):
        e = _env(); _faith(e)
        e._enter_amulet_entity(
            0, _card("被變身護符", 1,
                     branches=copy.deepcopy(LW)))
        src = _card("變身", 1, "spell", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "transform_follower",
                         "target": "chosen_my_card", "value": 2,
                         "hp_value": 2,
                         "token_name": "變身體"}]}])
        e.execute_compiled_branches(src, trigger="fanfare",
                                    owner=0, chosen_my=0)
        self.assertEqual([f.name for f in e.boards[0]], ["變身體"])
        self.assertEqual(e.hp, [20, 20])
        self.assertEqual(e.faith_count[0], 0)

    def test_evidence_zero_is_destroy(self):
        e = _env(); _faith(e)
        e._enter_amulet_entity(
            0, _card("神域的物證", 1,
                     branches=copy.deepcopy(LW)))
        e._adjust_evidence(0, -1)
        self.assertEqual(len(e.amulet_entities[0]), 0)
        self.assertEqual(e.faith_count[0], 1)
        self.assertEqual(e.evidence_count[0], 0)


class TestCaps(unittest.TestCase):
    def test_board_full_blocks_amulet_and_crystallize(self):
        e = _env(pp=1)
        for i in range(5):
            e._enter_amulet_entity(0, _card(f"佔格{i}", 1))
        e.hands[0] = [_card("新護符", 1),
                      _card("崇敬的塗抹者", 4, "follower",
                            cid=10662110, atk=5, hp=3)]
        m = e.get_legal_mask()
        self.assertEqual(m[0], 0.0)
        self.assertEqual(m[13], 0.0)  # 結晶亦佔格

    def test_expire_frees_slot_for_last_words_summon(self):
        e = _env(); _faith(e)
        for i in range(4):
            e._enter_amulet_entity(0, _card(f"佔格{i}", 1))
        br = [{"trigger": "last_words",
               "condition_type": "none",
               "actions": [{"action_type": "summon_follower",
                            "value": 2, "secondary_value": 1,
                            "hp_value": 2, "side": "my",
                            "token_name": "謝幕兵"}]}]
        e._enter_amulet_entity(0, _card("倒數1滿場", 1, cd=1,
                                        branches=br))
        e.step(158); e.step(158)
        self.assertEqual([f.name for f in e.boards[0]],
                         ["謝幕兵"])
        self.assertEqual(e.faith_count[0], 1)

    def test_leader_zone_cap_faith_counts_and_not_removed(self):
        e = _env(); _faith(e)
        for i in range(4):
            self.assertTrue(e._add_emblem(0, {
                "name": f"紋章{i}", "type": "amulet",
                "effects_v2": {"branches": [],
                               "is_emblem": True}}))
        self.assertEqual(len(e.emblems[0]), 5)
        self.assertFalse(e._add_emblem(0, {
            "name": "紋章5", "type": "amulet",
            "effects_v2": {"branches": [], "is_emblem": True}}))
        src = _card("清紋章", 1, "spell", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "remove_emblems",
                         "side": "my"}]}])
        e.execute_compiled_branches(src, trigger="fanfare",
                                    owner=0)
        self.assertEqual([x["name"] for x in e.emblems[0]],
                         ["信仰：古老天書‧莉安托絲"])


class TestAltFormNoLeak(unittest.TestCase):
    def test_bounce_crystallize_restores_follower(self):
        e = _env(pp=1); _crystallize(e)
        src = _card("回手", 1, "spell", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "bounce_follower",
                         "target": "chosen_my_card"}]}])
        e.execute_compiled_branches(src, trigger="fanfare",
                                    owner=0, chosen_my=0)
        self.assertEqual(len(e.hands[0]), 1)
        c = e.hands[0][0]
        self.assertEqual((c["type"], c["cost"], c["atk"],
                          c["hp"]), ("follower", 4, 5, 3))
        self.assertNotIn("alt_form", c)
        self.assertNotIn("countdown", c)
        e.cur_pp[0] = 5
        self.assertTrue(e.step(0))
        self.assertEqual(len(e.boards[0]), 1)
        self.assertEqual(len(e.amulet_entities[0]), 0)

    def test_destroyed_pool_identity_is_original(self):
        e = _env(pp=1); ent = _crystallize(e)
        e._destroy_amulet_entity(0, ent)
        self.assertEqual([f.name for f in e.boards[0]],
                         ["崇敬的塗抹者"])
        pool = e.destroyed_cards[0]
        self.assertEqual(len(pool), 1)
        self.assertEqual((pool[0]["type"], pool[0]["cost"]),
                         ("follower", 4))
        self.assertNotIn("alt_form", pool[0])

    def test_copy_and_summon_from_destroyed(self):
        for atype in ("copy_from_destroyed",
                      "summon_from_destroyed"):
            e = _env(pp=1); ent = _crystallize(e)
            e._destroy_amulet_entity(0, ent)
            e.boards[0] = []
            src = _card("回收", 1, "spell", branches=[{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [{"action_type": atype,
                             "value": 1}]}])
            e.execute_compiled_branches(src, trigger="fanfare",
                                        owner=0)
            if atype == "copy_from_destroyed":
                c = e.hands[0][0]
                self.assertEqual((c["type"], c["cost"]),
                                 ("follower", 4))
            else:
                self.assertEqual([f.name for f in e.boards[0]],
                                 ["崇敬的塗抹者"])
                self.assertEqual(len(e.amulet_entities[0]), 0)

    def test_add_to_deck_highest_cost_includes_crystallize(self):
        e = _env(pp=1); ent = _crystallize(e)
        e._destroy_amulet_entity(0, ent)
        src = _card("輪迴", 1, "spell", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "add_to_deck",
                         "source": "destroyed_highest_cost",
                         "value": 1}]}])
        before = len(e.decks[0])
        e.execute_compiled_branches(src, trigger="fanfare",
                                    owner=0)
        self.assertEqual(len(e.decks[0]), before + 1)

    def test_accelerate_graveyard_identity_is_original(self):
        e = _env(pp=1)
        e.hands[0] = [_card("邃古的獄卒", 5, "follower",
                            cid=10901110, atk=4, hp=4)]
        self.assertTrue(e.step(0))
        gy = e.graveyard_cards[0]
        self.assertEqual(len(gy), 1)
        self.assertEqual((gy[0]["type"], gy[0]["cost"]),
                         ("follower", 5))
        self.assertNotIn("alt_form", gy[0])


if __name__ == "__main__":
    unittest.main()
