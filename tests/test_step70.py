# -*- coding: utf-8 -*-
"""Step70：先攻抽牌、探鼠條件、最新6彈編譯強化、CR分段壓縮。"""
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
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from compile_effects_llm import (  # noqa: E402
    compile_with_local_heuristic, effects_audit,
    format_effects_audit)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


MOUSE_TEXT = (
    "【突進】當這張卡片進入戰場時，如果自己戰場上其他"
    "原始消費為1的卡片張數為2以上，則會使這張卡片+2/+1。"
)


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


def _deck(prefix):
    return [_card(f"{prefix}{i}", f"{prefix}牌{i}")
            for i in range(40)]


def _mouse_card():
    compiled = compile_with_local_heuristic(MOUSE_TEXT)
    return _card(
        "mouse", "好奇的探鼠", cost=1, atk=1, hp=1,
        keywords=compiled["keywords"], effects_v2=compiled)


def _play_mouse(board_cards):
    """在指定既有場面打出探鼠，回傳入場後的探鼠 Follower。"""
    env = SVHeadlessEnv([], [])
    env.hands = [[_mouse_card()], []]
    env.decks = [[], []]
    env.boards = [[Follower(card) for card in board_cards], []]
    env.active = 0
    env.turn = 1
    env.max_pp = [1, 0]
    env.cur_pp = [1, 0]
    env.step(0)  # hand_idx 0、無目標
    return env.boards[0][-1]


class TestOpeningDraw(unittest.TestCase):
    def test_first_player_draws_after_mulligan(self):
        env = SVHeadlessEnv(_deck("a"), _deck("b"))
        self.assertEqual(env.active, 0)
        self.assertEqual(env.turn, 1)
        self.assertEqual([len(env.hands[0]), len(env.hands[1])], [5, 4])
        self.assertEqual([len(env.decks[0]), len(env.decks[1])],
                         [35, 36])
        self.assertEqual(env.max_pp, [1, 0])
        self.assertEqual(env.cur_pp, [1, 0])

    def test_second_player_draws_on_own_first_turn(self):
        env = SVHeadlessEnv(_deck("a"), _deck("b"))
        env.step(158)  # 結束回合
        self.assertEqual(env.active, 1)
        self.assertEqual(len(env.hands[1]), 5)
        self.assertEqual(len(env.decks[1]), 35)
        self.assertEqual(env.max_pp[1], 1)
        self.assertEqual(env.cur_pp[1], 1)

    def test_small_decks_do_not_overdraw(self):
        env = SVHeadlessEnv(_deck("a")[:3], _deck("b")[:2])
        self.assertEqual([len(env.hands[0]), len(env.hands[1])], [3, 2])
        self.assertEqual([len(env.decks[0]), len(env.decks[1])], [0, 0])


class TestCuriousMouseCondition(unittest.TestCase):
    def test_compiler_keeps_other_original_cost_threshold(self):
        compiled = compile_with_local_heuristic(MOUSE_TEXT)
        self.assertFalse(compiled["needs_llm"])
        self.assertIn("rush", compiled["keywords"])
        self.assertEqual(len(compiled["branches"]), 1)
        branch = compiled["branches"][0]
        self.assertEqual(branch["trigger"], "self_entered")
        self.assertEqual(branch["condition_type"], "threshold")
        self.assertEqual(branch["condition_threshold"], 2)
        self.assertEqual(
            branch["condition_metric"],
            "my_other_board_original_cost_1_count")
        self.assertEqual(branch["condition_op"], ">=")
        self.assertEqual(branch["actions"][0]["action_type"],
                         "buff_self")
        self.assertEqual(branch["actions"][0]["value"], 2)
        self.assertEqual(branch["actions"][0]["secondary_value"], 1)

    def test_empty_board_stays_one_one(self):
        mouse = _play_mouse([])
        self.assertEqual((mouse.atk, mouse.hp), (1, 1))
        self.assertTrue(mouse.can_attack)
        self.assertFalse(mouse.can_face)

    def test_one_other_one_cost_does_not_trigger(self):
        # 加上探鼠自己雖有兩張 1 費，但「其他」只有一張。
        mouse = _play_mouse([_card("ally1", "一費從者")])
        self.assertEqual((mouse.atk, mouse.hp), (1, 1))

    def test_two_other_one_cost_cards_trigger(self):
        mouse = _play_mouse([
            _card("ally1", "一費從者甲"),
            _card("ally2", "一費從者乙"),
        ])
        self.assertEqual((mouse.atk, mouse.hp), (3, 2))

    def test_other_costs_do_not_count(self):
        mouse = _play_mouse([
            _card("ally1", "一費從者"),
            _card("ally2", "二費從者", cost=2, atk=2, hp=2),
        ])
        self.assertEqual((mouse.atk, mouse.hp), (1, 1))

    def test_original_cost_ignores_cost_reduction(self):
        # 原始 1 費即使被減到 0 仍計入；原始 2 費即使
        # 有效費用降到 1 也不計入。
        mouse = _play_mouse([
            _card("ally1", "原始一費", cost=1,
                  cost_reduction=1),
            _card("ally2", "原始二費", cost=2, atk=2, hp=2,
                  cost_reduction=1),
        ])
        self.assertEqual((mouse.atk, mouse.hp), (1, 1))

        mouse = _play_mouse([
            _card("ally1", "原始一費甲", cost=1,
                  cost_reduction=1),
            _card("ally2", "原始一費乙", cost=1),
        ])
        self.assertEqual((mouse.atk, mouse.hp), (3, 2))



class TestCrSegmentedCompression(unittest.TestCase):
    def test_bands_win_less_loss_more(self):
        import ladder_cr as lc
        prev_win, prev_loss = 99, 0
        for cr in (1500, 1650, 1750, 1850, 2000, 2200):
            win = lc.update_cr(cr, cr, 1.0, 100, 100)[2]
            loss = lc.update_cr(cr, cr, 0.0, 100, 100)[2]
            self.assertLess(win, prev_win, cr)
            self.assertLess(loss, 0)
            if cr >= 1650:
                self.assertGreater(abs(loss), win, cr)
            prev_win = win
        self.assertEqual(lc.MAX_CR, 2400.0)
        self.assertEqual(lc.cr_band_factors(1500), (1.0, 1.0))
        self.assertEqual(lc.cr_band_factors(2200), (0.35, 1.65))

    def test_cap_2400_and_low_band_zero_sum(self):
        import ladder_cr as lc
        new_a, _b, delta = lc.update_cr(2399, 2399, 1.0, 100, 100)
        self.assertLessEqual(new_a, 2400.0)
        new_a, new_b, delta = lc.update_cr(1500, 1500, 1.0, 100, 100)
        self.assertAlmostEqual(new_a - 1500, -(new_b - 1500))
        # 高段通縮：贏加得比輸扣得少
        a, b, _ = lc.update_cr(2200, 2200, 1.0, 100, 100)
        self.assertLess(a - 2200, 2200 - b)


def _env_with(board0=(), board1=(), hand0=()):
    env = SVHeadlessEnv([], [])
    env.hands = [list(hand0), []]
    env.decks = [[_card(f"d{i}", f"牌{i}") for i in range(10)],
                 [_card(f"e{i}", f"牌{i}") for i in range(10)]]
    env.boards = [[Follower(c) for c in board0],
                  [Follower(c) for c in board1]]
    env.active = 0
    env.turn = 8
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _compiled_card(cid, name, text, cost=1, atk=1, hp=1, **kw):
    comp = compile_with_local_heuristic(text)
    return _card(cid, name, cost=cost, atk=atk, hp=hp,
                 keywords=comp["keywords"], effects_v2=comp,
                 target=comp["target_mode"], **kw)


class TestCompilerStep70(unittest.TestCase):
    def test_unknown_condition_suppressed_not_misfired(self):
        comp = compile_with_local_heuristic(
            "入場曲 若自己的牌堆中沒有重複的卡，抽2張牌。")
        self.assertTrue(comp["needs_llm"])
        self.assertEqual(comp["branches"][0]["condition_type"],
                         "unsupported")
        env = _env_with(hand0=[_compiled_card(
            "x", "未知條件", "入場曲 若自己的牌堆中沒有重複的卡，抽2張牌。")])
        before = len(env.hands[0])
        env.step(0)
        self.assertEqual(len(env.hands[0]), before - 1)  # 未抽牌

    def test_accelerate_crystallize_suppressed(self):
        for text in ("【激奏_2】抽1張牌。", "【結晶_2】抽1張牌。"):
            comp = compile_with_local_heuristic(text)
            self.assertTrue(comp["needs_llm"], text)
            self.assertEqual(comp["branches"][0]["condition_type"],
                             "unsupported", text)

    def test_other_followers_exclude_self(self):
        env = _env_with(
            board0=[_card("a", "隊友", atk=2, hp=2)],
            hand0=[_compiled_card(
                "x", "增益者", "入場曲 給予自己的其他從者全體+2/+0。")])
        env.step(0)
        self.assertEqual(env.boards[0][0].atk, 4)
        self.assertEqual(env.boards[0][-1].atk, 1)  # 自身不吃

    def test_multi_target_and_stat_filter(self):
        comp = compile_with_local_heuristic("入場曲 破壞2個敵方從者。")
        act = comp["branches"][0]["actions"][0]
        self.assertEqual(act["target_count"], 2)
        env = _env_with(
            board1=[_card("a", "甲", atk=3, hp=3),
                    _card("b", "乙", atk=2, hp=2),
                    _card("c", "丙", atk=1, hp=1)],
            hand0=[_compiled_card("x", "破壞者",
                                  "入場曲 破壞2個敵方從者。")])
        env.step(2)  # 指定敵第1格，其餘自動最佳
        self.assertEqual(len(env.boards[1]), 1)
        comp = compile_with_local_heuristic(
            "入場曲 破壞1個攻擊力3以下的敵方從者。")
        self.assertEqual(
            comp["branches"][0]["actions"][0]["filter_atk_max"], 3)

    def test_barrier_and_remove_keyword(self):
        env = _env_with(
            board1=[_card("a", "守護者", atk=2, hp=3,
                          keywords=["ward", "barrier"])],
            hand0=[_compiled_card(
                "x", "移除者", "入場曲 使1個敵方從者失去【守護】。")])
        self.assertTrue(env.boards[1][0].barrier)
        env.step(2)
        self.assertFalse(env.boards[1][0].ward)
        env._damage_follower(1, env.boards[1][0], 3)
        self.assertEqual(env.boards[1][0].hp, 3)  # 障壁擋下
        self.assertFalse(env.boards[1][0].barrier)
        env._damage_follower(1, env.boards[1][0], 3)
        self.assertEqual(env.boards[1][0].hp, 0)

    def test_evolve_action_and_reanimate(self):
        env = _env_with(
            board0=[_card("a", "隊友", atk=2, hp=2)],
            hand0=[_compiled_card(
                "x", "進化者", "入場曲 使1個自己的從者進化。")])
        env.step(8)  # 指定我方第1格
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (4, 4))
        self.assertTrue(env.boards[0][0].evolved)
        env2 = _env_with(hand0=[_compiled_card(
            "y", "亡召者", "入場曲 【亡者召還_4】")])
        env2.graveyard[0] = 2
        # Step136：亡者召還池為已被破壞從者（destroyed_
        # followers），非墓地清單。
        env2.destroyed_followers[0] = [
            _card("g1", "二費亡者", cost=2, atk=2, hp=2, _entered_field=True),
            _card("g2", "四費亡者", cost=4, atk=4, hp=4, _entered_field=True)]
        env2.step(0)
        names = [f.name for f in env2.boards[0]]
        self.assertIn("四費亡者", names)

    def test_enhance_faith_skybound(self):
        env = _env_with(hand0=[_compiled_card(
            "x", "爆能", "【爆能強化_7】給予敵方主戰者5點傷害。",
            cost=3)])
        env.cur_pp[0] = 10
        env.step(0)  # 付3 + 差額4 = 7
        self.assertEqual(env.hp[1], 15)
        self.assertEqual(env.cur_pp[0], 3)
        env = _env_with(hand0=[_compiled_card(
            "x", "爆能", "【爆能強化_7】給予敵方主戰者5點傷害。",
            cost=3)])
        env.cur_pp[0] = 5  # 付3後剩2，不足差額4
        env.step(0)
        self.assertEqual(env.hp[1], 20)
        env = _env_with(hand0=[_compiled_card(
            "x", "信仰", "【信仰_5】抽1張牌。")])
        env.faith_count[0] = 5
        before = len(env.hands[0])
        env.step(0)
        self.assertEqual(env.faith_count[0], 0)
        self.assertEqual(len(env.hands[0]), before)  # -1打出+1抽

    def test_destroy_amulet_and_audit(self):
        env = _env_with(hand0=[_compiled_card(
            "x", "拆符", "入場曲 破壞1個敵方護符。")])
        env.amulet_count[1] = 2
        env.step(0)
        self.assertEqual(env.amulet_count[1], 1)
        cards = {
            "1": {"name": "甲", "card_set_id": "10010",
                  "skill_text": "入場曲 抽1張牌。"},
            "2": {"name": "乙", "card_set_id": "10010",
                  "skill_text": "【激奏_2】抽1張牌。"},
        }
        audit = effects_audit(cards)
        self.assertEqual(audit["with_text"], 2)
        self.assertEqual(audit["needs_llm"], 1)
        self.assertIn("覆蓋率", format_effects_audit(audit))

    def test_crawl_defaults_and_setup_flow(self):
        import module_1_database as db
        self.assertEqual(db.DEFAULT_CRAWL_MAX_PAGES, 60)
        here = os.path.dirname(__file__)
        with open(os.path.join(here, "..", "sv_ai_v2",
                               "setup_all.bat"),
                  encoding="ascii") as f:
            bat = f.read()
        self.assertLess(bat.index("--mode crawl"),
                        bat.index("compile_effects_llm"))
        self.assertIn("[7/7]", bat)


    def test_adahime_deck_summon_and_super_evolve_buff(self):
        # Nai 實例：死境的弒滅者·徒姬入場隨機召喚2種牌堆
        # 2費以下夜魔從者（不同名稱），進場給突進；
        # 超進化其他夜魔全體+2/+2（原模擬沒拉東西）。
        text = ("【入場曲】從自己的牌組中隨機召喚2個不同名稱的"
                "原始消費2以下的夜魔從者到自己的戰場上。"
                "當自己的其他夜魔從者進入戰場時，給予其【突進】。"
                "【超進化時】給予自己戰場上其他夜魔從者全體+2/+2。")
        comp = compile_with_local_heuristic(text)
        self.assertFalse(comp["needs_llm"])
        act = comp["branches"][0]["actions"][0]
        self.assertEqual(act["action_type"], "summon_from_deck")
        self.assertEqual(act["filter_cost_max"], 2)
        self.assertEqual(act["filter_class_id"], 5)
        self.assertTrue(act["distinct_name"])
        adahime = _compiled_card("ada", "死境的弒滅者·徒姬", text,
                                 cost=6, atk=4, hp=4)
        adahime["class_id"] = 5
        env = _env_with(hand0=[adahime])
        env.decks[0] = [
            dict(_card("a", "夜魔甲", cost=2, atk=2, hp=2),
                 class_id=5),
            dict(_card("a2", "夜魔甲", cost=2, atk=2, hp=2),
                 class_id=5),
            dict(_card("b", "夜魔乙", cost=1), class_id=5),
            dict(_card("c", "夜魔丙", cost=3, atk=3, hp=3),
                 class_id=5),
            dict(_card("d", "中立丁", cost=1), class_id=0),
        ]
        env.sep = [2, 2]
        env.step(0)
        names = [f.name for f in env.boards[0]]
        self.assertEqual(len(env.boards[0]), 3)
        self.assertIn("夜魔甲", names)
        self.assertIn("夜魔乙", names)
        for f in env.boards[0][1:]:
            self.assertTrue(f.can_attack)   # 突進
            self.assertFalse(f.can_face)
        env.step(122)  # 超進化徒姬（第1格）
        stats = {f.name: (f.atk, f.hp) for f in env.boards[0]}
        self.assertEqual(stats["死境的弒滅者·徒姬"], (7, 7))
        self.assertEqual(stats["夜魔甲"], (4, 4))
        self.assertEqual(stats["夜魔乙"], (3, 3))


if __name__ == "__main__":
    unittest.main()
