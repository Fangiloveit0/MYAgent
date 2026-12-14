# -*- coding: utf-8 -*-
"""Step182：just_added_hand 登記稽核。

「加入手牌的卡片獲得/消費-」以 _last_added_hand 身分登記
作用。舊版多條加入手牌路徑登記不完整：
- add_to_hand 多張只登記最後一張、墓地回收不登記、
  滿手加入失敗不清舊登記（組裝失敗滿手時授予誤落舊卡）；
- tutor 檢索入手不登記，授予/減費誤落舊登記卡；
- copy_to_hand/copy_from_destroyed 複製失敗（滿手/池空）
  不清舊登記；
- transform_hand_card 多張只登記最後一張、失敗不清；
- bounce 回自己手牌不登記；draw_until/雙方抽牌不登記；
- cost_reduce_hand 以 dict 複本替換手牌後登記身分失效，
  第二次 just_added 作用漏掉同一批卡。
修：所有加入手牌路徑登記實際加入者全數，失敗清空；
減費替換同步更新登記身分。跨進化→超進化保留登記
（羅弗拉德，Step153）不變。
"""
import json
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

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _act(action_type, value=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": 0, "keyword": "", "target": ""}
    act.update(extra)
    return act


def _card(name="卡", cost=2, atk=2, hp=2, ctype="follower",
          branches=None):
    return {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [], "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}


def _env():
    env = SVHeadlessEnv([], [], seed=182)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}", cost=1) for i in range(20)],
                 [_card(f"敵牌庫{i}", cost=1) for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _run(env, actions):
    card = _card("法術", ctype="spell", branches=[{
        "trigger": "fanfare", "condition_type": "none",
        "condition_threshold": 0, "actions": actions}])
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


def _grant_ward():
    return _act("gain_keyword_hand", 0, keyword="ward",
                target="just_added_hand")


class TestJustAddedHand(unittest.TestCase):
    def test_add_full_hand_no_stale_grant(self):
        # 組裝失敗型：滿手加入失敗，授予不落舊登記卡
        env = _env()
        stale = _card("舊卡")
        env.hands[0] = [stale] + [_card(f"手{i}") for i in range(8)]
        env._last_added_hand = [stale]
        _run(env, [_act("add_to_hand", 1, token_name="新人"),
                   _grant_ward()])
        self.assertEqual(stale["keywords"], [])
        self.assertEqual(env._last_added_hand, [])

    def test_add_two_both_granted(self):
        env = _env()
        _run(env, [_act("add_to_hand", 2, token_name="新人"),
                   _grant_ward()])
        self.assertEqual(
            [c["keywords"] for c in env.hands[0]],
            [["ward"], ["ward"]])

    def test_tutor_registers(self):
        env = _env()
        stale = _card("舊卡")
        env.hands[0] = [stale]
        env._last_added_hand = [stale]
        env.decks[0] = [_card("檢索目標", cost=3)]
        _run(env, [_act("tutor", 1), _grant_ward()])
        self.assertEqual(stale["keywords"], [])
        self.assertEqual(env.hands[0][1]["name"], "檢索目標")
        self.assertEqual(env.hands[0][1]["keywords"], ["ward"])

    def test_graveyard_recycle_registers(self):
        env = _env()
        stale = _card("舊卡")
        env.hands[0] = [stale]
        env._last_added_hand = [stale]
        env.graveyard[0] = 1
        env.graveyard_cards[0] = [_card("墓地卡")]
        _run(env, [_act("add_to_hand", 1, source="graveyard"),
                   _grant_ward()])
        self.assertEqual(stale["keywords"], [])
        self.assertEqual(env.hands[0][1]["keywords"], ["ward"])

    def test_copy_full_hand_no_stale_reduce(self):
        env = _env()
        stale = _card("舊卡", cost=5)
        env.hands[0] = [stale] + [_card(f"手{i}") for i in range(8)]
        env._last_added_hand = [stale]
        _run(env, [_act("copy_to_hand", 1),
                   _act("cost_reduce_hand", 3,
                        target="just_added_hand")])
        self.assertNotIn("cost_reduction", env.hands[0][0])

    def test_copy_from_destroyed_empty_clears(self):
        env = _env()
        stale = _card("舊卡")
        env.hands[0] = [stale]
        env._last_added_hand = [stale]
        _run(env, [_act("copy_from_destroyed", 1), _grant_ward()])
        self.assertEqual(stale["keywords"], [])

    def test_bounce_own_registers_opp_clears(self):
        env = _env()
        mine = Follower(_card("我方從者"), summon_sick=False)
        env.boards[0] = [mine]
        _run(env, [_act("bounce_follower", 1,
                        target="chosen_my_follower"),
                   _grant_ward()])
        self.assertEqual(env.hands[0][0]["name"], "我方從者")
        self.assertEqual(env.hands[0][0]["keywords"], ["ward"])
        # 回敵方手牌：自己登記清空，授予不落舊卡
        env2 = _env()
        stale = _card("舊卡")
        env2.hands[0] = [stale]
        env2._last_added_hand = [stale]
        env2.boards[1] = [Follower(_card("敵從者"),
                                   summon_sick=False)]
        _run(env2, [_act("bounce_follower", 1,
                         target="chosen_opp_follower"),
                    _grant_ward()])
        self.assertEqual(stale["keywords"], [])
        self.assertEqual(len(env2.hands[1]), 1)

    def test_transform_multi_and_fail(self):
        env = _env()
        env.hands[0] = [_card("手A", cost=1), _card("手B", cost=2)]
        env.decks[1] = [_card("敵卡", cost=3)]
        _run(env, [_act("transform_hand_card", 2), _grant_ward()])
        self.assertEqual(
            [c["keywords"] for c in env.hands[0]],
            [["ward"], ["ward"]])
        # 敵牌堆空：變身失敗，授予不落舊登記卡
        env2 = _env()
        stale = _card("舊卡")
        env2.hands[0] = [stale]
        env2._last_added_hand = [stale]
        env2.decks[1] = []
        _run(env2, [_act("transform_hand_card", 1), _grant_ward()])
        self.assertEqual(stale["keywords"], [])

    def test_draw_until_and_both_register(self):
        env = _env()
        env.hands[0] = [_card("舊卡")]
        _run(env, [_act("draw_until", 3), _grant_ward()])
        self.assertEqual(env.hands[0][0]["keywords"], [])
        self.assertEqual(
            [c["keywords"] for c in env.hands[0][1:]],
            [["ward"], ["ward"]])
        env2 = _env()
        _run(env2, [_act("draw", 1, target="both_players"),
                    _grant_ward()])
        self.assertEqual(env2.hands[0][0]["keywords"], ["ward"])
        self.assertEqual(env2.hands[1][0]["keywords"], [])

    def test_double_cost_reduce_same_batch(self):
        # 減費替換 dict 身分後，第二次 just_added 仍命中
        env = _env()
        _run(env, [_act("add_to_hand", 1, token_name="新人",
                        generated_cost=5),
                   _act("cost_reduce_hand", 1,
                        target="just_added_hand"),
                   _act("cost_reduce_hand", 2,
                        target="just_added_hand")])
        self.assertEqual(env.hands[0][0]["cost_reduction"], 3)

    def test_assembly_failure_override_full_hand(self):
        # 組裝失敗 11071310 覆寫實跑：滿手時不授予舊卡；
        # 有空位時懸絲人偶獲得必殺/守護其一
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        hit = [e for e in ov if 11071310 in e["card_ids"]]
        self.assertEqual(len(hit), 1)
        card = _card("組裝失敗", ctype="spell")
        card["effects_v2"] = hit[0]["effects"]
        env = _env()
        stale = _card("舊卡")
        env.hands[0] = [stale] + [_card(f"手{i}") for i in range(8)]
        env._last_added_hand = [stale]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(stale["keywords"], [])
        env2 = _env()
        env2.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(len(env2.hands[0]), 1)
        kws = env2.hands[0][0]["keywords"]
        self.assertTrue("bane" in kws or "ward" in kws, kws)


if __name__ == "__main__":
    unittest.main()
