# -*- coding: utf-8 -*-
"""Step111D：觸發器與紋章／時序（P1–P6）測試草稿。

對應 REPORT_D.md／PATCH_D.md。測試在本環境不執行，留待本機驗證
（與 test_step102_b／test_step103_d 相同做法）；須在 P1–P6 套用後
執行，否則 P1–P5 測試應失敗（舊行為與官方規則不符）。

測試預期皆以官方規則為依據（見 REPORT_D.md）：
- P1：回合開始觸發先於紋章／倒數護符遞減；倒數 N 的回合開始
  紋章觸發 N 次（卡隆實證）；結算中新獲得者本回合不遞減。
- P2／P3：10503210 大遊戲世界——護符 event_other 可觸發；
  計數含雙邊戰場、排除被打出的卡本身（官方 FAQ：僅敵方場上有
  同費卡亦觸發）。
- P4：10624110 多段爆能只發最高可付段、只扣一次差額。
- P5：90073110 變身打出按 Ω 10 費計價（mask 與扣費皆然）。
- P6：紋章最多 5 個、同名不重複獲得。
- 第 17 項為 10664110 啟發式現況釘住測試（記錄 [近似]，非修復）。

注意：test_step102_b.py:181 以 cur_pp==5 釘住 P5 修復前的錯誤
行為，P5 套用後該斷言須改為 cur_pp==0（見 REPORT_D.md 測試錯
清單）。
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

from compile_effects_llm import validate_override_effects  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _emblem(token_name, countdown, branches):
    """仿 gain_emblem 產出的紋章 dict（見 test_step103_d._emblem）。"""
    emblem = {"id": "emblem", "name": "紋章：" + token_name,
              "type": "amulet", "cost": 0, "atk": 0, "hp": 0,
              "keywords": [],
              "effects_v2": {"target_mode": "none", "keywords": [],
                             "is_emblem": True,
                             "branches": branches}}
    if countdown >= 0:
        emblem["countdown"] = countdown
    return emblem


def _env():
    env = SVHeadlessEnv([], [], seed=111)
    env.hands = [[], []]
    env.decks = [[_card("牌庫%d" % i) for i in range(20)],
                 [_card("敵牌庫%d" % i) for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _own_turn_start(env):
    """結束己方回合再結束對方回合，回到己方回合開始。"""
    self_assert = env.step(158)
    assert self_assert
    self_assert = env.step(158)
    assert self_assert


def _load_override(card_id):
    path = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [e for e in data["overrides"]
            if e["card_ids"] == [card_id]][0]


def _real_card(card_id, name, type_, cost, atk, hp):
    """以 effect_overrides.json 真實條目建卡。"""
    entry = _load_override(card_id)
    card = {"id": name, "name": name, "type": type_, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": entry["effects"]}
    return card


def _soldier_names(env, side=0):
    return [f.card_data["name"] for f in env.boards[side]]


def _soldier_keywords(env, side=0, name="勇烈的士兵"):
    # Step115C：Follower 沒有 keywords 屬性（關鍵字拆解為旗標，
    # 見 module_2_simulator.Follower.__slots__／__init__），故由
    # 印刷關鍵字（card_data keywords＋effects_v2.keywords）、暫時
    # 授予清單與旗標還原有效關鍵字集。bane／drain 為布林旗標；
    # storm／rush 無獨立旗標：本回合剛召喚者以攻擊權還原
    # （突進：可攻擊、不可打臉；疾馳：可攻擊、可打臉）。
    out = []
    for f in env.boards[side]:
        if f.card_data["name"] != name:
            continue
        kws = set(f.card_data.get("keywords") or [])
        kws |= set((f.card_data.get("effects_v2") or {}).get(
            "keywords") or [])
        kws |= set(getattr(f, "temp_keywords", []) or [])
        kws |= set(getattr(f, "temp_keywords_opp_end", []) or [])
        for _flag in ("bane", "drain", "ward", "ambush", "barrier",
                      "intimidate", "light_rune"):
            if getattr(f, _flag, False):
                kws.add(_flag)
        if getattr(f, "entered_this_turn", False):
            if getattr(f, "can_face", False):
                kws.add("storm")
            elif getattr(f, "can_attack", False):
                kws.add("rush")
        out.append(kws)
    return out


class TestStep111DP1TurnStartOrder(unittest.TestCase):
    """P1：回合開始觸發先於紋章／倒數護符遞減。"""

    def _crest_env(self, countdown):
        env = _env()
        env.emblems[0].append(_emblem("測試紋章", countdown, [{
            "trigger": "start_of_turn", "condition_type": "none",
            "actions": [{"action_type": "summon_follower",
                         "token_name": "勇烈的士兵", "value": 2,
                         "hp_value": 2, "keyword": "rush",
                         "secondary_value": 1, "side": "my"}]}]))
        return env

    def test_crest_countdown1_fires_once_then_expires(self):
        # 11064110 進化版（倒數 1）：官方 1 次、舊 sim 0 次。
        env = self._crest_env(1)
        _own_turn_start(env)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 1)
        self.assertEqual(env.emblems[0], [])

    def test_crest_countdown1_super_evolved_fires_twice(self):
        # 11064110 超進化版：倒數 1＋超進化 +1＝倒數 2，
        # 官方連續兩回合開始各 1 次、共 2 次、舊 sim 1 次。
        env = self._crest_env(2)
        _own_turn_start(env)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 1)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(env.emblems[0][0]["countdown"], 1)
        _own_turn_start(env)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 2)
        self.assertEqual(env.emblems[0], [])

    def test_crest_countdown2_fires_twice(self):
        # 11012310（倒數 2）：官方 2 次、舊 sim 1 次。
        # （召喚體以勇烈的士兵計數；真實探鼠 token 無 effects_v2
        #  之 [近似] 屬資料組範圍，見 REPORT_D.md #1。）
        env = self._crest_env(2)
        _own_turn_start(env)
        _own_turn_start(env)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 2)
        self.assertEqual(env.emblems[0], [])

    def test_crest_gained_during_start_of_turn_does_not_tick_same_turn(
            self):
        # 快照語意：回合開始結算中新獲得的倒數 1 紋章本回合不遞減、
        # 不觸發，下回合才觸發 1 次後消失。
        env = _env()
        trigger = _card("觸發從者", atk=2, hp=5, branches=[{
            "trigger": "start_of_turn", "condition_type": "none",
            "actions": [{"action_type": "gain_emblem",
                         "token_name": "測試紋章",
                         "emblem_countdown": 1,
                         "emblem_branches": [{
                             "trigger": "start_of_turn",
                             "condition_type": "none",
                             "actions": [{
                                 "action_type": "summon_follower",
                                 "token_name": "勇烈的士兵",
                                 "value": 2, "hp_value": 2,
                                 "keyword": "rush",
                                 "secondary_value": 1,
                                 "side": "my"}]}]}]}])
        env.boards[0] = [Follower(trigger, summon_sick=False)]
        _own_turn_start(env)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(env.emblems[0][0]["countdown"], 1)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 0)
        _own_turn_start(env)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 1)
        self.assertEqual(env.emblems[0], [])

    def test_countdown_amulet_last_words_after_start_of_turn_triggers(
            self):
        # E2：倒數護符謝幕曲晚於回合開始觸發。從者回合開始全場 +1，
        # 謝幕曲隨後才召喚士兵——士兵未被加攻（舊順序：先召喚、後加攻，
        # 士兵攻 3）。
        env = _env()
        buff = _card("加攻從者", atk=2, hp=5, branches=[{
            "trigger": "start_of_turn", "condition_type": "none",
            "actions": [{"action_type": "buff_all_ally",
                         "target": "all_my_followers",
                         "value": 1, "secondary_value": 0}]}])
        env.boards[0] = [Follower(buff, summon_sick=False)]
        amulet = _card("倒數護符", atk=0, hp=0, type="amulet", cost=1,
                       branches=[{
                           "trigger": "last_words",
                           "condition_type": "none",
                           "actions": [{
                               "action_type": "summon_follower",
                               "token_name": "勇烈的士兵", "value": 2,
                               "hp_value": 2, "keyword": "rush",
                               "secondary_value": 1, "side": "my"}]}])
        amulet["effects_v2"]["countdown"] = 1
        env.hands[0] = [amulet]
        self.assertTrue(env.step(0))
        _own_turn_start(env)
        soldiers = [f for f in env.boards[0]
                    if f.card_data["name"] == "勇烈的士兵"]
        self.assertEqual(len(soldiers), 1)
        self.assertEqual(soldiers[0].atk, 2)  # 未被加攻
        self.assertEqual(env.boards[0][0].atk, 3)  # 加攻從者自身 +1


class TestStep111DP2P3GreatWorld(unittest.TestCase):
    """P2／P3：10503210 大遊戲世界。"""

    def _world_env(self):
        env = _env()
        world = _real_card(10503210, "大遊戲世界", "amulet", 1, 0, 0)
        env.hands[0] = [world]
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 5)
        return env

    def test_event_other_amulet_card_played_fires(self):
        # P2：護符 event_other 分支可執行（舊 sim 永不觸發）。
        # 自己打出時不觸發（event_other 排除自身）。
        env = self._world_env()
        env.boards[0] = [Follower(_card("一費從者", atk=1, hp=1,
                                        cost=1), summon_sick=False)]
        env.hands[0] = [_card("一費出牌", atk=1, hp=1, cost=1)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 4)

    def test_great_world_counts_enemy_board(self):
        # P3：僅敵方場上有同費卡亦倒數 -1（官方 FAQ）。
        env = self._world_env()
        env.boards[1] = [Follower(_card("敵二費從者", atk=2, hp=2,
                                        cost=2), summon_sick=False)]
        env.hands[0] = [_card("二費出牌", atk=2, hp=2, cost=2)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 4)

    def test_great_world_excludes_played_card_itself(self):
        # P3：場上無其他同費卡時，出牌不倒數（排除被打出卡自計；
        # 舊 metric 從者自計，任何從者出牌皆恆成立）。
        env = self._world_env()
        env.hands[0] = [_card("一費出牌", atk=1, hp=1, cost=1)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 5)

    def test_great_world_excludes_played_amulet_itself(self):
        # P3：打出護符時，剛打出的護符自身不計入。
        env = self._world_env()
        env.hands[0] = [_card("一費護符", atk=0, hp=0, type="amulet",
                               cost=1)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 5)

    def test_great_world_override_uses_new_metric(self):
        # P3：覆寫檔改用新 metric；全庫 validator 0 錯誤。
        entry = _load_override(10503210)
        played = [b for b in entry["effects"]["branches"]
                  if b.get("trigger") == "card_played"][0]
        self.assertEqual(
            played["condition_metric"],
            "field_other_same_cost_as_context")
        self.assertTrue(validate_override_effects(
            entry["effects"], "10503210"))


class TestStep111DP4MultiTierEnhance(unittest.TestCase):
    """P4：10624110 多段爆能只發最高可付段。"""

    def test_enhance_multi_tier_only_highest_fires(self):
        # 9 PP：入場曲（必殺）＋疾走士兵、扣 8 費剩 1；
        # 舊 sim：三士兵（必殺＋吸血＋疾走）只扣 7 費剩 2。
        env = _env()
        env.cur_pp = [9, 10]
        env.hands[0] = [_real_card(10624110, "吸血士兵", "follower",
                                   6, 4, 5)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 1)
        kws = _soldier_keywords(env)
        self.assertEqual(len(kws), 2)
        self.assertTrue(any("bane" in k and "storm" not in k
                            for k in kws))
        self.assertTrue(any("storm" in k and "drain" not in k
                            for k in kws))
        self.assertFalse(any("drain" in k for k in kws))
        # 7 PP：入場曲（必殺）＋吸血士兵、扣 7 費剩 0。
        env = _env()
        env.cur_pp = [7, 10]
        env.hands[0] = [_real_card(10624110, "吸血士兵", "follower",
                                   6, 4, 5)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)
        kws = _soldier_keywords(env)
        self.assertEqual(len(kws), 2)
        self.assertTrue(any("drain" in k for k in kws))
        self.assertFalse(any("storm" in k for k in kws))

    def test_enhance_single_tier_unchanged(self):
        # 10622310 單段爆能行為不變：3 PP 打出，獲紋章（倒數 2＋2＝4）
        # 並召喚士兵 1，扣 3 費剩 0。
        env = _env()
        env.cur_pp = [3, 10]
        env.hands[0] = [_real_card(10622310, "威武行軍", "spell",
                                   1, 0, 0)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(env.emblems[0][0]["countdown"], 4)
        self.assertEqual(_soldier_names(env).count("勇烈的士兵"), 1)


class TestStep111DP5TransformedCost(unittest.TestCase):
    """P5：90073110 變身打出按 Ω 10 費計價。"""

    def _alpha(self):
        card = _card("破滅的創造物α", atk=3, hp=5, cost=5,
                     branches=_load_override(90073110)["effects"]
                     ["branches"])
        entry = _load_override(90073110)["effects"]
        card["effects_v2"]["fusion_target"] = entry["fusion_target"]
        card["effects_v2"]["fusion_target_names"] = list(
            entry["fusion_target_names"])
        return card

    def test_alpha_transform_costs_ten(self):
        # 10 PP、β＋γ 齊全：變身 Ω、扣 10 費剩 0；5～9 PP 時
        # mask 不可打出（舊 sim：扣 5 費剩 5，mask 5 PP 即允許）。
        env = _env()
        env.hands[0] = [self._alpha(),
                        _card("破滅的創造物β", atk=4, hp=4, cost=5),
                        _card("破滅的創造物γ", atk=5, hp=3, cost=5)]
        self.assertTrue(env.step(165 + 1))  # 融合 β
        self.assertTrue(env.step(165 + 1))  # 融合 γ -> 變身 Ω
        self.assertEqual(env.get_legal_mask()[0], 1)
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(env.boards[0][0].card_data["name"],
                         "卓絕的創造物Ω")
        for pp in (5, 7, 9):
            env = _env()
            env.cur_pp = [pp, 10]
            env.hands[0] = [self._alpha(),
                            _card("破滅的創造物β", atk=4, hp=4,
                                  cost=5),
                            _card("破滅的創造物γ", atk=5, hp=3,
                                  cost=5)]
            # 未融合 α 以 5 費可打出（玩家可選不融）
            self.assertEqual(env.get_legal_mask()[0], 1)

    def test_alpha_unfused_still_costs_five(self):
        env = _env()
        env.hands[0] = [self._alpha()]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 5)
        self.assertEqual(env.boards[0][0].card_data["name"],
                         "破滅的創造物α")

    def test_alpha_single_kind_no_transform_costs_five(self):
        env = _env()
        env.hands[0] = [self._alpha(),
                        _card("破滅的創造物β", atk=4, hp=4, cost=5)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 5)
        self.assertEqual(env.boards[0][0].card_data["name"],
                         "破滅的創造物α")


class TestStep111DP6CrestCap(unittest.TestCase):
    """P6：紋章最多 5 個、同名不重複獲得。"""

    def _crest_spell(self, token_name):
        return {"id": token_name, "name": token_name, "type": "spell",
                "cost": 1, "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": {"target_mode": "none", "keywords": [],
                               "branches": [{
                                   "trigger": "fanfare",
                                   "condition_type": "none",
                                   "actions": [{
                                       "action_type": "gain_emblem",
                                       "token_name": token_name,
                                       "emblem_countdown": -1,
                                       "emblem_branches": []}]}]}}

    def test_crest_cap_five_and_no_duplicate(self):
        env = _env()
        for i in range(6):
            env.hands[0] = [self._crest_spell("測試紋章%d" % (i + 1))]
            self.assertTrue(env.step(0))
        self.assertEqual(len(env.emblems[0]), 5)
        # 同名重複獲得不重複。
        env.hands[0] = [self._crest_spell("測試紋章1")]
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.emblems[0]), 5)
        names = [e["name"] for e in env.emblems[0]]
        self.assertEqual(len(set(names)), 5)


class TestStep111DHeuristicRemains(unittest.TestCase):
    """10664110 超進化目標仍為啟發式（[近似] 現況釘住，非修復；
    直選需擴張動作空間，見 REPORT_D.md #5）。"""

    def test_super_evolve_target_remains_heuristic(self):
        env = _env()
        # 己方便宜護符＋敵方 2 名 3 血從者：啟發式犧牲護符換全敵 3 傷。
        env.hands[0] = [_card("便宜護符", atk=0, hp=0, type="amulet",
                               cost=1)]
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.amulet_entities[0]), 1)
        kanti = _real_card(10664110, "崇高的憎惡‧坎蒂瑪", "follower",
                           5, 5, 5)
        env.boards[0] = [Follower(kanti, summon_sick=False)]
        env.boards[1] = [Follower(_card("敵從者甲", atk=2, hp=3),
                                   summon_sick=False),
                         Follower(_card("敵從者乙", atk=2, hp=3),
                                  summon_sick=False)]
        self.assertTrue(env.step(122))  # 超進化第 0 格從者
        self.assertEqual(env.boards[0][0].atk, 8)  # 超進化 +3/+3
        self.assertEqual(len(env.amulet_entities[0]), 0)  # 犧牲己方護符
        self.assertEqual(env.boards[1], [])  # 全敵 3 傷擊破兩者


if __name__ == "__main__":
    unittest.main()
