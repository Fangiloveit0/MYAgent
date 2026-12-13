# -*- coding: utf-8 -*-
"""Step99C: 隨機相關機制 (random keyword / random branch /
damaged filter / 到敵方回合結束為止的費用修正)。

測試在本環境不執行, 留待本機驗證。測試類別名稱一律
TestStep99C 開頭, 避免與其他組衝突。
"""
import copy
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
from manual_authoring import describe_effects  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


# --- Step 100 草稿: 10603110 徘徊黑暗的野獸 ---
# 入場曲: 使這張卡片由疾馳、必殺、威懾、吸血、光紋、障壁中
# 隨機獲得 3 個能力。
DRAFT_BEAST = {
    "target_mode": "none", "keywords": [],
    "branches": [{
        "trigger": "fanfare",
        "actions": [{
            "action_type": "gain_random_keywords", "value": 3,
            "keyword_pool": ["storm", "bane", "intimidate",
                             "drain", "light_rune", "barrier"],
            "target": "self"}]}]}

# --- Step 100 草稿: 10604110 畏怖的象徵‧奧美加歐特普 ---
# 入場曲: 由下列能力中隨機發動 2 個能力。(1)隨機破壞 1 張
# 敵方戰場上的從者卡。(2)給予敵方的主戰者 2 點傷害。
# (3)回復自己的 PP 2 點。(4)使這張卡片 +4/+4。使這張卡片的
# 入場曲發動。超進化時: 發動與入場曲相同的能力。
_OMEGA_ACTIONS = [
    [{"action_type": "destroy_follower",
      "target": "random_opp_follower"}],
    [{"action_type": "dmg_face", "value": 2}],
    [{"action_type": "restore_pp", "value": 2}],
    [{"action_type": "buff_self", "value": 4, "secondary_value": 4},
     {"action_type": "trigger_fanfare"}],
]


def _omega_branches(trigger):
    return [{"trigger": trigger, "random_group": 1, "random_pick": 2,
             "actions": copy.deepcopy(acts)}
            for acts in _OMEGA_ACTIONS]


DRAFT_OMEGA = {
    "target_mode": "none", "keywords": [],
    "branches": _omega_branches("fanfare")
    + _omega_branches("super_evolve")}

# --- Step 100 草稿: 90044310 銀冰吐息 ---
# 指定 1 個模式並發動該能力。(1)破壞敵方戰場上已受到
# 傷害的全部從者卡。(2)到敵方的回合結束為止, 使敵方手牌中
# 全部的卡片消費 +1。
DRAFT_SILVER_BREATH = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "choose_group": 1,
         "actions": [{"action_type": "destroy_follower",
                      "target": "all_opp_followers",
                      "filter_damaged": True}]},
        {"trigger": "fanfare", "choose_group": 1,
         "actions": [{"action_type": "cost_increase_hand",
                      "value": 1, "target": "opp_leader",
                      "duration": "until_opp_end_of_turn"}]}]}

# 旗標型關鍵字 -> Follower 屬性 (計數授予個數用; storm/rush
# 無獨立 bool 屬性, 以 temp_keywords 探針另測)
_FLAG_ATTRS = {
    "ward": "ward", "bane": "bane", "drain": "drain",
    "ambush": "ambush", "intimidate": "intimidate",
    "barrier": "barrier", "light_rune": "light_rune",
    "double_attack": "double_attack",
}


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env(seed=99):
    env = SVHeadlessEnv([], [], seed=seed)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _granted_flags(follower):
    return {kw for kw, attr in _FLAG_ATTRS.items()
            if getattr(follower, attr, False)}


def _omega_effect_count(env, follower):
    """10604110 四效果各發生與否的計數 (無 trigger_fanfare
    的純分支版專用): 破壞 / 打臉 2 / 回 PP 2 / +4/+4。"""
    count = 0
    if not env.boards[1]:
        count += 1  # (1) 敵從者被破壞
    if env.hp[1] == 18:
        count += 1  # (2) 敵主戰者 -2
    if env.cur_pp[0] == 7:
        count += 1  # (3) 回 PP 2 (初值 5)
    if (follower.atk, follower.hp) == (8, 8):
        count += 1  # (4) +4/+4 (初值 4/4)
    return count


def _plain_omega_branches(trigger):
    """去掉 trigger_fanfare 的 10604110 分支 (計數測試用,
    避免遞迴巢狀效果混入計數)。"""
    branches = _omega_branches(trigger)
    for br in branches:
        br["actions"] = [a for a in br["actions"]
                         if a["action_type"] != "trigger_fanfare"]
    return branches


class TestStep99CValidator(unittest.TestCase):
    def test_three_drafts_validate(self):
        for label, draft in (
                ("10603110", DRAFT_BEAST),
                ("10604110", DRAFT_OMEGA),
                ("90044310", DRAFT_SILVER_BREATH)):
            self.assertTrue(validate_override_effects(draft, label))

    def test_validator_rejects_bad_pool_keyword(self):
        bad = copy.deepcopy(DRAFT_BEAST)
        bad["branches"][0]["actions"][0]["keyword_pool"] = [
            "storm", "not_a_keyword"]
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "10603110-bad-pool")

    def test_validator_rejects_negative_random_pick(self):
        bad = copy.deepcopy(DRAFT_OMEGA)
        bad["branches"][0]["random_pick"] = -1
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "10604110-bad-pick")

    def test_validator_rejects_non_bool_filter_damaged(self):
        bad = copy.deepcopy(DRAFT_SILVER_BREATH)
        bad["branches"][0]["actions"][0]["filter_damaged"] = "yes"
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "90044310-bad-filter")


class TestStep99CRandomKeywords(unittest.TestCase):
    def test_grants_exactly_three_flag_keywords(self):
        env = _env(seed=99)
        beast = Follower(_card("徘徊黑暗的野獸", atk=3, hp=3),
                         summon_sick=False)
        env.boards[0] = [beast]
        card = _card("徘徊黑暗的野獸", atk=3, hp=3, cost=6,
                     branches=[{
                         "trigger": "fanfare",
                         "actions": [{
                             "action_type": "gain_random_keywords",
                             "value": 3,
                             "keyword_pool": ["ward", "bane", "drain",
                                              "ambush", "intimidate",
                                              "barrier"],
                             "target": "self"}]}])
        env.execute_compiled_branches(
            card, "fanfare", owner=0, self_follower=beast)
        self.assertEqual(len(_granted_flags(beast)), 3)

    def test_full_pool_deterministic_same_seed(self):
        # duration=until_end_of_turn 時 temp_keywords 記錄授予
        # 集合 (含 storm/rush 亦可觀測); 同 seed 兩環境同結果
        picked_sets = []
        for _ in range(2):
            env = _env(seed=99)
            beast = Follower(_card("徘徊黑暗的野獸", atk=3, hp=3),
                             summon_sick=False)
            env.boards[0] = [beast]
            card = _card("徘徊黑暗的野獸", atk=3, hp=3, cost=6,
                         branches=[{
                             "trigger": "fanfare",
                             "actions": [{
                                 "action_type": "gain_random_keywords",
                                 "value": 3,
                                 "keyword_pool": ["storm", "bane",
                                                  "intimidate", "drain",
                                                  "light_rune", "barrier"],
                                 "target": "self",
                                 "duration": "until_end_of_turn"}]}])
            env.execute_compiled_branches(
                card, "fanfare", owner=0, self_follower=beast)
            picked_sets.append(sorted(set(beast.temp_keywords)))
        self.assertEqual(len(picked_sets[0]), 3)
        self.assertTrue(set(picked_sets[0]) <= {
            "storm", "bane", "intimidate", "drain",
            "light_rune", "barrier"})
        self.assertEqual(picked_sets[0], picked_sets[1])

    def test_pool_smaller_than_value_grants_all(self):
        env = _env(seed=99)
        beast = Follower(_card("野獸", atk=3, hp=3), summon_sick=False)
        env.boards[0] = [beast]
        card = _card("野獸", atk=3, hp=3, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "gain_random_keywords",
                         "value": 3, "keyword_pool": ["ward", "bane"],
                         "target": "self"}]}])
        env.execute_compiled_branches(
            card, "fanfare", owner=0, self_follower=beast)
        self.assertEqual(_granted_flags(beast), {"ward", "bane"})

    def test_empty_pool_grants_nothing_no_error(self):
        env = _env(seed=99)
        beast = Follower(_card("野獸", atk=3, hp=3), summon_sick=False)
        env.boards[0] = [beast]
        card = _card("野獸", atk=3, hp=3, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "gain_random_keywords",
                         "value": 3, "keyword_pool": [],
                         "target": "self"}]}])
        env.execute_compiled_branches(
            card, "fanfare", owner=0, self_follower=beast)
        self.assertEqual(_granted_flags(beast), set())


class TestStep99CRandomBranch(unittest.TestCase):
    def _setup_omega(self, seed):
        env = _env(seed=seed)
        env.cur_pp = [5, 10]
        omega = Follower(_card("畏怖的象徵", atk=4, hp=4),
                         summon_sick=False)
        foe = Follower(_card("敵從者", atk=2, hp=2), summon_sick=False)
        env.boards[0] = [omega]
        env.boards[1] = [foe]
        card = _card("畏怖的象徵", atk=4, hp=4, cost=9,
                     branches=_plain_omega_branches("fanfare"))
        return env, omega, card

    def test_fanfare_picks_exactly_two(self):
        for seed in (1, 2, 3, 5, 7):
            env, omega, card = self._setup_omega(seed)
            n = env.execute_compiled_branches(
                card, "fanfare", owner=0, self_follower=omega)
            self.assertEqual(n, 2, f"seed={seed}")
            self.assertEqual(_omega_effect_count(env, omega), 2,
                             f"seed={seed}")

    def test_pick_larger_than_candidates_executes_all(self):
        env, omega, card = self._setup_omega(seed=1)
        for br in card["effects_v2"]["branches"]:
            br["random_pick"] = 9
        n = env.execute_compiled_branches(
            card, "fanfare", owner=0, self_follower=omega)
        self.assertEqual(n, 4)
        self.assertEqual(_omega_effect_count(env, omega), 4)

    def test_super_evolve_repicks_two(self):
        # 超進化時獨立重抽, 與入場曲抽選無關
        env, omega, card = self._setup_omega(seed=3)
        card["effects_v2"]["branches"] = \
            _plain_omega_branches("super_evolve")
        n = env.execute_compiled_branches(
            card, "super_evolve", owner=0, self_follower=omega)
        self.assertEqual(n, 2)
        self.assertEqual(_omega_effect_count(env, omega), 2)

    def test_trigger_fanfare_recursion_bounded_by_depth(self):
        # random_pick=4 全取: 每層皆執行分支(4)再觸發入場曲,
        # 深度上限 8 擋下無限遞迴。外層深度 0 起算: 頂層 +
        # 巢狀 8 層共 9 次 +4/+4、9 次打臉 2。
        env = _env(seed=1)
        omega = Follower(_card("畏怖的象徵", atk=4, hp=4),
                         summon_sick=False)
        foe = Follower(_card("敵從者", atk=2, hp=2), summon_sick=False)
        env.boards[0] = [omega]
        env.boards[1] = [foe]
        card = _card("畏怖的象徵", atk=4, hp=4, cost=9,
                     branches=_omega_branches("fanfare"))
        for br in card["effects_v2"]["branches"]:
            br["random_pick"] = 4
        env.execute_compiled_branches(
            card, "fanfare", owner=0, self_follower=omega)
        self.assertEqual((omega.atk, omega.hp), (40, 40))
        self.assertEqual(env.hp[1], 2)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env._trigger_depth, 0)


class TestStep99CDamagedFilter(unittest.TestCase):
    def _setup_boards(self):
        env = _env(seed=99)
        healthy = Follower(_card("健康從者", atk=3, hp=3),
                           summon_sick=False)
        damaged = Follower(_card("受傷從者", atk=3, hp=3),
                           summon_sick=False)
        damaged.hp = 2  # 已受到傷害 (hp < max_hp)
        env.boards[1] = [healthy, damaged]
        return env, healthy, damaged

    def test_destroys_only_damaged(self):
        env, healthy, damaged = self._setup_boards()
        spell = _card("銀冰吐息", cost=3, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "destroy_follower",
                         "target": "all_opp_followers",
                         "filter_damaged": True}]}])
        spell["type"] = "spell"
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        self.assertEqual(env.boards[1], [healthy])
        self.assertEqual(healthy.hp, 3)

    def test_no_damaged_target_destroys_nothing(self):
        env = _env(seed=99)
        healthy = Follower(_card("健康從者", atk=3, hp=3),
                           summon_sick=False)
        env.boards[1] = [healthy]
        spell = _card("銀冰吐息", cost=3, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "destroy_follower",
                         "target": "all_opp_followers",
                         "filter_damaged": True}]}])
        spell["type"] = "spell"
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        self.assertEqual(env.boards[1], [healthy])


class TestStep99CSilverBreath(unittest.TestCase):
    def test_choose_one_executes_exactly_one_mode(self):
        env = _env(seed=99)
        damaged = Follower(_card("受傷從者", atk=3, hp=3),
                           summon_sick=False)
        damaged.hp = 1
        env.boards[1] = [damaged]
        env.hands[1] = [_card("敵手牌", atk=2, hp=2, cost=3)]
        spell = _card("銀冰吐息", cost=3,
                      branches=copy.deepcopy(
                          DRAFT_SILVER_BREATH["branches"]))
        spell["type"] = "spell"
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        destroyed = not env.boards[1]
        raised = env._effective_cost(env.hands[1][0]) == 4
        # choose_group 擇優只執行一個模式
        self.assertTrue(destroyed ^ raised)

    def test_cost_increase_last_until_opp_end_of_turn(self):
        env = _env(seed=99)
        env.hands[1] = [_card("敵手牌", atk=2, hp=2, cost=3)]
        spell = _card("銀冰吐息", cost=3, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "cost_increase_hand",
                         "value": 1, "target": "opp_leader",
                         "duration": "until_opp_end_of_turn"}]}])
        spell["type"] = "spell"
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        self.assertEqual(env._effective_cost(env.hands[1][0]), 4)
        env.step(158)  # 我方回合結束: 效果須保留
        self.assertEqual(env._effective_cost(env.hands[1][0]), 4)
        env.step(158)  # 敵方回合結束: 效果到期
        self.assertEqual(env._effective_cost(env.hands[1][0]), 3)

    def test_until_end_of_turn_expires_at_caster_turn_end(self):
        # 對照: 舊 until_end_of_turn 在施放者回合結束即到期
        env = _env(seed=99)
        env.hands[1] = [_card("敵手牌", atk=2, hp=2, cost=3)]
        spell = _card("銀冰吐息", cost=3, branches=[{
            "trigger": "fanfare",
            "actions": [{"action_type": "cost_increase_hand",
                         "value": 1, "target": "opp_leader",
                         "duration": "until_end_of_turn"}]}])
        spell["type"] = "spell"
        env.execute_compiled_branches(spell, "fanfare", owner=0)
        self.assertEqual(env._effective_cost(env.hands[1][0]), 4)
        env.step(158)  # 我方回合結束: 到期
        self.assertEqual(env._effective_cost(env.hands[1][0]), 3)


class TestStep99CManualAuthoring(unittest.TestCase):
    def test_readback_shows_pool_and_random_group(self):
        lines = describe_effects(DRAFT_BEAST)
        text = "\n".join(lines)
        self.assertIn("光紋", text)
        lines = describe_effects(DRAFT_OMEGA)
        text = "\n".join(lines)
        self.assertIn("隨機群組1", text)
        lines = describe_effects(DRAFT_SILVER_BREATH)
        text = "\n".join(lines)
        self.assertIn("只取已受傷", text)


if __name__ == "__main__":
    unittest.main()
