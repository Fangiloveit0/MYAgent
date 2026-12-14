# -*- coding: utf-8 -*-
"""Step164：複製（copy_follower）新實例狀態稽核。

複製體是新進場實例（Step71 已重置 entered_recorded），但舊版
clone() 連 attacks_used/attacked_this_turn 一併繼承：雙重攻擊
疾馳原體攻擊 2 次後被複製，複製體 attacks_used=2 只剩 1 次
攻擊。且複製體攻擊權只看卡面 keywords，授予的突進/疾馳
（temp_keywords）與進化形態關鍵字（evo_keywords）不跟隨，
複製體進場當回合不可攻擊（原體明明有突進/疾馳）。

修：copy_follower 重置 attacks_used/attacked_this_turn；攻擊權
判定納入 temp_keywords/temp_keywords_opp_end 與已進化者的
evo_keywords；原體本回合進場且 can_face（常駐授予疾馳）亦
視為疾馳。env clone（MCTS）路徑不動，仍完整複製狀態。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def _env(card, sick=False):
    env = SVHeadlessEnv([], [], seed=164)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 8
    f = Follower(card, summon_sick=sick)
    env.boards[0].append(f)
    return env, f


def _copy(env):
    card = {"name": "複製", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [
                {"trigger": "fanfare", "condition_type": "none",
                 "actions": [{"action_type": "copy_follower",
                              "target": "chosen_my_follower",
                              "value": 1}]}]}}
    env.execute_compiled_branches(card, trigger="fanfare", owner=0,
                                  chosen_my=0)
    return env.boards[0][-1]


class Step164Test(unittest.TestCase):
    def test_clone_resets_attack_budget(self):
        card = {"name": "雙擊疾馳", "type": "follower", "cost": 5,
                "atk": 3, "hp": 3, "keywords": ["storm"],
                "effects_v2": {"keywords": ["storm"],
                               "attack_count": 2, "branches": []}}
        env, f = _env(card)
        f.attacks_used = 2; f.attacked_this_turn = True
        f.can_attack = False
        clone = _copy(env)
        self.assertEqual(clone.attacks_used, 0)
        self.assertFalse(clone.attacked_this_turn)
        # 複製體（場上第 2 格）可打臉兩次：127+6+0
        env.step(133)
        self.assertEqual(env.hp[1], 17)
        self.assertTrue(clone.can_attack)
        env.step(133)
        self.assertEqual(env.hp[1], 14)
        self.assertFalse(clone.can_attack)

    def test_clone_inherits_granted_rush(self):
        card = {"name": "被授予突進", "type": "follower", "cost": 3,
                "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": {"branches": []}}
        env, f = _env(card, sick=True)
        f.apply_keyword("rush", duration="until_end_of_turn")
        clone = _copy(env)
        self.assertTrue(clone.can_attack)
        self.assertFalse(clone.can_face)

    def test_clone_inherits_granted_storm(self):
        card = {"name": "被授予疾馳", "type": "follower", "cost": 3,
                "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": {"branches": []}}
        env, f = _env(card, sick=True)
        f.apply_keyword("storm")  # 常駐授予不進 temp 清單
        clone = _copy(env)
        self.assertTrue(clone.can_attack)
        self.assertTrue(clone.can_face)

    def test_clone_inherits_evo_storm(self):
        card = {"name": "進化疾馳", "type": "follower", "cost": 3,
                "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": {"evo_keywords": ["storm"],
                               "branches": []}}
        env, f = _env(card, sick=True)
        f.evolved = True
        env._apply_evo_form(f)
        clone = _copy(env)
        self.assertTrue(clone.evolved)
        self.assertTrue(clone.can_attack)
        self.assertTrue(clone.can_face)

    def test_plain_clone_still_summon_sick(self):
        card = {"name": "白板", "type": "follower", "cost": 3,
                "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": {"branches": []}}
        env, f = _env(card)
        clone = _copy(env)
        self.assertFalse(clone.can_attack)
        self.assertFalse(clone.can_face)

    def test_env_clone_preserves_attack_state(self):
        # MCTS env clone 不受影響：仍完整複製 attacks_used
        card = {"name": "雙擊", "type": "follower", "cost": 5,
                "atk": 3, "hp": 3, "keywords": ["storm"],
                "effects_v2": {"keywords": ["storm"],
                               "attack_count": 2, "branches": []}}
        env, f = _env(card)
        f.attacks_used = 1; f.attacked_this_turn = True
        env2 = env.clone()
        self.assertEqual(env2.boards[0][0].attacks_used, 1)
        self.assertTrue(env2.boards[0][0].attacked_this_turn)


if __name__ == "__main__":
    unittest.main()
