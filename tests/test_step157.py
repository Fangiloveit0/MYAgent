# -*- coding: utf-8 -*-
"""Step157：攻防比較 metric＋召喚複本 token effects。
- 表裏偵探 11024110：self_atk_minus_hp 取代 self_atk<7/>=7
  近似；攻<防複製體必殺/自身吸血、攻>防複製體守護/自身
  疾馳、攻=防皆不觸發（舊寫法攻=防且攻>=7 誤觸）。
- 天命子彈‧峇妮＆峇儂複本帶進化分支（加亡命者的槍擊）。
- 狂樂的襲擊者複本帶攻擊時條件+1/+0。
解除 3 筆 [近似]（21→18）。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

_OV = None


def _effects(name):
    global _OV
    if _OV is None:
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            _OV = json.load(fh)["overrides"]
    hit = [e for e in _OV if name in e["names"]]
    assert len(hit) == 1, name
    return hit[0]


def _env():
    env = SVHeadlessEnv([], [], seed=157)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _card(name, atk, hp, cost=2):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": _effects(name)["effects"]}


class Step157Test(unittest.TestCase):
    def _detective(self, atk, hp):
        env = _env()
        card = _card("表裡偵探‧諾萊芬", atk, hp, cost=6)
        me = Follower(card, summon_sick=True)
        me.atk, me.hp = atk, hp
        env.boards[0] = [me]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        copies = [f for f in env.boards[0] if f is not me]
        self.assertEqual(len(copies), 1)
        return me, copies[0]

    def test_atk_lt_hp(self):
        me, copy = self._detective(5, 6)
        self.assertTrue(copy.bane)
        self.assertTrue(me.drain)
        self.assertFalse(copy.ward)

    def test_atk_gt_hp_after_many_swaps(self):
        # 多次互換後攻防皆高：舊 self_atk>=7 亦觸發，
        # 但攻<防的高攻情境舊寫法會誤判為攻>防。
        me, copy = self._detective(9, 10)
        self.assertTrue(copy.bane)
        self.assertTrue(me.drain)
        me, copy = self._detective(10, 9)
        self.assertTrue(copy.ward)
        self.assertTrue(me.can_face)  # 疾馳授予=可打臉

    def test_atk_eq_hp_neither(self):
        me, copy = self._detective(7, 7)
        self.assertFalse(copy.bane)
        self.assertFalse(copy.ward)
        self.assertFalse(me.drain)

    def test_bunny_copy_evolve_adds_shot(self):
        env = _env()
        tpl = env._token_template(
            {"token_name": "天命子彈‧峇妮＆峇儂", "value": 4,
             "hp_value": 4}, 4, "rush", "天命子彈‧峇妮＆峇儂")
        f = Follower(tpl, summon_sick=False)
        env.boards[0] = [f]
        env.execute_compiled_branches(
            tpl, trigger="evolve", owner=0, self_follower=f)
        names = [c.get("name") for c in env.hands[0]]
        self.assertIn("亡命者的槍擊", names)

    def test_raider_copy_strike_buff(self):
        env = _env()
        tpl = env._token_template(
            {"token_name": "狂樂的襲擊者", "value": 1,
             "hp_value": 2}, 1, "storm", "狂樂的襲擊者")
        f = Follower(tpl, summon_sick=False)
        env.boards[0] = [f]
        # 上個自己回合未攻擊主戰者：不增益
        env.prev_attacked_leader = [False, False]
        env.execute_compiled_branches(
            tpl, trigger="strike", owner=0, self_follower=f)
        self.assertEqual(f.atk, 1)
        env.prev_attacked_leader = [True, False]
        env.execute_compiled_branches(
            tpl, trigger="strike", owner=0, self_follower=f)
        self.assertEqual(f.atk, 2)

    def test_approx_count_18(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        n = sum("[近似]" in e["reading_notes"] for e in ov)
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清 3 筆；原 Step157 再清 3 筆


if __name__ == "__main__":
    unittest.main()
