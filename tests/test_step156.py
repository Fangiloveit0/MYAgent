# -*- coding: utf-8 -*-
"""Step156：同一隨機目標＋離場消失＋召喚複本 token effects。
- 長居守墓人 11052110：+2/+2 與突進同一張隨機死者從者
  （same_target_as_previous 沿用前一隨機選取）。
- 怨靈 90051130：vanish_on_leave——血量歸0消失（Step189：返回手牌照常回手）
  （不進墓地、不入亡者召還池）；沉默後恢復進墓地；
  被召喚的怨靈複本帶 effects_v2（回合結束消失）。
- token 複本補 effects：魅力飛怪（謝幕曲土之印+2）、
  迷人的傑作（謝幕曲土之秘術2打臉3）、解析的創造物
  （進場抽1）、心契的犬伴（進化條件召喚探鼠）。
解除 7 筆 [近似]（28→21）。"""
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
    env = SVHeadlessEnv([], [], seed=156)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _f(name, atk, hp, cost=2, tribes=None):
    return Follower({"name": name, "type": "follower",
                     "cost": cost, "atk": atk, "hp": hp,
                     "keywords": [], "tribes": tribes or []},
                    summon_sick=False)


def _card(name, atk, hp, cost=2):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": _effects(name)["effects"]}


class Step156Test(unittest.TestCase):
    def test_same_random_target_buff_and_rush(self):
        for seed in range(20):
            env = _env(); env.rng.seed(seed)
            card = _card("長居守墓人", 3, 4, cost=5)
            me = Follower(card, summon_sick=False)
            dead = [Follower(
                        {"name": n, "type": "follower", "cost": 2,
                         "atk": 1, "hp": 1, "keywords": [],
                         "tribes": [6]}, summon_sick=True)
                    for n in ("死者甲", "死者乙", "死者丙")]
            env.boards[0] = [me] + dead
            env.execute_compiled_branches(
                card, trigger="ally_card_vanished", owner=0,
                self_follower=me,
                context_follower=_f("消失者", 1, 1))
            buffed = [f for f in dead if f.atk == 3]
            self.assertEqual(len(buffed), 1, seed)
            self.assertEqual(buffed[0].hp, 3, seed)
            # 突進授予同一張：summon_sick 者僅被授予突進者
            # can_attack（且 can_face 仍 False，非疾馳）
            rushed = [f for f in dead if f.can_attack]
            self.assertEqual(rushed, buffed, seed)
            self.assertFalse(buffed[0].can_face, seed)

    def test_ghost_destroyed_vanishes(self):
        env = _env()
        card = _card("怨靈", 1, 1, cost=1)
        ghost = Follower(card, summon_sick=False)
        self.assertTrue(ghost.vanish_on_leave)
        env.boards[0] = [ghost]
        ghost.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.destroyed_followers[0], [])

    def test_ghost_silenced_goes_to_graveyard(self):
        env = _env()
        card = _card("怨靈", 1, 1, cost=1)
        ghost = Follower(card, summon_sick=False)
        ghost.silence()
        self.assertFalse(ghost.vanish_on_leave)
        env.boards[0] = [ghost]
        ghost.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.graveyard[0], 1)

    def test_ghost_bounce_returns_to_hand(self):
        env = _env()
        card = _card("怨靈", 1, 1, cost=1)
        ghost = Follower(card, summon_sick=False)
        env.boards[0] = [ghost]
        spell = {"name": "回手", "type": "spell", "cost": 1,
                 "effects_v2": {"branches": [{
                     "trigger": "fanfare",
                     "condition_type": "none",
                     "actions": [{
                         "action_type": "bounce_follower",
                         "target": "chosen_my_follower"}]}]}}
        env.execute_compiled_branches(
            spell, trigger="fanfare", owner=0, t_idx=8)
        self.assertEqual(env.boards[0], [])
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["怨靈"])
        self.assertEqual(env.graveyard[0], 0)

    def test_summoned_ghost_has_effects(self):
        env = _env()
        tpl = env._token_template(
            {"token_name": "怨靈", "value": 1, "hp_value": 1},
            1, "", "怨靈")
        ghost = Follower(tpl, summon_sick=True)
        self.assertTrue(ghost.vanish_on_leave)
        env.boards[0] = [ghost]
        env.execute_compiled_branches(
            tpl, trigger="end_of_turn", owner=0,
            self_follower=ghost)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.graveyard[0], 0)

    def test_token_copy_effects(self):
        # 魅力飛怪複本謝幕曲土之印+2
        env = _env()
        tpl = env._token_template(
            {"token_name": "魅力飛怪", "value": 4, "hp_value": 2},
            4, "rush", "魅力飛怪")
        f = Follower(tpl, summon_sick=True)
        env.boards[0] = [f]; f.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.earth_sigils[0], 2)
        # 迷人的傑作複本謝幕曲（土之印>=2）打臉3
        env = _env()
        env.earth_sigils = [2, 0]
        tpl = env._token_template(
            {"token_name": "迷人的傑作", "value": 4,
             "hp_value": 8}, 4, "ward", "迷人的傑作")
        f = Follower(tpl, summon_sick=True)
        env.boards[0] = [f]; f.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.hp[1], 17)
        # 解析的創造物被召喚進場抽1
        env = _env()
        env.decks[0] = [{"name": "牌", "type": "follower",
                         "cost": 1, "atk": 1, "hp": 1}]
        card = _card("野性的播報員", 2, 2, cost=3)
        me = Follower(card, summon_sick=True)
        env.boards[0] = [me]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        names = [f.name for f in env.boards[0]]
        self.assertIn("解析的創造物", names)
        self.assertEqual(len(env.hands[0]), 1)
        # 心契的犬伴複本進化（場上其他1費>=2）召喚探鼠
        env = _env()
        tpl = env._token_template(
            {"token_name": "心契的犬伴", "value": 2,
             "hp_value": 3}, 2, "storm", "心契的犬伴")
        dog = Follower(tpl, summon_sick=False)
        env.boards[0] = [dog, _f("一費甲", 1, 1, cost=1),
                         _f("一費乙", 1, 1, cost=1)]
        env.execute_compiled_branches(
            tpl, trigger="evolve", owner=0, self_follower=dog)
        names = [f.name for f in env.boards[0]]
        self.assertIn("好奇的探鼠", names)

    def test_approx_count_21(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        n = sum("[近似]" in e["reading_notes"] for e in ov)
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清3筆；原 Step157 再清3筆；原 Step156 再清 7 筆


if __name__ == "__main__":
    unittest.main()
