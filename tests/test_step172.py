# -*- coding: utf-8 -*-
"""Step172：複製自己召喚滿場溢出消失（先入場保留、後入場消失）。

表裡偵探入場曲複製自己：場上已有 4 張＋偵探＝5 滿場時，
複製體直接消失（官方「場に出す」：生成卡超出上限不進場、
墓地不增），不觸發進場/謝幕曲、不計連携；後續
just_summoned 授予不誤作用於舊召喚體，自身授予照常。
有空位時複製體正常入場。回放標示「滿場消失」。
"""
import json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import sandbox_replay as sr  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

_OV = json.load(open(os.path.join(
    ROOT, "sv_ai_v2", "effect_overrides.json"),
    encoding="utf-8"))["overrides"]
DETECTIVE_FX = [e["effects"] for e in _OV
                if "表裡偵探‧諾萊芬" in e["names"]][0]


def _env(n_others):
    env = SVHeadlessEnv([], [], seed=172)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    for i in range(n_others):
        env.boards[0].append(Follower(
            {"name": f"既有{i}", "type": 1, "cost": 1, "atk": 1,
             "hp": 1, "keywords": []}, summon_sick=False))
    return env


def _detective(env, atk=5, hp=6):
    card = {"name": "表裡偵探‧諾萊芬", "type": 1, "cost": 4,
            "atk": atk, "hp": hp, "keywords": ["rush"],
            "effects_v2": DETECTIVE_FX}
    f = Follower(card, summon_sick=True)
    env.boards[0].append(f)
    return card, f


class TestCopyOverflowVanish(unittest.TestCase):
    def test_full_board_copy_vanishes_first_stays(self):
        env = _env(4)               # 已有 4 張
        card, f = _detective(env)   # 偵探入場＝第 5 張滿場
        rally_before = env.rally_count[0]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=f)
        names = [x.name for x in env.boards[0]]
        self.assertEqual(len(names), 5)
        self.assertEqual(names.count("表裡偵探‧諾萊芬"), 1)
        # 先入場保留、後入場消失：無墓地/已破壞/連携增加
        self.assertEqual(env.graveyard, [0, 0])
        self.assertEqual(env.destroyed_followers, [[], []])
        self.assertEqual(env.rally_count[0], rally_before)
        self.assertIn({"player": 0, "name": "表裡偵探‧諾萊芬",
                       "via": "複製召喚"}, env._vanished_log)
        # atk<hp 分支：自身吸血照常，just_summoned 無對象不誤授
        self.assertTrue(f.drain)
        self.assertFalse(any(x.bane for x in env.boards[0]))

    def test_open_slot_copy_enters(self):
        env = _env(3)               # 3＋偵探＝4，有空位
        card, f = _detective(env, atk=7, hp=5)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=f)
        copies = [x for x in env.boards[0]
                  if x.name == "表裡偵探‧諾萊芬"]
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual(len(copies), 2)
        clone = [x for x in copies if x is not f][0]
        self.assertTrue(clone.ward)     # atk>hp：複製體守護
        self.assertTrue(f.can_face)     # 自身疾馳
        self.assertEqual(env._vanished_log, [])

    def test_replay_marks_overflow_vanish(self):
        def player():
            return {"hp": 20, "cur_pp": 5, "max_pp": 5, "ep": 2,
                    "sep": 2, "hand": [], "hand_count": 0,
                    "board": [], "amulets": [], "deck_count": 30,
                    "graveyard": 0, "combo": 0, "earth_sigils": 0,
                    "evidence": 0, "rally": 0, "fusion": 0}
        snap = {"turn": 5, "active": 0, "done": False,
                "winner": -1, "players": [player(), player()]}
        replay = {"player_names": ["我方", "對手"],
                  "a_is_first": True, "initial": snap,
                  "steps": [{"actor": 0, "actor_name": "我方",
                             "action": 158, "label": "打出偵探",
                             "turn": 5, "snapshot": snap,
                             "vanished": [{
                                 "player": 0,
                                 "name": "表裡偵探‧諾萊芬",
                                 "via": "複製召喚"}]}],
                  "turns": 5, "winner_name": "我方"}
        self.assertIn("滿場消失：表裡偵探‧諾萊芬（複製召喚，後入場）",
                      sr.format_replay_step(replay, 0))
        banners = [fr["banner"]
                   for fr in sr.animation_frames(replay, 0)]
        self.assertTrue(any("滿場消失" in b for b in banners),
                        banners)


if __name__ == "__main__":
    unittest.main()
