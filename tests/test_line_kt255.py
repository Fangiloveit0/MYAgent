# -*- coding: utf-8 -*-
"""線KT255：幽冥中尉謝幕曲未觸發（Nai 回放 61-64 步）。

根因：謝幕曲召喚體失去謝幕曲（card_data 分支剝除），其
死亡入已破壞池後亡者召還拉回仍無謝幕曲、身材 1/1，戰鬥
死亡不召喚（62 步）；原卡死亡則正常召喚（64 步 2/1、
墓地+2、連携+1）。修：已破壞身分還原印刷 effects/keywords
（入池/亡者召還/已破壞池召喚/同名召喚）。
同型：天陽使徒/庫倫特司/腐臭殭屍/幽冥中尉（remove_last_words
召喚自己）。附帶：回放障壁/沉默標籤、信仰標籤不換行、
彈窗底部訊息精簡不裁切。
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from effect_overrides import apply_override, find_override_by_name  # noqa: E402
import sandbox_replay as sr  # noqa: E402


def _card(name, cid, cost, atk, hp):
    base = {"card_id": cid, "name": name, "type": "follower",
            "cost": cost, "atk": atk, "hp": hp, "keywords": []}
    entry = find_override_by_name(name)
    if entry:
        base["effects_v2"] = apply_override({}, entry)
        base["keywords"] = base["effects_v2"].get("keywords") or []
    return base


def _env():
    e = SVHeadlessEnv([], [], seed=255)
    e.hands, e.decks, e.boards = [[], []], [[], []], [[], []]
    e.active, e.turn = 0, 8
    e.cur_pp, e.max_pp = [8, 8], [8, 8]
    return e


def _attacker(atk=9):
    f = Follower({"card_id": 1, "name": "攻", "type": "follower",
                  "cost": 5, "atk": atk, "hp": 9, "keywords": [],
                  "effects_v2": {"branches": [], "keywords": []}})
    f.can_attack = True
    f.can_face = True
    return f


def _kill_first(env):
    env.boards[0] = [_attacker()]
    env.active = 0
    assert env.step(127 + 1)


def _reanimate(env, cost, side=1):
    env.active = side
    env.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "reanimate",
                         "value": cost,
                         "secondary_value": 1}]}]}},
        trigger="fanfare", owner=side)


class TestGhostLastWordsCycle(unittest.TestCase):
    def test_reanimated_ghost_last_words_triggers(self):
        e = _env()
        e.boards = [[_attacker()],
                    [Follower(_card("幽冥中尉", 10951120, 2, 1, 1))]]
        _kill_first(e)  # 原卡死 -> 召喚 2/1（失去謝幕曲）
        self.assertEqual([(f.name, f.atk) for f in e.boards[1]],
                         [("幽冥中尉", 2)])
        _kill_first(e)  # 召喚體死 -> 不再召喚
        self.assertEqual(e.boards[1], [])
        # 已破壞池身分還原印刷謝幕曲
        for c in e.destroyed_followers[1]:
            triggers = [b.get("trigger") for b in
                        c["effects_v2"]["branches"]]
            self.assertIn("last_words", triggers)
        _reanimate(e, 2)
        self.assertEqual([(f.name, f.atk, f.hp) for f in e.boards[1]],
                         [("幽冥中尉", 1, 1)])
        _kill_first(e)  # 拉回者戰鬥死亡 -> 謝幕曲召喚 2/1
        self.assertEqual([(f.name, f.atk, f.hp) for f in e.boards[1]],
                         [("幽冥中尉", 2, 1)])

    def test_same_type_remove_last_words_cycle(self):
        cases = [("天陽使徒‧亞狄德", 10862110, 8, 6, 7),
                 ("平凡的幸福‧庫倫特司", 10871110, 7, 7, 7),
                 ("腐臭的殭屍", 90051140, 2, 2, 2),
                 ("幽冥中尉", 10951120, 2, 1, 1)]
        for name, cid, cost, atk, hp in cases:
            with self.subTest(name=name):
                e = _env()
                e.boards = [[_attacker(20)],
                            [Follower(_card(name, cid, cost, atk, hp))]]
                _kill_first(e)
                self.assertEqual(len(e.boards[1]), 1, name)
                _kill_first(e)
                self.assertEqual(e.boards[1], [], name)
                _reanimate(e, cost)
                self.assertEqual(len(e.boards[1]), 1, name)
                _kill_first(e)
                self.assertEqual(len(e.boards[1]), 1, name)
                self.assertEqual(e.boards[1][0].name, name)


class TestReplayLabels(unittest.TestCase):
    def test_barrier_silenced_keywords_snapshot(self):
        f = Follower(_card("幽冥中尉", 10951120, 2, 1, 1))
        f.barrier = True
        self.assertIn("障壁", sr.snapshot_follower(f)["keywords"])
        f.barrier = False
        f.silenced = True
        self.assertIn("沉默", sr.snapshot_follower(f)["keywords"])

    def test_compact_message_no_duplicate_lines(self):
        replay = {
            "player_names": ["Clue", "Midrange"],
            "meta": {"featured_reason": "現場推演"},
            "initial": {"players": [{}, {}], "active": 0},
            "steps": [{"actor": 0, "actor_name": "Clue",
                       "label": "打出：亡命者的槍擊（1費）",
                       "turn": 8,
                       "entered": [{"name": "幽冥中尉",
                                    "via": "進場"}],
                       "snapshot": {"players": [{}, {}],
                                    "active": 0}}],
            "winner_name": "Midrange", "turns": 22}
        text = sr.format_replay_step_compact(replay, 0)
        self.assertLessEqual(len(text.splitlines()), 5)
        self.assertIn("亡命者的槍擊", text)
        self.assertIn("入場：幽冥中尉", text)


if __name__ == "__main__":
    unittest.main()
