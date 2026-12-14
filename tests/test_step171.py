# -*- coding: utf-8 -*-
"""Step171：亡者召還同名卡完整入場（非僅身材上戰場）。

招出來的同名複本走完整進場流程：self_entered、ally/opp
entered、連携計數、手牌進場觸發、印刷身材/關鍵字還原；
入場曲 fanfare 不觸發（召喚非打出，官方規則）。回放
每步 entered/events 標示「入場：卡名（亡者召還）」，
動畫 change 橫幅同步。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import sandbox_replay as sr  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=171)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    return env


DEAD = {"name": "亡者測試者", "type": 1, "cost": 2, "atk": 3,
        "hp": 3, "keywords": ["ward"],
        "effects_v2": {"branches": [
            {"trigger": "fanfare", "actions": [
                {"action_type": "dmg_face", "value": 5,
                 "target": "opp_leader"}]},
            {"trigger": "self_entered", "actions": [
                {"action_type": "draw", "value": 1}]}],
            "keywords": ["ward"], "target_mode": "none"}}


class TestReanimateEntersField(unittest.TestCase):
    def _reanimate(self, env):
        src = {"name": "亡招來源", "type": 4, "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "reanimate", "value": 2,
                        "secondary_value": 1}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare",
                                      owner=0)

    def test_full_entered_flow(self):
        env = _env()
        env.destroyed_followers[0].append(dict(DEAD, _entered_field=True))  # Step174 入過場
        env.decks[0] = [{"name": "牌庫卡", "type": 1, "cost": 1,
                         "atk": 1, "hp": 1, "keywords": []}]
        watcher = {"name": "進場監視者", "type": 1, "cost": 2,
                   "atk": 2, "hp": 2, "keywords": [],
                   "effects_v2": {"branches": [{
                       "trigger": "ally_follower_entered",
                       "actions": [{"action_type": "buff_self",
                                    "value": 1,
                                    "secondary_value": 1,
                                    "target": "self"}]}],
                       "keywords": [], "target_mode": "none"}}
        wf = Follower(watcher, summon_sick=False)
        env.boards[0] = [wf]
        self._reanimate(env)
        summoned = [f for f in env.boards[0]
                    if f.name == "亡者測試者"]
        self.assertEqual(len(summoned), 1)
        f = summoned[0]
        self.assertEqual((f.atk, f.hp), (3, 3))  # 印刷身材
        self.assertTrue(f.ward)                  # 常駐關鍵字
        self.assertFalse(f.evolved)
        # self_entered 抽牌觸發；fanfare 打臉不觸發
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["牌庫卡"])
        self.assertEqual(env.hp[1], 20)
        # ally entered 監視者 +1/+1；連携計數
        self.assertEqual((wf.atk, wf.hp), (3, 3))
        self.assertEqual(env.rally_count[0], 1)
        # 進場紀錄標示亡者召還
        self.assertIn({"player": 0, "name": "亡者測試者",
                       "via": "亡者召還"}, env._entered_log)

    def test_buffed_evolved_dead_returns_printed(self):
        env = _env()
        f = Follower(dict(DEAD), summon_sick=True)
        f.atk += 5; f.hp = 0; f.evolved = True
        env.boards[0] = [f]
        env._cleanup_dead_followers(0)
        self.assertEqual(len(env.destroyed_followers[0]), 1)
        env.decks[0] = [{"name": "牌庫卡", "type": 1, "cost": 1,
                         "atk": 1, "hp": 1, "keywords": []}]
        self._reanimate(env)
        back = env.boards[0][0]
        self.assertEqual((back.atk, back.hp), (3, 3))
        self.assertFalse(back.evolved)


class TestReplayEntered(unittest.TestCase):
    def test_animation_and_text_show_reanimate_entry(self):
        def player(board=()):
            return {"hp": 20, "cur_pp": 5, "max_pp": 5, "ep": 2,
                    "sep": 2, "hand": [], "hand_count": 0,
                    "board": list(board), "amulets": [],
                    "deck_count": 30, "graveyard": 0, "combo": 0,
                    "earth_sigils": 0, "evidence": 0, "rally": 0,
                    "fusion": 0}
        before = {"turn": 5, "active": 0, "done": False,
                  "winner": -1, "players": [player(), player()]}
        after = {"turn": 5, "active": 0, "done": False,
                 "winner": -1,
                 "players": [player(board=[{
                     "name": "亡者測試者", "atk": 3, "hp": 3,
                     "max_hp": 3, "keywords": ["守護"],
                     "can_attack": False, "can_face": False}]),
                     player()]}
        replay = {"player_names": ["我方", "對手"],
                  "a_is_first": True, "initial": before,
                  "steps": [{"actor": 0, "actor_name": "我方",
                             "action": 158, "label": "亡者召還",
                             "turn": 5, "snapshot": after,
                             "entered": [{"player": 0,
                                          "name": "亡者測試者",
                                          "via": "亡者召還"}]}],
                  "turns": 5, "winner_name": "我方"}
        frames = sr.animation_frames(replay, 0)
        banners = [f["banner"] for f in frames]
        self.assertTrue(any("入場：亡者測試者（亡者召還）" in b
                            for b in banners), banners)
        self.assertIn("入場：亡者測試者（亡者召還）",
                      sr.format_replay_step(replay, 0))


if __name__ == "__main__":
    unittest.main()
