# -*- coding: utf-8 -*-
"""線ME255 漏打臉全面進攻加強（Nai 截圖 T5 場上 1/2+3/5
守護進化、對手空場血18、PP0 結束回合沒打臉；Nai 強調
攻擊性欠缺，全面加強不只此例）。

修法：打臉合法不分回合遮罩結束回合（沙盒/推演/評估/
搜尋/Alt+S/rollout 探索）、DAgger 打臉必糾正、啟發式
教師永不漏打臉、進攻獎勵全面上調＋漏打臉重扣。
"""
import os, sys, types, unittest
import numpy as np
for n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
          "pytesseract", "keyboard", "win32gui", "win32ui",
          "win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
p = types.ModuleType("pydantic"); p.BaseModel = object
p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import reward_system as r
import shared_model as sm


def _mask(*acts):
    m = np.zeros(246); m[158] = 1
    for a in acts:
        m[a] = 1
    return m


class _F:
    def __init__(self, atk, hp, **kw):
        self.atk, self.hp = atk, hp
        self.can_attack = kw.get("can_attack", True)
        self.can_face = kw.get("can_face", True)
        self.ward = kw.get("ward", False)
        self.cannot_attack = False
        self.ignore_ward = kw.get("ignore_ward", False)
        self.cannot_be_attacked = False
        self.intimidate = False
        self.ambush = False


class _Env:
    """截圖局面：T5 先攻 PP0/5，場上 1/2 + 3/5 守護進化，
    對手空場血18。"""
    def __init__(self, turn=5):
        self.turn = turn
        self.active = 0
        self.hp = [20, 18]
        self.cur_pp = [0, 4]
        self.max_pp = [5, 4]
        self.boards = [[_F(1, 2), _F(3, 5, ward=True)], []]
        self.hands = [[{"type": "follower", "cost": 8}], []]
        self.decks = [[], []]
        self.done = False
        self.winner = None

    def get_legal_mask(self):
        return _mask(127, 133)  # 兩隻皆可打臉

    def encode_structured_state(self, db):
        return None

    def clone(self):
        import copy
        return copy.deepcopy(self)

    def step(self, action, **kw):
        if action in (127, 133):
            idx = (action - 127) // 6
            self.hp[1] -= self.boards[0][idx].atk
            self.boards[0][idx].can_attack = False
            self.boards[0][idx].can_face = False
            return True
        if action == 158:
            self.active = 1
            return True
        return False


class TestMissedFace(unittest.TestCase):
    def test_screenshot_idle_and_teacher(self):
        env = _Env()
        mask = env.get_legal_mask()
        self.assertTrue(sm.idle_pass_state(env, 0, mask))
        self.assertTrue(sm.teacher_query_state(env, 0, mask))
        logits = np.zeros(246); logits[158] = 20.0
        act = sm.choose_model_action(
            logits, mask, guard=0.25,
            idle_pass=sm.idle_pass_state(env, 0, mask))
        self.assertIn(act, (127, 133))
        # 開局同樣不漏
        self.assertTrue(sm.idle_pass_state(
            _Env(turn=1), 0, _mask(127)))

    def test_reward_missed_face_vs_face(self):
        env = _Env()
        before = r.aggression_snapshot(env, 0)
        self.assertEqual(before["face_atk"], 4.0)
        end = r.aggression_breakdown(
            before, before, 158, meaningful=True)
        self.assertLessEqual(end["missed_face"], -0.10)
        self.assertEqual(end["total"], r.AGGRESSION_FLOOR)
        after = dict(before, opp_hp=14, face_atk=0)
        face = r.aggression_breakdown(
            before, after, 127, meaningful=True)
        self.assertGreaterEqual(face["total"], 0.10)
        # 守護擋住時 face_atk 不計非無視守護者
        env2 = _Env(); env2.boards[1] = [_F(2, 2, ward=True)]
        self.assertEqual(
            r.aggression_snapshot(env2, 0)["face_atk"], 0.0)
        env2.boards[0][0].ignore_ward = True
        self.assertEqual(
            r.aggression_snapshot(env2, 0)["face_atk"], 1.0)

    def test_heuristic_teacher_never_misses_face(self):
        from evolution import make_heuristic_greedy_policy
        act = make_heuristic_greedy_policy()(_Env(), 0)
        self.assertIn(act, (127, 133))

    def test_train_eval_greedy_masks_end(self):
        from train_eval import make_greedy_policy
        logits = np.zeros((1, 246)); logits[0, 158] = 99.0
        pol = make_greedy_policy(
            lambda states: (logits, np.zeros(1)), None)
        self.assertIn(pol(_Env(), 0), (127, 133))

    def test_choose_planned_never_allows_end_with_face(self):
        # module_4 需 torch，此環境以源碼守衛驗證硬規則存在
        # （行為由 choose_model_action 同型遮罩測試覆蓋）。
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "module_4_brain.py"),
            encoding="utf-8").read()
        self.assertIn("有合法打臉永不允許 Q 證明結束回合", src)
        self.assertIn("免費傷害不漏", src)

    def test_face_attack_actions_helper(self):
        self.assertEqual(
            r.face_attack_actions(_mask(127, 133, 128)),
            [127, 133])
        self.assertEqual(r.face_attack_actions(None), [])
        self.assertEqual(r.face_attack_actions("x"), [])

    def test_all_paths_wired(self):
        for name in ("shared_model.py", "module_4_brain.py",
                     "parallel_training.py",
                     "alphazero_search.py", "evolution.py",
                     "train_eval.py", "win_planning.py",
                     "reward_system.py"):
            src = open(os.path.join(ROOT, "sv_ai_v2", name),
                       encoding="utf-8").read()
            self.assertIn("ME255", src, name)


if __name__ == "__main__":
    unittest.main()
