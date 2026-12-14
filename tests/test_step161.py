# -*- coding: utf-8 -*-
"""Step161：指定捨棄 vs 隨機捨棄區分。

覆寫層 discard_hand 卡文皆「指定捨棄」（玩家選擇，佇天全部
捨棄除外），舊 sim 無 filter 時 rng 隨機選牌，誤捨關鍵低費
卡；有 filter 才捨費用最高者。修：新增 action 欄位
random_choice（compile schema＋validator 白名單同步），編譯器
僅卡文明示「隨機捨棄」才標記；sim 指定捨棄以玩家選擇啟發式
捨費用最高（最卡手）者、同費用 rng，random_choice 才 rng。
[近似] 維持 15（啟發式仍非玩家自選，僅偏差縮小）。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402


def _discard_acts(text):
    comp = C(text)
    return [a for b in comp["branches"] for a in b["actions"]
            if a["action_type"] == "discard_hand"]


def _env(seed=161):
    env = SVHeadlessEnv([], [], seed=seed)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]
    env.max_pp = [10, 10]; env.hp = [20, 20]
    env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 5
    return env


def _hand(env, side=0):
    env.hands[side] = [
        {"name": "低費關鍵", "type": "follower", "cost": 1},
        {"name": "中費", "type": "spell", "cost": 4},
        {"name": "高費卡手", "type": "follower", "cost": 9},
    ]


def _run(env, act, side=0):
    card = {"name": "測試", "type": "spell", "cost": 2,
            "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [act]}]}}
    env.execute_compiled_branches(card, trigger="fanfare",
                                  owner=side)


class Step161Test(unittest.TestCase):
    def test_chosen_discard_discards_highest_cost_all_seeds(self):
        for seed in range(20):
            env = _env(seed); _hand(env)
            _run(env, {"action_type": "discard_hand", "value": 1})
            names = [c["name"] for c in env.hands[0]]
            self.assertEqual(names, ["低費關鍵", "中費"], seed)

    def test_chosen_discard_two_discards_two_highest(self):
        env = _env(); _hand(env)
        _run(env, {"action_type": "discard_hand", "value": 2})
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["低費關鍵"])

    def test_random_discard_uses_rng(self):
        discarded = set()
        for seed in range(30):
            env = _env(seed); _hand(env)
            _run(env, {"action_type": "discard_hand", "value": 1,
                       "random_choice": True})
            left = {c["name"] for c in env.hands[0]}
            discarded |= {"低費關鍵", "中費", "高費卡手"} - left
        self.assertGreater(len(discarded), 1)

    def test_compiler_marks_only_explicit_random(self):
        a = _discard_acts("入場曲 捨棄1張手牌，抽1張牌。")
        self.assertEqual(len(a), 1)
        self.assertFalse(a[0].get("random_choice"))
        a = _discard_acts("入場曲 隨機捨棄1張手牌，抽1張牌。")
        self.assertEqual(len(a), 1)
        self.assertTrue(a[0].get("random_choice"))
        a = _discard_acts("入場曲 將隨機1張手牌捨棄。")
        self.assertEqual(len(a), 1)
        self.assertTrue(a[0].get("random_choice"))
        a = _discard_acts("入場曲 使敵方隨機捨棄1張手牌。")
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0].get("target"), "opp_leader")
        self.assertTrue(a[0].get("random_choice"))
        a = _discard_acts("入場曲 使敵方捨棄1張手牌。")
        self.assertEqual(len(a), 1)
        self.assertFalse(a[0].get("random_choice"))
        a = _discard_acts("入場曲 雙方玩家各隨機捨棄1張手牌。")
        self.assertEqual(len(a), 1)
        self.assertTrue(a[0].get("random_choice"))

    def test_override_card_chosen_discard(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        eff = [e["effects"] for e in ov
               if 10641110 in e["card_ids"]][0]  # 果斷的龍人
        env = _env(); _hand(env)
        card = {"name": "果斷的龍人", "type": "follower",
                "cost": 3, "keywords": [], "effects_v2": eff}
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["低費關鍵", "中費"])


if __name__ == "__main__":
    unittest.main()
