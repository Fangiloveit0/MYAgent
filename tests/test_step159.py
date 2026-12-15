# -*- coding: utf-8 -*-
"""Step159：謳歌青春三張皆進化＋天書的深淵自複製＋未知護符破壞分派。

(1) 謳歌青春 10752310 日文「ゴースト1枚、バット1枚、スケルトン
1枚を自分の場に出し、それらは進化する」三張皆進化；舊覆寫
evolve target=just_summoned 只指最後召喚批次，實跑僅骷髏士兵
進化、怨靈/蝙蝠 1/1 未進化。改 just_summoned_all。
(2) 天書的深淵 90064320 生成複本舊版 branches=[] 無效果；
add_to_hand/add_to_deck token_name 與執行卡同名時複製本體
effects_v2/target_mode，複本打出可再破壞＋再生成。
(3) 翼天的轉變 10964120 進化破壞全部自己護符：無身分護符
（amulet_count 超出實體數）舊版不被破壞、不分派
ally_amulet_destroyed；改逐張破壞並依序分派（土之印免疫不變）。
神聖獵鷹疾走（storm）查證與 token_stats 一致，僅更正筆記。
[近似] 18→15。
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
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def _effects(cid):
    path = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        ov = json.load(fh)["overrides"]
    hit = [e for e in ov if cid in e["card_ids"]]
    assert len(hit) == 1
    return hit[0]["effects"]


def _env():
    env = SVHeadlessEnv([], [], seed=159)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]
    env.max_pp = [10, 10]; env.hp = [18, 20]
    env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 7
    return env


class Step159Test(unittest.TestCase):
    def test_ode_all_three_evolve(self):
        env = _env()
        card = {"name": "謳歌青春", "type": "spell", "cost": 7,
                "keywords": [], "effects_v2": _effects(10752310)}
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        board = {f.name: f for f in env.boards[0]}
        self.assertEqual(set(board), {"怨靈", "蝙蝠", "骷髏士兵"})
        for f in board.values():
            self.assertTrue(f.evolved, f.name)
            self.assertEqual((f.atk, f.hp), (3, 3), f.name)

    def test_abyss_copy_carries_effects_and_repeats(self):
        env = _env()
        amu = {"name": "測試護符", "type": "amulet", "cost": 2,
               "keywords": [], "effects_v2": {"branches": []}}
        env._enter_amulet_entity(0, amu)
        card = {"name": "天書的深淵", "type": "spell", "cost": 1,
                "keywords": [], "effects_v2": _effects(90064320)}
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[1], 18)  # 指定自己護符獎勵 2 傷
        self.assertEqual(len(env.hands[0]), 1)
        copy_card = env.hands[0].pop()
        self.assertEqual(copy_card["name"], "天書的深淵")
        self.assertTrue(
            copy_card["effects_v2"]["branches"],
            "生成複本須帶本體效果")
        self.assertEqual(
            copy_card["effects_v2"].get("target_mode"), "any_card")
        # 複本再打出：破壞敵從者並再生成一張
        foe = Follower({"name": "敵從者", "type": "follower",
                        "cost": 3, "atk": 3, "hp": 3,
                        "keywords": [], "effects_v2": {"branches": []}})
        env.boards[1] = [foe]
        env.execute_compiled_branches(
            copy_card, trigger="fanfare", owner=0)
        self.assertEqual(env.boards[1], [])
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["天書的深淵"])

    def _wing_env(self, unknown, entities=0):
        env = _env()
        env.amulet_count = [unknown, 0]
        for i in range(entities):
            env._enter_amulet_entity(0, {
                "name": "護符%d" % i, "type": "amulet", "cost": 2,
                "keywords": [], "effects_v2": {"branches": []}})
        wing = {"name": "翼天的轉變‧奧魯梅利歐",
                "type": "follower", "cost": 6, "atk": 3, "hp": 5,
                "keywords": [], "effects_v2": _effects(10964120)}
        env.boards[0] = [Follower(wing)]
        env.execute_compiled_branches(
            wing, trigger="evolve", owner=0)
        return env

    def test_wing_unknown_amulets_destroyed_and_dispatched(self):
        # 2 張未知護符：依序 (1) 隨機敵從者 3 傷（無敵從者）
        # (2) 回復主戰者 2（18→20）
        env = self._wing_env(unknown=2)
        self.assertEqual(env.amulet_count, [0, 0])
        self.assertEqual(env.hp[0], 20)
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地

    def test_wing_three_unknown_summons_falcon(self):
        # 3 張未知護符：依序走到 (3) 召喚神聖獵鷹 2/2 疾走
        env = self._wing_env(unknown=3)
        self.assertEqual(env.amulet_count, [0, 0])
        falcons = [f for f in env.boards[0]
                   if f.name == "神聖獵鷹"]
        self.assertEqual(len(falcons), 1)
        self.assertEqual((falcons[0].atk, falcons[0].hp), (2, 2))
        self.assertTrue(falcons[0].can_face)  # 疾走可打臉，突進不可

    def test_wing_mixed_entity_and_unknown(self):
        env = self._wing_env(unknown=1, entities=1)
        self.assertEqual(env.amulet_count, [0, 0])
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.hp[0], 20)
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地

    def test_approx_count_15(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        n = sum(1 for e in ov
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清 3 筆


if __name__ == "__main__":
    unittest.main()
