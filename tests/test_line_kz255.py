# -*- coding: utf-8 -*-
"""線KZ255 吸血僅主動攻擊觸發，防禦反擊不回復。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _fol(n, a, h, kw=()):
    return Follower({"name": n, "type": "follower", "cost": 2,
                     "atk": a, "hp": h, "keywords": list(kw),
                     "effects_v2": {"branches": []}})


def _env(hp=(11, 14)):
    e = SVHeadlessEnv([], [], seed=255)
    e.hands = [[], []]; e.active = 0; e.hp = list(hp)
    return e


class TestKZ255(unittest.TestCase):
    def test_defender_drain_no_heal_screenshot(self):
        # Nai 截圖：腐臭殭屍 3/2 攻表裡偵探 5/6 吸血，
        # 防禦方主戰者原誤回復 14->18/19，修後不回復。
        e = _env()
        a = _fol("腐臭的殭屍", 3, 2, ["ward"])
        d = _fol("表裡偵探", 5, 6, ["drain"])
        e.boards = [[a], [d]]
        a.can_attack = True; a.entered_this_turn = False
        self.assertTrue(e.step(128))
        self.assertEqual(e.hp, [11, 14])
        self.assertEqual(d.hp, 3)

    def test_attacker_drain_heals_vs_follower(self):
        e = _env(hp=(10, 20))
        a = _fol("吸", 3, 5, ["drain"]); d = _fol("防", 1, 5)
        e.boards = [[a], [d]]
        a.can_attack = True; a.entered_this_turn = False
        self.assertTrue(e.step(128))
        self.assertEqual(e.hp, [13, 20])

    def test_attacker_drain_heals_vs_leader(self):
        e = _env(hp=(10, 20))
        a = _fol("吸", 3, 5, ["drain"])
        e.boards = [[a], []]
        a.can_attack = True; a.can_face = True
        a.entered_this_turn = False
        self.assertTrue(e.step(127))
        self.assertEqual(e.hp, [13, 17])

    def test_both_drain_only_attacker_heals(self):
        e = _env(hp=(10, 10))
        a = _fol("攻吸", 2, 5, ["drain"])
        d = _fol("防吸", 3, 5, ["drain"])
        e.boards = [[a], [d]]
        a.can_attack = True; a.entered_this_turn = False
        self.assertTrue(e.step(128))
        self.assertEqual(e.hp, [12, 10])

    def _ghost_via_nocturne(self, with_macmillan):
        ov = {o["card_ids"][0]: o for o in json.load(open(os.path.join(
            os.path.dirname(__file__), "..", "sv_ai_v2",
            "effect_overrides.json")))["overrides"] if o.get("card_ids")}

        def card(cid, name):
            return {"name": name, "type": "follower", "cost": 6,
                    "atk": 4, "hp": 4, "keywords": [],
                    "effects_v2": ov[cid]["effects"]}
        e = _env(hp=(20, 20))
        noc_card = card(11054110, "殘思偵探‧洛克塔")
        noc = Follower(noc_card)
        board = [noc]
        if with_macmillan:
            board.insert(0, Follower(
                card(10754120, "死亡統籌人‧馬可米蘭")))
        e.boards = [board, []]
        e.execute_compiled_branches(
            noc_card, "fanfare", owner=0, self_follower=noc)
        return e, [f for f in e.boards[0] if f.name == "怨靈"][0]

    def test_ghost_base_1_1_bane_no_ward(self):
        # 怨靈官方 90051130 為 1/1 疾馳；洛克塔僅使其
        # 獲得必殺，不加攻、不給守護。兩紋章（扭轉厄運
        # 墓地+2、夷蘇丹回合結束破壞）皆不加攻。
        e, g = self._ghost_via_nocturne(False)
        self.assertEqual((g.atk, g.hp, g.ward, g.bane),
                         (1, 1, False, True))
        self.assertEqual(e.hp, [20, 20])

    def test_ghost_2_1_ward_bane_with_macmillan(self):
        # Nai 截圖143步 2/1 守護必殺合法：馬可米蘭在場時
        # 自己死者從者進場 +1/+0、突進、守護、敵主戰者1傷。
        e, g = self._ghost_via_nocturne(True)
        self.assertEqual((g.atk, g.hp, g.ward, g.bane),
                         (2, 1, True, True))
        self.assertEqual(e.hp, [20, 19])


if __name__ == "__main__":
    unittest.main()
