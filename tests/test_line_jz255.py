# -*- coding: utf-8 -*-
"""線JZ255：回放信仰三問題（Nai截圖）。

1 信仰不是紋章：標「信仰：名稱（信仰值 N）」無紋章前綴。
2 變化行文字垂直裁切：delta列高須容兩行。
3 信仰第3步有第4步消失：countdown=-1被回合開始遞減
  expire；信仰無倒數整局常駐。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402
import sandbox_replay as sr  # noqa: E402


def _card(cid, name, cost=1):
    return {"card_id": cid, "name": name, "type": "follower",
            "cost": cost, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _faith_env():
    deck = [_card(10624120, "古老天劍‧伊朵梅塔", 5)] + \
        [_card(10000000 + i, f"填充{i}") for i in range(39)]
    return SVHeadlessEnv(deck, [_card(20000000 + i, f"敵{i}")
                                for i in range(40)], seed=1)


class TestFaithReplay(unittest.TestCase):
    def test_faith_persists_across_turns_and_snapshots(self):
        env = _faith_env()
        for step in range(6):
            snap = sr.snapshot_env(env)
            faith = [e for e in snap["players"][0]["emblems"]
                     if e.get("is_faith")]
            self.assertEqual(len(faith), 1, f"step{step}")
            self.assertIsNone(faith[0]["countdown"])
            # 結束回合推進（觸發回合開始倒數遞減路徑）
            env.step(158)
            if env.done:
                break

    def test_faith_label_not_emblem(self):
        env = _faith_env()
        env.faith_count[0] = 3
        snap = sr.snapshot_env(env)
        faith = [e for e in snap["players"][0]["emblems"]
                 if e.get("is_faith")][0]
        self.assertEqual(faith["name"], "信仰：古老天劍‧伊朵梅塔")
        self.assertEqual(faith["faith_value"], 3)
        replay = {"player_names": ["A", "B"], "steps": [
            {"snapshot": snap, "action": 158, "player": 0}]}
        view = sr.replay_board_view(replay, 0)
        texts = [e["name"] for e in
                 view["bottom"]["emblems"] + view["top"]["emblems"]]
        self.assertTrue(any("信仰：古老天劍" in t and
                            "信仰值 3" in t for t in texts), texts)
        self.assertFalse(any(t.startswith("紋章：信仰")
                             for t in texts), texts)
        lines = sr._snapshot_lines(replay, snap)
        self.assertTrue(any("信仰：古老天劍" in x and
                            "信仰值 3" in x for x in lines), lines)
        self.assertFalse(any("紋章：信仰" in x for x in lines))

    def test_old_snapshot_faith_name_recognized(self):
        old = {"name": "紋章：信仰：古老天劍‧伊朵梅塔",
               "countdown": -1}
        self.assertTrue(sr.is_faith_entity(old))
        snap = sr.snapshot_emblem(old, faith_value=2)
        self.assertTrue(snap["is_faith"])
        self.assertIsNone(snap["countdown"])
        self.assertNotIn("紋章", snap["name"])

    def test_delta_row_height_two_lines(self):
        import control_panel as cp
        # 13px字體行距約18px，兩行+留白須>=40；固定總高不變
        self.assertGreaterEqual(
            cp.REPLAY_BOARD_ROW_HEIGHTS["delta"], 40)
        self.assertEqual(cp.REPLAY_DIALOG_FIXED_SIZE, (1260, 882))
        h = cp.REPLAY_BOARD_ROW_HEIGHTS
        board = (h["title"] + h["action"] + h["banner"]
                 + 2 * h["delta"]
                 + 2 * (h["leader"] + h["hand"] + h["board"]
                        + h["emblem"]) + h["center"])
        # 線MJ255：真實總高（列+間隔+邊距）不超過修復前722
        self.assertLessEqual(
            board + cp.REPLAY_BOARD_ROW_SPACING * 14
            + cp.REPLAY_BOARD_VERTICAL_MARGINS, 722)

    def test_emblem_text_faith(self):
        import control_panel as cp
        text = cp.ControlPanel._emblem_text(
            {"name": "信仰：古老天劍‧伊朵梅塔",
             "short_name": "信仰：古老天劍‧伊朵梅塔（信仰值 3）",
             "is_faith": True, "faith_value": 3,
             "countdown": None})
        self.assertEqual(text, "信仰：古老天劍‧伊朵梅塔（信仰值 3）")
        self.assertNotIn("紋章", text)
        self.assertNotIn("倒數", text)

    def test_faith_occupies_leader_slot_cap_five(self):
        # Nai定版：信仰佔領袖區一格、計入上限5
        env = _faith_env()
        self.assertEqual(len(env.emblems[0]), 1)  # 信仰
        for i in range(4):
            self.assertTrue(env._add_emblem(
                0, {"name": f"紋章：測試{i}", "countdown": 3}))
        self.assertEqual(len(env.emblems[0]), 5)
        self.assertFalse(env._add_emblem(
            0, {"name": "紋章：第六個", "countdown": 3}))
        self.assertEqual(len(env.emblems[0]), 5)

    def test_faith_value_no_cumulative_cap(self):
        # Nai定版：信仰值無累計上限，可超過5/10持續累積
        env = _faith_env()
        src = {"name": "來源", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare",
                   "condition_type": "none",
                   "actions": [{"action_type": "gain_faith",
                                "value": 7}]}],
                   "keywords": [], "target_mode": "none"}}
        for expect in (7, 14, 21, 28):
            env.execute_compiled_branches(
                src, trigger="fanfare", owner=0)
            self.assertEqual(env.faith_count[0], expect)
        snap = sr.snapshot_env(env)
        faith = [e for e in snap["players"][0]["emblems"]
                 if e.get("is_faith")][0]
        self.assertEqual(faith["faith_value"], 28)


if __name__ == "__main__":
    unittest.main()
