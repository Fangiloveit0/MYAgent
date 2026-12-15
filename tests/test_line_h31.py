# -*- coding: utf-8 -*-
"""線H31：謝幕曲三輪（雙標頭/移除謝幕曲/發動監視）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")


class _BM:
    def __init__(self, **k):
        for kk, v in k.items():
            setattr(self, kk, v)


_p.BaseModel = _BM
_p.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import (  # noqa
    compile_with_local_heuristic as C, validate_override_effects)
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def acts(t):
    r = C(t)
    return r, [(b.get("trigger"), b.get("condition_type"),
                a["action_type"], a.get("target"), a.get("keyword"))
               for b in r["branches"] for a in b["actions"]]


def env0():
    e = SVHeadlessEnv([], [], seed=31)
    e.boards = [[], []]
    e.hands = [[], []]
    e.decks = [[{"name": "d%d" % i, "type": "spell", "cost": 1}
                for i in range(10)],
               [{"name": "e%d" % i, "type": "spell", "cost": 1}
                for i in range(10)]]
    e.hp = [20, 20]
    e.active = 0
    return e


def lw_follower(name="亡靈"):
    return Follower({"name": name, "type": "follower", "cost": 3,
                     "atk": 2, "hp": 2, "keywords": [],
                     "effects_v2": {"branches": [
                         {"trigger": "last_words", "actions": [
                             {"action_type": "draw", "value": 1}]}]}})


class TestH31(unittest.TestCase):
    def test_dual_trigger_headers(self):
        # 連續雙標頭原後者覆寫前者，入場曲段靜默遺失
        for t in ("【入場曲】【謝幕曲】抽1張牌。",
                  "入場曲 謝幕曲 抽1張牌。"):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual([x[0] for x in a],
                             ["fanfare", "last_words"], t)
        r, a = acts("【謝幕曲】【入場曲】抽1張牌。")
        self.assertEqual([x[0] for x in a], ["last_words", "fanfare"])
        # 條件前綴雙段皆套（原第二段無條件）
        r, a = acts("協作_5 【入場曲】【謝幕曲】抽1張牌。")
        self.assertEqual([x[1] for x in a], ["rally", "rally"])
        # 分段各自效果不複製
        r, a = acts("入場曲 抽1張牌。謝幕曲 抽2張牌。")
        self.assertEqual([x[0] for x in a], ["fanfare", "last_words"])
        self.assertEqual(
            [b["actions"][0]["value"] for b in r["branches"]], [1, 2])
        # 常駐關鍵字標頭不誤複製
        r, a = acts("【守護】【謝幕曲】抽1張牌。")
        self.assertEqual(r["keywords"], ["ward"])
        self.assertEqual([x[0] for x in a], ["last_words"])

    def test_remove_last_words_compile(self):
        # 失去/移除謝幕曲原被標記切段整段靜默遺失
        for t, tgt in (
                ("自己的從者全體失去【謝幕曲】。", "all_my_followers"),
                ("使敵方從者全體失去【謝幕曲】。", "all_opp_followers"),
                ("移除敵方從者全體的【謝幕曲】。", "all_opp_followers"),
                ("使1個敵方從者失去【謝幕曲】。", "chosen_opp_follower"),
                ("自身失去【謝幕曲】。", "self")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertIn(("fanfare", "none", "remove_keyword", tgt,
                           "last_words"), a, t)
            self.assertEqual(r["keywords"], [], t)
        # 多關鍵字失去兩者皆承載
        r, a = acts("使自己的從者全體失去【守護】與【謝幕曲】。")
        self.assertEqual([x[4] for x in a], ["ward", "last_words"])
        # 句界後謝幕曲段不受保護誤吞
        r, a = acts("入場曲 移除自己的從者全體的【守護】。"
                    "謝幕曲 抽1張牌。")
        self.assertEqual([x[0] for x in a], ["fanfare", "last_words"])
        # validator：remove 可用、gain 不合法
        validate_override_effects({"branches": [{
            "trigger": "fanfare", "actions": [{
                "action_type": "remove_keyword",
                "keyword": "last_words", "target": "all_opp_followers"}]}]})
        with self.assertRaises(ValueError):
            validate_override_effects({"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "gain_keyword",
                    "keyword": "last_words", "target": "self"}]}]})

    def test_trigger_marker_variants(self):
        # 謝幕曲發動監視原誤歸自身謝幕曲且不標 needs_llm
        for t in ("謝幕曲發動時，抽1張牌。",
                  "自己的從者謝幕曲發動時，抽1張牌。"):
            r, a = acts(t)
            self.assertTrue(r["needs_llm"], t)
            self.assertEqual(a[0][0], "unsupported", t)
        for t, trig in (
                ("這張卡片被破壞時，抽1張牌。", "last_words"),
                ("此卡片被破壞時，抽1張牌。", "last_words"),
                ("其他自己的從者被破壞時，抽1張牌。",
                 "ally_follower_destroyed"),
                ("其他敵方從者被破壞時，抽1張牌。",
                 "opp_follower_destroyed")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(a[0][0], trig, t)

    def test_sim_removed_last_words_not_fired(self):
        # 印刷謝幕曲被移除後破壞不發動、metric 不計
        e = env0()
        a = lw_follower()
        e.boards[0] = [a]
        a.remove_keyword("last_words")
        self.assertEqual(e._metric("my_last_words_board_count", 0), 0)
        a.hp = 0
        e._cleanup_dead_followers(0)
        self.assertEqual(len(e.hands[0]), 0)
        # 授予謝幕曲被移除同樣不發動
        e = env0()
        a = Follower({"name": "A", "type": "follower", "cost": 2,
                      "atk": 2, "hp": 2, "keywords": []})
        a.granted_branches = [{"trigger": "last_words", "actions": [
            {"action_type": "draw", "value": 1}]}]
        e.boards[0] = [a]
        a.remove_keyword("last_words")
        a.hp = 0
        e._cleanup_dead_followers(0)
        self.assertEqual(len(e.hands[0]), 0)

    def test_sim_regrant_after_remove(self):
        # 移除後重新授予：lost 記錄清除，破壞召喚同名
        e = env0()
        a = lw_follower()
        e.boards[0] = [a]
        a.remove_keyword("last_words")
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "fanfare", "actions": [
                        {"action_type": "grant_last_words",
                         "value": 1, "target": "chosen_my_follower"}]}]}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertNotIn("last_words", a.lost_keywords)
        a.hp = 0
        e._cleanup_dead_followers(0)
        # 印刷抽牌 + 授予召喚同名皆發動
        self.assertEqual(len(e.hands[0]), 1)
        self.assertEqual([f.card_data["name"] for f in e.boards[0]],
                         ["亡靈"])


if __name__ == "__main__":
    unittest.main()
