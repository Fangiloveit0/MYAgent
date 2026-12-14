# -*- coding: utf-8 -*-
"""融合自選動作編碼（獨立補丁，待 Nai 同意採用）。

165-245 = 融合卡手牌索引*9+素材手牌索引，與策動
160-164 兩套邏輯不混用。ACTION_SIZE 165->246。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from config import ACTION_SIZE, FUSION_ACTION_BASE  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _sephie():
    return {"name": "萬術的罪人‧瑟霏", "type": "follower",
            "cost": 5, "atk": 4, "hp": 4, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "hand_fusion", "actions": [
                    {"action_type": "restore_pp", "value": -2},
                    {"action_type": "summon_follower", "value": 2,
                     "hp_value": 2, "secondary_value": 1,
                     "side": "my",
                     "token_name": "入神的實驗體"}]}],
                "keywords": [], "target_mode": "none",
                "fusion_target": "卡片"}}


def _mat(name="素材", cost=2, typ="follower"):
    return {"name": name, "type": typ, "cost": cost,
            "atk": 2, "hp": 2, "keywords": []}


def _env(hand, pp=10):
    env = SVHeadlessEnv([], [], seed=246)
    env.hands = [hand, []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [pp, 10]; env.max_pp = [10, 10]
    return env


class TestFusionAction(unittest.TestCase):
    def test_encoding_contract(self):
        self.assertEqual((ACTION_SIZE, FUSION_ACTION_BASE),
                         (246, 165))
        env = _env([_sephie(), _mat()])
        self.assertEqual(len(env.get_legal_mask()), 246)
        self.assertEqual(env.get_legal_mask()[165 + 0 * 9 + 1], 1.0)
        self.assertEqual(env.get_legal_mask()[165 + 0], 0.0)  # 自融
        self.assertEqual(env.get_legal_mask()[165 + 9 + 0], 0.0)

    def test_fuse_sephie_two_pp(self):
        env = _env([_sephie(), _mat()], pp=2)
        self.assertTrue(env.step(165 + 1))
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["入神的實驗體"])
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["萬術的罪人‧瑟霏"])
        self.assertEqual(env.hands[0][0]["fused_count"], 1)
        self.assertEqual(env.hands[0][0]["fused_cost_sum"], 2)
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.destroyed_followers[0], [])

    def test_fuse_sephie_one_pp_no_summon(self):
        env = _env([_sephie(), _mat()], pp=1)
        self.assertTrue(env.step(165 + 1))
        self.assertEqual(env.cur_pp[0], 1)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.hands[0][0]["fused_count"], 1)

    def test_choose_material_and_not_fuse(self):
        # 自選素材：融第3張而非第2張；不融直接打出不自動融
        env = _env([_sephie(), _mat("留著"), _mat("融掉")], pp=0)
        self.assertTrue(env.step(165 + 2))
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["萬術的罪人‧瑟霏", "留著"])
        env = _env([_sephie(), _mat()], pp=10)
        self.assertTrue(env.step(0))  # 直接打出瑟霏
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["素材"])
        self.assertEqual(env.boards[0][0].name,
                         "萬術的罪人‧瑟霏")

    def test_describe_validate(self):
        env = _env([_sephie(), _mat()])
        d = env.describe_action(165 + 1)
        self.assertEqual(d["type"], "fusion")
        self.assertIn("瑟霏", d["label"])
        self.assertTrue(env.validate_action(165 + 1)[0])
        self.assertFalse(env.validate_action(246)[0])
        self.assertFalse(env.validate_action(159)[0])


if __name__ == "__main__":
    unittest.main()
