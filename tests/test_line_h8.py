# -*- coding: utf-8 -*-
"""線H8：[近似]12張稽核。α融合自選後可清除；
其餘手牌指定/快照複製無編碼槽，維持近似。"""
import json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _alpha():
    d = json.load(open(os.path.join(
        ROOT, "sv_ai_v2", "effect_overrides.json"),
        encoding="utf-8"))
    for v in d["overrides"]:
        if v.get("card_ids") == [90073110]:
            return {"name": "破滅的創造物α", "type": "follower",
                    "cost": 5, "atk": 3, "hp": 5, "keywords": [],
                    "effects_v2": v["effects"]}
    raise AssertionError("α override 不存在")


def _mat(name):
    return {"name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 2, "keywords": []}


def _env(hand, pp=10):
    env = SVHeadlessEnv([], [], seed=8)
    env.hands = [hand, []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [pp, 10]; env.max_pp = [10, 10]
    return env


class TestH8(unittest.TestCase):
    def test_alpha_playable_unfused_at_5pp(self):
        # 素材齊全、5PP：可不融合以 α 打出（舊近似已解）
        env = _env([_alpha(), _mat("破滅的創造物β"),
                    _mat("破滅的創造物γ")], pp=5)
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13], 1.0)  # 打第0張手牌
        env.step(0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["破滅的創造物α"])
        self.assertEqual(env.cur_pp[0], 0)

    def test_alpha_fuse_both_becomes_omega(self):
        env = _env([_alpha(), _mat("破滅的創造物β"),
                    _mat("破滅的創造物γ")], pp=10)
        env.step(165 + 0 * 9 + 1)  # 融 β
        # 線LN255 Nai 定版一張卡一回合只能融合一次：
        # 同回合融 γ 被擋，下一自己回合才可融 γ 變身。
        self.assertFalse(env.step(165 + 0 * 9 + 1))
        env.turn += 1
        env.step(165 + 0 * 9 + 1)  # 融 γ（索引前移）
        self.assertEqual(env.hands[0][0]["name"],
                         "卓絕的創造物Ω")
        self.assertEqual(env.hands[0][0]["cost"], 10)

    def test_approx_count_11_after_alpha(self):
        d = json.load(open(os.path.join(
            ROOT, "sv_ai_v2", "effect_overrides.json"),
            encoding="utf-8"))
        n = sum(1 for v in d["overrides"]
                if "[近似]" in json.dumps(v, ensure_ascii=False))
        self.assertEqual(n, 14)  # JW255 渴命 optional target 解除[近似]（15-1）


if __name__ == "__main__":
    unittest.main()
