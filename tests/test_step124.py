"""Step124：護符主教（監獄ビショップ）新增為第 14 套主流。

來源 GameWith https://gamewith.jp/shadowverse-wb/580404
（頁面更新 2026-12-08，2026-12-13 蒐集）。牌表 40 張對官網
official_ja 逐張核名：從者 16／法術 2／護符 22
（type2 護符 13 張 + type3 倒數護符 9 張），與 GameWith
標示一致。既有 13 套牌表本身亦含護符（8 套共 34 張），
管線（type 映射/build_meta/變體池/sim 出牌）未排除護符；
缺的是護符主教構築本身。
"""
import json
import os
import sys
import types
import unittest
from unittest.mock import MagicMock

for _name in ("cv2", "httpx", "imagehash"):
    if _name not in sys.modules:
        try:
            __import__(_name)
        except ImportError:
            sys.modules[_name] = MagicMock()
if "pydantic" not in sys.modules:
    try:
        __import__("pydantic")
    except ImportError:
        _p = types.ModuleType("pydantic")
        _p.BaseModel = object
        _p.Field = lambda *a, **k: None
        sys.modules["pydantic"] = _p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

# 官網 official_ja 查證（2026-12-13）：name_ja -> (card_id, type, cost)
# type: 1 從者 2 護符 3 倒數護符 4 法術；全 class 6 或 0、輪替合法
OFFICIAL = {
    "陽光の耳飾り": (10761210, 2, 1),
    "救済の聖典": (10662210, 3, 2),
    "無欠の時計": (10762210, 2, 2),
    "朋友の学級": (10863210, 3, 2),
    "不毛の証言": (11063310, 4, 3),
    "海蝕の三叉槍": (10763210, 2, 3),
    "崇高の天書": (10663210, 3, 4),
    "崇奉の怯者": (10661110, 1, 5),
    "希望の光彩・リテュエル": (10864120, 1, 5),
    "神紋の咎人・エルラーデ": (10964110, 1, 6),
    "神紋ユラティオ": (10963210, 2, 6),
    "アドアマネージャー・イニシア": (10764120, 1, 7),
    "誓言の幹部": (10963110, 1, 7),
    "混迷の監獄・アズヴォルト": (10903210, 2, 8),
    "アルビオンバハムート": (10804110, 1, 9),
    "旧き天書・リアントース": (10664120, 1, 9),
}


def _draft():
    with open(os.path.join(SRC, "meta_decks",
                           "meta_archetypes_draft.json"),
              encoding="utf-8") as f:
        return json.load(f)


def _amulet_arch(draft):
    return [a for a in draft["6"]
            if a["name"] == "Amulet Havencraft"][0]


class TestAmuletHavencraftDeck(unittest.TestCase):
    def test_fourteen_decks_and_prior_split(self):
        draft = _draft()
        self.assertEqual(sum(len(v) for v in draft.values()), 14)
        priors = {a["name"]: a["prior"] for a in draft["6"]}
        self.assertEqual(priors, {"Rabbit Havencraft": 0.6,
                                  "Amulet Havencraft": 0.4})
        self.assertAlmostEqual(sum(priors.values()), 1.0)
        arch = _amulet_arch(draft)
        self.assertEqual(arch["variant_dir"], "amulet_havencraft")
        self.assertIn("gamewith.jp/shadowverse-wb/580404",
                      arch["source_url"])

    def test_deck_40_and_amulet_type_stats(self):
        arch = _amulet_arch(_draft())
        self.assertEqual(sum(c["count"] for c in arch["deck_cards"]), 40)
        self.assertEqual(len(arch["deck_cards"]), 16)
        by_type = {}
        for c in arch["deck_cards"]:
            self.assertIn(c["name_ja"], OFFICIAL, c["name_ja"])
            _cid, typ, _cost = OFFICIAL[c["name_ja"]]
            by_type[typ] = by_type.get(typ, 0) + c["count"]
        # 從者16 法術2 護符22（type2=13 + type3倒數=9）
        self.assertEqual(by_type, {1: 16, 4: 2, 2: 13, 3: 9})

    def test_txt_matches_draft(self):
        path = os.path.join(SRC, "meta_decks",
                            "14_amulet_havencraft.txt")
        text = open(path, encoding="utf-8").read()
        self.assertIn("gamewith.jp/shadowverse-wb/580404", text)
        self.assertIn("2026-12-13 蒐集", text)
        for c in _amulet_arch(_draft())["deck_cards"]:
            self.assertIn(f"{c['name_ja']} x{c['count']}", text)


class TestWiring(unittest.TestCase):
    def test_build_meta_maps_all_40(self):
        from build_meta import build_name_index, map_draft
        cards = {}
        for name, (cid, typ, cost) in OFFICIAL.items():
            cards[str(cid)] = {
                "card_id": cid, "name_ja": name, "name": name,
                "type": {1: "follower", 2: "amulet", 3: "amulet",
                         4: "spell"}[typ],
                "cost": cost, "class_id": 6, "is_token": False,
                "deck_enabled_num": 3, "is_include_rotation": True}
        draft = {"6": [_amulet_arch(_draft())]}
        mapped, report = map_draft(
            draft, build_name_index(cards), cards)
        self.assertEqual(report[0]["total"], 40)
        self.assertEqual(report[0]["unresolved"], [])
        self.assertEqual(report[0]["ambiguous"], [])
        arch = mapped["6"][0]
        self.assertEqual(len(arch["deck_ids"]), 40)
        amulet_ids = {str(cid) for _n, (cid, t, _c) in OFFICIAL.items()
                      if t in (2, 3)}
        self.assertEqual(
            sum(1 for i in arch["deck_ids"] if str(i) in amulet_ids),
            22)

    def test_sandbox_candidates_include_representative(self):
        from ladder_sandbox import _candidates_by_class
        arch = _amulet_arch(_draft())
        deck_ids = []
        for c in arch["deck_cards"]:
            deck_ids += [OFFICIAL[c["name_ja"]][0]] * c["count"]
        pool = [{"name": "Amulet Havencraft",
                 "slug": "amulet_havencraft", "class_id": 6,
                 "prior": 0.4, "deck_ids": deck_ids, "variants": []}]
        cands = _candidates_by_class(pool)[6]
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["origin"], "representative")
        self.assertEqual(len(cands[0]["deck_ids"]), 40)

    def test_overrides_cover_all_16_kinds(self):
        from effect_overrides import load_overrides
        from compile_effects_llm import validate_override_effects
        entries = load_overrides()
        by_id = {}
        for e in entries:
            for cid in e.get("card_ids") or []:
                by_id[cid] = e
        for name, (cid, _t, _c) in OFFICIAL.items():
            self.assertIn(cid, by_id, name)
        # Step124 新增 3 筆逐張人工編寫，schema 驗證通過
        for cid in (10763210, 10661110, 10963210):
            e = by_id[cid]
            self.assertIn("Step124", e["source"])
            validate_override_effects(e["effects"], str(e["names"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
