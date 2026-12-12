"""Step 6 測試：卡池過濾 / 規則式 effects / belief sanitize / 辨識門檻。

執行：python3 tests/test_step6.py（在 step6/ 目錄下）
Linux 無 torch/cv2/imagehash 等，以 stub 替代；imagehash stub 為
內容敏感的簡化 pHash（8x8 灰階門檻），足以驗證裁切一致性。
"""
import contextlib
import json
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image, ImageDraw

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.cvtColor = lambda img, code: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        def __init__(self, bits):
            self.bits = tuple(bits)

        def __sub__(self, other):
            return sum(a != b for a, b in zip(self.bits, other.bits))

        def __str__(self):
            value = 0
            for b in self.bits:
                value = (value << 1) | int(b)
            return format(value, "016x")

    def phash(img, hash_size=8):
        small = img.convert("L").resize((hash_size, hash_size))
        pixels = list(small.getdata())
        mean = sum(pixels) / len(pixels)
        return FakeHash([p > mean for p in pixels])

    def hex_to_hash(text):
        value = int(text, 16)
        return FakeHash([(value >> (63 - i)) & 1 for i in range(64)])

    imagehash.phash = phash
    imagehash.hex_to_hash = hex_to_hash
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = object
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtWidgets = qt_widgets
    sys.modules.setdefault("PyQt6", pyqt6)
    sys.modules.setdefault("PyQt6.QtWidgets", qt_widgets)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)

    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.softmax = lambda x, dim=-1: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

_pydantic = types.ModuleType("pydantic")
class _BaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
_pydantic.BaseModel = _BaseModel
_pydantic.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _pydantic)

from collections import Counter  # noqa: E402

from module_1_database import (  # noqa: E402
    CardDatabase, compute_art_phash, deck_copy_cap, deck_pool_cards,
    is_deck_card, parse_raw_card, token_cards,
)
from module_3_belief_tracker import (  # noqa: E402
    OpponentBeliefTracker, sanitize_archetypes,
)
from module_4_brain import build_random_decks, sanitize_deck_ids  # noqa: E402
from compile_effects_llm import (  # noqa: E402
    compile_card_rule_based, compile_with_local_heuristic, effects_coverage,
)


def make_card(cid, class_id=0, **extra):
    card = {"id": str(cid), "name": f"卡{cid}", "class_id": class_id,
            "cost": 2, "atk": 2, "hp": 2, "type": "follower",
            "target": "none", "keywords": [], "effects": {},
            "raw_text": "", "phash": ""}
    card.update(extra)
    return card


def make_db(cards):
    db = CardDatabase.__new__(CardDatabase)
    db.db_path = "/nonexistent/cards.json"
    db.cards = {c["id"]: c for c in cards}
    db.hash_index = []
    return db


class TestDeckPool(unittest.TestCase):
    def test_is_deck_card_rules(self):
        self.assertTrue(is_deck_card(make_card(1)))
        self.assertTrue(is_deck_card(make_card(1, deck_enabled_num=3)))
        self.assertTrue(is_deck_card(make_card(1, deck_enabled_num=1)))
        self.assertFalse(is_deck_card(make_card(1, is_token=True)))
        self.assertFalse(is_deck_card(make_card(1, deck_enabled_num=0)))
        self.assertFalse(is_deck_card(
            make_card(1, is_token=True, deck_enabled_num=3)))
        self.assertFalse(is_deck_card(None))

    def test_copy_cap(self):
        self.assertEqual(deck_copy_cap(make_card(1)), 3)
        self.assertEqual(deck_copy_cap(make_card(1, deck_enabled_num=1)), 1)
        self.assertEqual(deck_copy_cap(make_card(1, is_token=True)), 0)

    def test_pool_split_and_class_filter(self):
        cards = [make_card(1, class_id=2), make_card(2, class_id=0),
                 make_card(3, class_id=2, is_token=True),
                 make_card(4, class_id=3)]
        db = make_db(cards)
        self.assertEqual([c["id"] for c in db.deck_cards()], ["1", "2", "4"])
        self.assertEqual([c["id"] for c in db.deck_cards(class_id=2)],
                         ["1", "2"])
        self.assertEqual([c["id"] for c in db.token_cards()], ["3"])
        self.assertEqual(len(deck_pool_cards(db.cards)), 3)
        self.assertEqual(len(token_cards(db.cards)), 1)

    def test_parse_raw_card_marks_deck(self):
        token = parse_raw_card({"card_id": 9001, "name": "衍生物",
                                "type": 1, "class": 0, "cost": 1,
                                "atk": 1, "life": 1, "is_token": True,
                                "deck_enabled_num": 0})
        self.assertFalse(token["is_deck_card"])
        normal = parse_raw_card({"card_id": 1001, "name": "一般卡",
                                 "type": 1, "class": 2, "cost": 2,
                                 "atk": 2, "life": 2, "is_token": False,
                                 "deck_enabled_num": 3})
        self.assertTrue(normal["is_deck_card"])

    def test_training_excludes_tokens(self):
        cards = [make_card(i, class_id=2) for i in range(20)]
        cards += [make_card(100 + i, class_id=2, is_token=True)
                  for i in range(5)]
        cards.append(make_card(200, class_id=2, deck_enabled_num=1))
        db = make_db(cards)
        decks = build_random_decks(db, num_decks=3, rng=random.Random(3))
        for deck in decks:
            self.assertTrue(all(is_deck_card(c) for c in deck))
            self.assertLessEqual(
                Counter(c["id"] for c in deck).get("200", 0), 1)
        cleaned, warnings = sanitize_deck_ids(
            ["100"] * 3 + ["200"] * 3 + ["1"] * 3, db, class_id=2)
        ids = Counter(c["id"] for c in cleaned)
        self.assertNotIn("100", ids)
        self.assertEqual(ids["200"], 1)
        self.assertTrue(any("衍生物" in w for w in warnings))
        self.assertTrue(all(is_deck_card(c) for c in cleaned))


class TestRuleBasedEffects(unittest.TestCase):
    def actions(self, compiled, trigger="fanfare"):
        for br in compiled["branches"]:
            if br["trigger"] == trigger:
                return br
        return None

    def test_keywords_and_fanfare_draw(self):
        c = compile_with_local_heuristic("守護 入場曲 抽取1張卡片。")
        self.assertEqual(c["keywords"], ["ward"])
        self.assertFalse(c["needs_llm"])
        br = self.actions(c)
        self.assertEqual(br["actions"][0]["action_type"], "draw")

    def test_ambush_alias_and_static_only(self):
        c = compile_with_local_heuristic("潛伏 必殺")
        self.assertEqual(set(c["keywords"]), {"ambush", "bane"})
        self.assertEqual(c["branches"], [])
        self.assertFalse(c["needs_llm"])
        gained = compile_with_local_heuristic(
            "入場曲 給予1個自己的從者+1/+1並使其獲得【守護】。")
        self.assertNotIn("ward", gained["keywords"])
        types = [a["action_type"] for a in self.actions(gained)["actions"]]
        self.assertIn("gain_keyword", types)
        self.assertEqual(gained["target_mode"], "my_follower")

    def test_last_words_and_super_evolve(self):
        c = compile_with_local_heuristic(
            "疾馳 謝幕曲 給予敵方主戰者2點傷害。"
            "超進化時 給予敵方全體從者2點傷害。")
        self.assertEqual(c["keywords"], ["storm"])
        self.assertEqual(self.actions(c, "last_words")
                         ["actions"][0]["action_type"], "dmg_face")
        self.assertEqual(self.actions(c, "super_evolve")
                         ["actions"][0]["action_type"], "dmg_all_opp")
        self.assertFalse(c["needs_llm"])

    def test_target_modes(self):
        c = compile_with_local_heuristic("入場曲 給予1個敵方從者3點傷害。")
        self.assertEqual(c["target_mode"], "opp_follower")
        rnd = compile_with_local_heuristic(
            "入場曲 給予隨機1個敵方從者3點傷害。")
        self.assertEqual(rnd["target_mode"], "none")

    def test_conditions_prefix(self):
        c = compile_with_local_heuristic(
            "連擊_2 入場曲 給予1個自己的從者+2/+1。")
        br = self.actions(c)
        self.assertEqual((br["condition_type"], br["condition_threshold"]),
                         ("combo", 2))
        self.assertFalse(c["needs_llm"])
        earth = compile_with_local_heuristic("土之秘術_1 入場曲 抽取2張卡片。")
        br = self.actions(earth)
        self.assertEqual(br["condition_type"], "earth_rite")
        self.assertFalse(earth["needs_llm"])

    def test_summon_heal_ramp_destroy(self):
        c = compile_with_local_heuristic(
            "入場曲 召喚2個2/2的騎士。回復自己的主戰者3點生命值。")
        types = {a["action_type"] for a in self.actions(c)["actions"]}
        self.assertEqual(types, {"summon_follower", "heal"})
        self.assertFalse(c["needs_llm"])
        ramp = compile_with_local_heuristic("入場曲 使自己的PP最大值+1。")
        self.assertEqual(self.actions(ramp)["actions"][0]["action_type"],
                         "ramp")
        destroy = compile_with_local_heuristic("破壞1個敵方從者。")
        self.assertEqual(destroy["target_mode"], "opp_follower")
        self.assertEqual(self.actions(destroy)["actions"][0]["action_type"],
                         "destroy_opp_follower")

    def test_complex_needs_llm(self):
        # Step22: choose-one/複製已支援（第一選項近似），改驗新語意；
        # 具名衍生物身材未知仍標 needs_llm。
        c = compile_with_local_heuristic(
            "選擇1個模式：抽取2張卡片，或破壞1個敵方從者。")
        self.assertFalse(c["needs_llm"])
        self.assertEqual([b["choose_group"] for b in c["branches"]], [1, 1])
        copied = compile_with_local_heuristic("入場曲 將這張卡複製到手牌。")
        self.assertFalse(copied["needs_llm"])
        unknown = compile_with_local_heuristic("召喚1個「鋼鐵巨像」。")
        self.assertTrue(unknown["needs_llm"])

    def test_evo_text_branch_and_coverage(self):
        card = {"name": "測試卡", "type": "follower",
                "skill_text": "入場曲 抽取1張卡片。",
                "evo_skill_text": "給予敵方主戰者2點傷害。"}
        c = compile_card_rule_based(card)
        triggers = [br["trigger"] for br in c["branches"]]
        self.assertEqual(triggers, ["fanfare", "evolve"])
        cov = effects_coverage([
            {"skill_text": "守護 入場曲 抽取1張卡片。"},
            {"skill_text": "選擇1個模式：抽取2張卡片。"},
            {"skill_text": ""},
        ])
        self.assertEqual(cov["with_text"], 2)
        self.assertEqual(cov["fully_parsed"], 1)
        self.assertEqual(cov["needs_llm"], 1)
        self.assertAlmostEqual(cov["coverage"], 0.5)


class TestBeliefSanitize(unittest.TestCase):
    def setUp(self):
        cards = [make_card(i, class_id=2) for i in range(1, 21)]
        cards.append(make_card(900, class_id=2, is_token=True))
        cards.append(make_card(901, class_id=0, deck_enabled_num=1))
        self.db = make_db(cards)

    def test_sanitize_archetypes(self):
        raw = {"2": [
            {"name": "種子構築", "prior": 0.65,
             "deck_ids": ["1"] * 28 + ["101303"] * 3 + ["900"] * 2
             + ["901"] * 3 + ["2"] * 3},
            {"name": "全假構築", "prior": 0.35,
             "deck_ids": ["101303"] * 40},
        ]}
        clean, warnings = sanitize_archetypes(raw, self.db)
        self.assertEqual(len(clean["2"]), 1)
        arch = clean["2"][0]
        cnt = Counter(arch["deck_ids"])
        self.assertEqual(cnt["1"], 3)
        self.assertEqual(cnt["901"], 1)
        self.assertNotIn("900", cnt)
        self.assertNotIn("101303", cnt)
        self.assertLess(arch["prior"], 0.65)
        self.assertLess(arch["completeness"], 1.0)
        self.assertTrue(warnings)

    def test_tracker_uses_sanitized_and_skips_tokens(self):
        tracker = OpponentBeliefTracker.__new__(OpponentBeliefTracker)
        tracker.db = self.db
        tracker.all_archetypes, _ = sanitize_archetypes(
            {"2": [{"name": "A", "prior": 1.0,
                    "deck_ids": ["1"] * 28 + ["2"] * 3}]}, self.db)
        tracker.active_class_id = "2"
        tracker.exposed_cards = Counter()
        tracker.known_hand_tokens = []
        tracker._prev_board_counter = Counter()
        tracker.record_opponent_card("900")  # token 不記錄
        self.assertEqual(sum(tracker.exposed_cards.values()), 0)
        tracker.record_opponent_card("1")
        posts = tracker.get_posteriors()
        self.assertEqual(len(posts), 1)
        pool = tracker.sample_hidden_pool()
        self.assertGreaterEqual(len(pool), 39)
        self.assertTrue(all(is_deck_card(c) for c in pool))


def synthetic_card(art_color, border_color):
    img = Image.new("RGB", (200, 280), border_color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([36, 61, 164, 212], fill=art_color)
    draw.ellipse([70, 90, 130, 170], fill=(255, 255, 255))
    return img


class TestIdentifyMargin(unittest.TestCase):
    def make_identify_db(self, entries):
        db = make_db([make_card(cid) for cid, _ in entries])
        import imagehash
        db.hash_index = [
            (cid, imagehash.hex_to_hash(compute_art_phash(img)),
             db.cards[cid]) for cid, img in entries]
        return db

    def test_clear_match(self):
        target = synthetic_card((20, 20, 20), (0, 0, 0))
        other = Image.new("RGB", (200, 280), (0, 0, 0))
        draw = ImageDraw.Draw(other)
        for x in range(0, 200, 25):
            draw.rectangle([x, 0, x + 12, 280], fill=(255, 255, 255))
        db = self.make_identify_db([("a", target), ("b", other)])
        shot = synthetic_card((20, 20, 20), (240, 240, 240))
        found = db.identify_crop_detailed(np.asarray(shot))
        self.assertIsNotNone(found)
        self.assertEqual(found["card"]["id"], "a")
        self.assertGreaterEqual(found["margin"], 3)

    def test_ambiguous_identical_art_unknown(self):
        img = synthetic_card((200, 30, 30), (0, 0, 0))
        db = self.make_identify_db([("a", img), ("b", img)])
        self.assertIsNone(db.identify_crop(np.asarray(img)))

    def test_far_unknown(self):
        target = synthetic_card((200, 30, 30), (0, 0, 0))
        db = self.make_identify_db([("a", target)])
        alien = Image.new("RGB", (200, 280), (128, 128, 128))
        self.assertIsNone(db.identify_crop(np.asarray(alien),
                                           max_dist=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
