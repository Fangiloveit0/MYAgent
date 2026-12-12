"""Step 3 測試：爬蟲解析 / pHash 一致性 / 訓練強化 / ISMCTS 批次 / 動態格子。

執行：python3 tests/test_step3.py（在 step3/ 目錄下）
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

import config  # noqa: E402
from module_1_database import (  # noqa: E402
    CardDatabase, card_image_url, compute_art_phash, crop_art_region,
    extract_card_items, is_card_payload_url, parse_raw_card,
)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from module_4_brain import (  # noqa: E402
    TacticalBrainV2, build_random_decks, evaluate_states_batch,
    load_archetype_decks, reward_shaping, run_parallel_determinized_trees,
    run_single_determinized_tree, sanitize_deck_ids, shaped_return,
)


def make_card(cid="1", **kw):
    card = {"id": str(cid), "name": f"card{cid}", "class_id": 0, "cost": 1,
            "atk": 2, "hp": 2, "type": "follower", "target": "none",
            "keywords": [], "effects": {}}
    card.update(kw)
    return card


def make_db(cards):
    db = CardDatabase.__new__(CardDatabase)
    db.db_path = "/nonexistent/cards.json"
    db.cards = {c["id"]: c for c in cards}
    db.hash_index = []
    return db


class TestCrawlerParsing(unittest.TestCase):
    def test_extract_shapes(self):
        item = {"card_id": 1}
        self.assertEqual(extract_card_items([item]), [item])
        self.assertEqual(extract_card_items({"cards": [item]}), [item])
        self.assertEqual(
            extract_card_items({"data": {"cards": [item]}}), [item])
        self.assertEqual(extract_card_items({"data": [item]}), [item])
        self.assertEqual(
            extract_card_items({"data": {"deck": {"cards": [item]}}}),
            [item])
        self.assertEqual(extract_card_items({"data": []}), [])
        self.assertEqual(extract_card_items(None), [])
        self.assertEqual(extract_card_items({"cards": "nope"}), [])

    def test_payload_url_filter(self):
        self.assertTrue(is_card_payload_url(
            "https://shadowverse-wb.com/api/cards?page=1",
            "application/json"))
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/api/cards", "text/html"))
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/assets/card.png",
            "application/json"))
        self.assertFalse(is_card_payload_url(
            "https://shadowverse-wb.com/api/decks", "application/json"))

    def test_parse_legacy_portal_fixture(self):
        raw = {"card_id": 100011010, "card_name": "測試從者",
               "char_type": 1, "clan": 2, "cost": 3, "atk": 3, "life": 4,
               "skill_disc": "疾馳 入場曲 抽取1張卡片。",
               "evo_skill_disc": ""}
        card = parse_raw_card(raw, "abcd")
        self.assertEqual(card["id"], "100011010")
        self.assertEqual(card["name"], "測試從者")
        self.assertEqual(card["class_id"], 2)
        self.assertEqual(card["hp"], 4)
        self.assertEqual(card["type"], "follower")
        self.assertEqual(card["phash"], "abcd")
        self.assertIn("storm", card["keywords"])
        self.assertEqual(card["effects"]["draw"], 1)

    def test_parse_aliases_and_types(self):
        amulet = parse_raw_card({"id": "9", "name": "護符", "char_type": 3,
                                 "class_id": 6, "cost": "2", "hp": 5})
        self.assertEqual(amulet["type"], "amulet")
        self.assertEqual(amulet["cost"], 2)
        spell = parse_raw_card({"id": "10", "type": "spell", "cost": 1})
        self.assertEqual(spell["type"], "spell")
        self.assertIsNone(parse_raw_card({"card_name": "無 id"}))
        self.assertIsNone(parse_raw_card("not a dict"))

    def test_image_url_not_guessed(self):
        self.assertEqual(card_image_url({"card_id": 1}), "")
        self.assertEqual(
            card_image_url({"card_image_url": "https://x.example/c.png"}),
            "https://x.example/c.png")


def synthetic_card(center_color, border_color):
    img = Image.new("RGB", (200, 280), border_color)
    draw = ImageDraw.Draw(img)
    # 中央插畫區（ART_CROP 內）畫固定圖案，邊框區依參數變化
    # 插畫填滿 ART_CROP 區域（36,61)-(164,212)，邊框僅在裁切外
    draw.rectangle([36, 61, 164, 212], fill=center_color)
    draw.ellipse([70, 95, 130, 175], fill=(255, 255, 255))
    draw.rectangle([36, 150, 164, 180], fill=(20, 20, 20))
    return img


class TestPhashConsistency(unittest.TestCase):
    def test_same_art_different_border_matches(self):
        a = synthetic_card((200, 30, 30), (0, 0, 0))
        b = synthetic_card((200, 30, 30), (250, 250, 250))
        ha = compute_art_phash(a)
        hb = compute_art_phash(b)
        import imagehash
        dist = imagehash.hex_to_hash(ha) - imagehash.hex_to_hash(hb)
        self.assertLessEqual(dist, 4)

    def test_identify_crop_uses_art_crop(self):
        target = synthetic_card((200, 30, 30), (0, 0, 0))
        # Step 6: 原 (30,30,200) 與目標灰階 pHash 完全相同（真歧義，
        # margin 檢查會回 unknown）；改高亮度綠使插畫可區分，
        # 保留本測試「裁切一致性」意圖。
        other = synthetic_card((30, 220, 30), (0, 0, 0))
        db = make_db([make_card("a"), make_card("b")])
        import imagehash
        db.hash_index = [
            ("a", imagehash.hex_to_hash(compute_art_phash(target)),
             db.cards["a"]),
            ("b", imagehash.hex_to_hash(compute_art_phash(other)),
             db.cards["b"]),
        ]
        # 實戰裁切：同插畫、不同邊框（費用/攻防框差異模擬）
        shot = synthetic_card((200, 30, 30), (240, 240, 240))
        bgr = np.asarray(shot)  # stub cvtColor 為 identity
        found = db.identify_crop(bgr)
        self.assertIsNotNone(found)
        self.assertEqual(found["id"], "a")

    def test_crop_region_fractions(self):
        img = Image.new("RGB", (100, 100))
        cropped = crop_art_region(img)
        self.assertEqual(cropped.size, (64, 54))


class TestTrainingDecks(unittest.TestCase):
    def setUp(self):
        self.db = make_db(
            [make_card(i, class_id=i % 3) for i in range(30)])

    def test_sanitize_caps_and_fills(self):
        cards, warnings = sanitize_deck_ids(
            ["0"] * 28 + ["1"] * 3 + ["999"], self.db, class_id=0)
        self.assertEqual(len(cards), 40)
        from collections import Counter
        self.assertLessEqual(max(Counter(c["id"] for c in cards).values()), 3)
        self.assertTrue(any("截斷" in w for w in warnings))
        self.assertTrue(any("未知" in w for w in warnings))

    def test_load_archetypes_seed_like(self):
        data = {"2": [{"name": "種子構築", "prior": 0.65,
                       "deck_ids": ["1"] * 3 + ["2"] * 28}]}
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name
        decks, warnings = load_archetype_decks(self.db, path)
        self.assertEqual(len(decks), 1)
        self.assertEqual(len(decks[0]), 40)
        from collections import Counter
        self.assertLessEqual(
            max(Counter(c["id"] for c in decks[0]).values()), 3)
        self.assertTrue(warnings)

    def test_load_archetypes_missing_fallback(self):
        decks, warnings = load_archetype_decks(self.db, "/nope/meta.json")
        self.assertEqual(decks, [])
        self.assertTrue(warnings)

    def test_random_decks_respect_cap(self):
        decks = build_random_decks(self.db, num_decks=3,
                                   rng=random.Random(7))
        self.assertEqual(len(decks), 3)
        from collections import Counter
        for deck in decks:
            self.assertEqual(len(deck), 40)
            self.assertLessEqual(
                max(Counter(c["id"] for c in deck).values()), 3)

    def test_reward_shaping(self):
        deck = [make_card(i) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck))
        self.assertAlmostEqual(reward_shaping(env, 0), 0.0, places=6)
        env.hp[0], env.hp[1] = 20, 5
        env.boards[0] = [Follower(make_card("x", atk=5, hp=5),
                                   summon_sick=False)]
        self.assertGreater(reward_shaping(env, 0), 0)
        self.assertLess(reward_shaping(env, 1), 0)
        self.assertLessEqual(abs(reward_shaping(env, 0)), 0.15)
        self.assertGreater(shaped_return(1.0, env, 0),
                           shaped_return(-1.0, env, 0))
        self.assertLessEqual(shaped_return(1.0, env, 0), 1.0)
        self.assertGreaterEqual(shaped_return(-1.0, env, 1), -1.0)


def fake_evaluator_factory(calls=None):
    """確定性假評估器：logits/value 由狀態內容決定。"""
    def evaluator(states):
        if calls is not None:
            calls.append(len(states))
        logits = np.zeros((len(states), config.ACTION_SIZE),
                          dtype=np.float32)
        values = np.zeros(len(states), dtype=np.float32)
        for i, (g, hm, mb, ob) in enumerate(states):
            seed = float(g.sum() + hm.sum() + mb.sum() + ob.sum())
            rng = np.random.RandomState(int(abs(seed) * 1000) % (2 ** 31))
            logits[i] = rng.randn(config.ACTION_SIZE).astype(np.float32)
            values[i] = np.tanh(seed)
        return logits, values
    return evaluator


class TestBatchInference(unittest.TestCase):
    def setUp(self):
        self.db = make_db([make_card(i) for i in range(20)])
        deck = [make_card(i % 20) for i in range(40)]
        self.env = SVHeadlessEnv(list(deck), list(deck))
        self.pool = [make_card(i % 20) for i in range(20)]

    def test_evaluate_batch_single_forward(self):
        seen = {}

        def forward(stacked):
            seen["shapes"] = [a.shape for a in stacked]
            batch = stacked[0].shape[0]
            return (np.zeros((batch, config.ACTION_SIZE), dtype=np.float32),
                    np.zeros(batch, dtype=np.float32))

        state = self.env.encode_structured_state(self.db)
        logits, values = evaluate_states_batch(forward, [state] * 8)
        self.assertEqual(logits.shape, (8, config.ACTION_SIZE))
        self.assertEqual(values.shape, (8,))
        self.assertEqual(seen["shapes"][0], (8, config.GLOBAL_DIM))
        self.assertEqual(seen["shapes"][1], (8, 9, 16))
        self.assertEqual(seen["shapes"][2], (8, 5, 16))

        calls = []
        logits, values = evaluate_states_batch(
            lambda s: calls.append(1), [])
        self.assertEqual(calls, [])
        self.assertEqual(logits.shape, (0, config.ACTION_SIZE))

    def test_parallel_matches_sequential(self):
        pools = [list(self.pool) for _ in range(4)]
        random.seed(42)
        sequential = [
            run_single_determinized_tree(
                self.env, None, self.db, "cpu", list(pool), sims=15,
                evaluator=fake_evaluator_factory())
            for pool in pools]
        calls = []
        random.seed(42)
        parallel = run_parallel_determinized_trees(
            self.env, None, self.db, "cpu", [list(p) for p in pools],
            sims=15, evaluator=fake_evaluator_factory(calls))
        self.assertEqual(len(parallel), 4)
        for (pi_s, v_s), (pi_p, v_p) in zip(sequential, parallel):
            np.testing.assert_allclose(pi_s, pi_p, atol=1e-6)
            self.assertAlmostEqual(v_s, v_p, places=6)
        # 批次證據：至少一輪 batch>1，且不超過樹數
        self.assertTrue(any(c > 1 for c in calls))
        self.assertLessEqual(max(calls), 4)

    def test_plan_turn_safe_draw_truncation_and_board_boxes(self):
        draw_card = make_card("d", cost=1, type="spell",
                              effects={"draw": 1})
        env = SVHeadlessEnv([make_card(i) for i in range(40)],
                            [make_card(i) for i in range(40)])
        env.hands[0] = [draw_card]
        env.cur_pp[0] = 5
        env.boards[0] = []
        env.boards[1] = []

        brain = TacticalBrainV2.__new__(TacticalBrainV2)
        brain.db = self.db
        brain.device = "cpu"
        brain.model = None

        class Belief:
            def sample_hidden_pool(self):
                return [make_card(i % 20) for i in range(20)]

        def evaluator(states):
            logits = np.full((len(states), config.ACTION_SIZE), -10.0,
                             dtype=np.float32)
            logits[:, 0] = 10.0  # 打出手牌 0（抽牌卡）
            return logits, np.zeros(len(states), dtype=np.float32)

        actions, win_prob = brain.plan_turn_safe(
            env, Belief(), num_trees=4, evaluator=evaluator)
        self.assertEqual(len(actions), 1)
        self.assertIn("抽牌後重算", actions[0]["label"])


class TestDynamicBoardBoxes(unittest.TestCase):
    def setUp(self):
        deck = [make_card(i) for i in range(40)]
        self.env = SVHeadlessEnv(list(deck), list(deck))
        self.env.boards[0] = [Follower(make_card("a"), summon_sick=False)]
        self.env.boards[1] = [Follower(make_card("b"), summon_sick=False),
                              Follower(make_card("c"), summon_sick=False)]
        self.dynamic = {"my": [(0.40, 0.44, 0.50, 0.65)],
                        "opp": [(0.30, 0.24, 0.40, 0.43),
                                (0.41, 0.24, 0.51, 0.43)]}

    def test_evolve_uses_dynamic_box(self):
        info = self.env.describe_action(
            117, dynamic_board_boxes=self.dynamic)
        self.assertEqual(info["box"], (0.40, 0.44, 0.50, 0.65))

    def test_attack_target_uses_dynamic_box(self):
        # 攻擊者 0 -> 敵第 2 格：127 + 0*6 + 2
        info = self.env.describe_action(
            129, dynamic_board_boxes=self.dynamic)
        self.assertEqual(info["box"], (0.40, 0.44, 0.50, 0.65))
        self.assertEqual(info["target_box"], (0.41, 0.24, 0.51, 0.43))

    def test_play_target_uses_dynamic_box(self):
        self.env.hands[0] = [make_card("s", type="spell",
                                       target="opp_follower")]
        info = self.env.describe_action(
            0 * 13 + 3, dynamic_board_boxes=self.dynamic)  # 敵第 2 格
        self.assertEqual(info["target_box"], (0.41, 0.24, 0.51, 0.43))

    def test_fallback_infers_centered_boxes(self):
        # 無動態資料、我方 1 隻：應推算置中格子而非滿額模板第 1 格
        info = self.env.describe_action(117)
        expected = config.board_slot_boxes(1, "my")[0]
        self.assertEqual(info["box"], expected)
        self.assertNotEqual(info["box"], config.ROI_MAP["my_board_slots"][0])

    def test_tuple_form_accepted(self):
        info = self.env.describe_action(
            122, dynamic_board_boxes=(self.dynamic["my"],
                                      self.dynamic["opp"]))
        self.assertEqual(info["box"], (0.40, 0.44, 0.50, 0.65))


class TestContractsUnchanged(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(config.ACTION_SIZE, 160)
        self.assertEqual(config.GLOBAL_DIM, 18)
        self.assertEqual(config.MAX_HAND, 9)
        self.assertEqual(config.MAX_BOARD, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
