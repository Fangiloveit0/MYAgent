import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sv_ai_v2"))
from module_2_simulator import _amulet_identity_features
from config import ITEM_DIM, GLOBAL_DIM, ACTION_SIZE

class TestAmuletIdentity(unittest.TestCase):
    def test_contract_unchanged(self):
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM, ITEM_DIM), (246, 32, 24))
    def test_identity_stable_distinct(self):
        a = _amulet_identity_features({"id": 101, "name": "A"})
        b = _amulet_identity_features({"id": 101, "name": "A"})
        c = _amulet_identity_features({"id": 202, "name": "B"})
        self.assertEqual(a, b); self.assertNotEqual(a[0], c[0])
    def test_preview_and_engage(self):
        card = {"id": 1, "effects_v2": {"branches": [
            {"trigger": "last_words", "actions": [{"type": "summon"}]},
            {"trigger": "act", "cost": 1}]}}
        _, preview, engage = _amulet_identity_features(card)
        self.assertEqual(preview, 0.8); self.assertAlmostEqual(engage, 0.5)
    def test_empty(self):
        self.assertEqual(_amulet_identity_features({}), (0.0, 0.0, 0.0))

if __name__ == "__main__":
    unittest.main()
