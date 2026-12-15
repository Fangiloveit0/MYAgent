"""線CA255：ismcts_config 損壞/異常值載入稽核。"""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from ismcts_config import load_ismcts_config, save_ismcts_config

class TestCA255(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
    def _w(self, data):
        p = os.path.join(self.d, "c.json"); open(p, "wb").write(data); return p
    def test_bom_config_loads(self):
        p = self._w(b"\xef\xbb\xbf" + json.dumps(
            {"sims": 20, "target_ms": 300}).encode())
        cfg = load_ismcts_config(p)
        self.assertEqual(cfg["sims"], 20); self.assertEqual(cfg["target_ms"], 300.0)
    def test_source_sanitized_load_and_save(self):
        p = self._w(json.dumps({"sims": 20, "source": "a\nb\x1b[31m" + "x"*200}).encode())
        src = load_ismcts_config(p)["source"]
        self.assertLessEqual(len(src), 64); self.assertNotIn("\n", src); self.assertNotIn("\x1b", src)
        out = os.path.join(self.d, "o.json")
        save_ismcts_config({"sims": 20, "source": "y"*100000}, out)
        self.assertLess(os.path.getsize(out), 1000)
    def test_measured_huge_dropped(self):
        p = self._w(b'{"sims":20,"measured_ms":1e308}')
        self.assertNotIn("measured_ms", load_ismcts_config(p))
        out = os.path.join(self.d, "o.json")
        save_ismcts_config({"sims": 20, "measured_ms": 1e308}, out)
        self.assertNotIn("measured_ms", json.load(open(out)))
    def test_normal_roundtrip_unchanged(self):
        out = os.path.join(self.d, "o.json")
        save_ismcts_config({"sims": 32, "target_ms": 450, "source": "bench",
                            "measured_ms": 123.5}, out)
        cfg = load_ismcts_config(out)
        self.assertEqual(cfg, {"sims": 32, "target_ms": 450.0,
                               "source": "bench", "measured_ms": 123.5})

if __name__ == "__main__":
    unittest.main()
