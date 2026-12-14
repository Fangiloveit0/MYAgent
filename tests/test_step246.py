import json
import sys
import unittest

sys.path.insert(0, "sv_ai_v2")


class TestStep246(unittest.TestCase):
    def test_all_override_action_fields_valid(self):
        from compile_effects_llm import _OVERRIDE_ACTION_FIELDS
        with open("sv_ai_v2/effect_overrides.json", encoding="utf-8") as f:
            ov = json.load(f)
        used = set()

        def walk(o):
            if isinstance(o, dict):
                if "action_type" in o:
                    used.update(o)
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(ov)
        self.assertEqual(used - _OVERRIDE_ACTION_FIELDS, set())


if __name__ == "__main__":
    unittest.main()
