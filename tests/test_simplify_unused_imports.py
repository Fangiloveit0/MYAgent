"""簡化守門：sv_ai_v2 模組不得留未用 import（AST 靜態檢查）。"""
import ast
import collections
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "sv_ai_v2"


class TestNoUnusedImports(unittest.TestCase):
    def test_no_unused_top_level_imports(self):
        bad = []
        for p in sorted(ROOT.glob("*.py")):
            src = p.read_text(errors="ignore")
            counts = collections.Counter(
                re.findall(r"[A-Za-z_][A-Za-z0-9_]*", src))
            for node in ast.parse(src).body:
                if isinstance(node, ast.Import):
                    names = [(a.asname or a.name).split(".")[0]
                             for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [a.asname or a.name for a in node.names
                             if a.name != "*"]
                else:
                    continue
                for name in names:
                    if counts[name] == 1:
                        bad.append(f"{p.name}:{node.lineno} {name}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
