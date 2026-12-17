"""線KD255：buffer 上限調整（Nai 核准）。

每輪 4096->8192、buffer 32768->65536、針對性載入
8192->16384。守衛：四處預設一致、planned steps 恰
打滿 64 步封頂（replay ratio 1.0）、樣本壽命約 8 輪、
契約 BUFFER_SCHEMA=2 不動。
"""
import ast
import inspect
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import shared_model as sm  # noqa: E402


class TestLineKD255(unittest.TestCase):
    def test_buffer_constants(self):
        self.assertEqual(sm.BUFFER_MAX_SAMPLES, 65536)
        self.assertEqual(sm.DEFAULT_SAMPLES_PER_ROUND, 8192)
        self.assertEqual(sm.BUFFER_SCHEMA, 2)
        # 壽命 = 上限/每輪 = 8 輪（與調整前相同）
        self.assertEqual(
            sm.BUFFER_MAX_SAMPLES // sm.DEFAULT_SAMPLES_PER_ROUND, 8)

    def test_planned_steps_hits_cap_exactly(self):
        # 8192/128 = 64，恰打滿封頂、ratio 維持 1.0
        self.assertEqual(sm.planned_train_steps(8192, 128), 128)
        self.assertEqual(sm.SANDBOX_MAX_TRAIN_STEPS, 64)
        self.assertEqual(sm.planned_train_steps(4096, 128), 64)

    def test_ladder_defaults(self):
        import ladder_sandbox as ls
        for fn in (ls.run_round, ls.run_sandbox):
            default = inspect.signature(fn).parameters[
                "training_samples_per_round"].default
            self.assertEqual(default, 8192, fn.__name__)
            self.assertEqual(default, sm.DEFAULT_SAMPLES_PER_ROUND)

    def test_targeted_load_default(self):
        # module_4_brain 需 torch（此環境無），以 AST 讀
        # train_offline_v2 簽名預設值，不 import 本體。
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "module_4_brain.py")
        tree = ast.parse(open(path, encoding="utf-8").read())
        fn = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "train_offline_v2")
        args = fn.args.args
        defaults = dict(zip(
            [a.arg for a in args[len(args) - len(fn.args.defaults):]],
            fn.args.defaults))
        self.assertEqual(
            ast.literal_eval(defaults["sandbox_buffer_max_samples"]),
            16384)


if __name__ == "__main__":
    unittest.main()
