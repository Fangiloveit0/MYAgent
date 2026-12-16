import pathlib, sys, unittest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sv_ai_v2"))
from reward_system import training_value_target, TRAINING_TARGET_MODE
import shared_model as sm

class SearchTeacherDirectionTest(unittest.TestCase):
    def test_outcome_only(self):
        self.assertEqual(TRAINING_TARGET_MODE, "outcome_only")
        self.assertEqual(training_value_target(0, 0), 1.0)
        self.assertEqual(training_value_target(0, 1), -1.0)
        self.assertEqual(training_value_target(-1, 0), -1.0)
        self.assertEqual(training_value_target(-1, 1), -1.0)
    def test_search_is_primary_teacher(self):
        self.assertGreaterEqual(sm.SEARCH_DISTILL_RATE, 0.02)
        self.assertGreaterEqual(sm.SEARCH_DISTILL_MIX, 0.75)
        self.assertLessEqual(sm.TEACHER_DISTILL_START, 0.05)
        self.assertEqual(sm.TEACHER_DISTILL_FLOOR, 0.0)
    def test_all_training_paths_use_outcome_only(self):
        for fn in ("shared_model.py", "module_4_brain.py", "parallel_training.py"):
            src = (ROOT / "sv_ai_v2" / fn).read_text(encoding="utf-8", errors="ignore")
            self.assertIn("training_value_target(env.winner, player)", src, fn)
            self.assertNotIn("value_target(env.winner, player, shaping", src, fn)
if __name__ == "__main__":
    unittest.main()
