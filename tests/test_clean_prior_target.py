import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import alphazero_search as az

class CleanPriorTarget(unittest.TestCase):
    def test_node_defaults_clean_to_prior(self):
        self.assertEqual(az._Node(0.3).clean_prior, 0.3)
        n = az._Node(0.8, 0.1)
        self.assertEqual((n.prior, n.clean_prior), (0.8, 0.1))

    def test_clean_priors_have_no_dirichlet(self):
        logits = np.zeros(246); logits[3] = 2.0
        legal = list(range(20))
        a = az._clean_priors(logits, legal)
        b = az._clean_priors(logits, legal)
        self.assertEqual(a, b)  # deterministic, no noise draw
        self.assertAlmostEqual(sum(a), 1.0)
        self.assertGreater(a[3], 0.25)

    def test_gumbel_pi_uses_clean_not_noisy(self):
        # unvisited actions: completed Q all v_mix, pi' prop. to prior.
        # A lucky Dirichlet draw must not leak into the target.
        clean = [0.7, 0.2, 0.1]
        noisy = [0.55, 0.15, 0.30]
        pi_clean = az.gumbel_improved_policy(clean, [0,0,0], [0,0,0], root_value=0.0)
        pi_noisy = az.gumbel_improved_policy(noisy, [0,0,0], [0,0,0], root_value=0.0)
        self.assertAlmostEqual(float(pi_clean[2]), 0.1, places=6)
        self.assertGreater(float(pi_noisy[2]), 0.25)

if __name__ == "__main__":
    unittest.main()
