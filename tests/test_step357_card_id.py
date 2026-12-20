import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import card_vocab as cv
import shared_model as sm
from parallel_arms import KNOB_OPTIONS, knob_by_key, format_compare_eval


def _sample(ids=None):
    g = np.zeros(47, np.float32)
    hand = np.zeros((9, 24), np.float32); hand[0, 3] = 1
    my = np.zeros((5, 24), np.float32)
    opp = np.zeros((5, 24), np.float32)
    state = (g, hand, my, opp) if ids is None else (
        g, hand, my, opp, np.asarray(ids, np.int16))
    pi = np.zeros(246, np.float32); pi[158] = 1
    return (state, pi, 1.0, 158)


class VocabTest(unittest.TestCase):
    def test_frozen_vocab_real_counts(self):
        v = cv.load_vocab()
        self.assertTrue(v["ok"])
        self.assertEqual(v["card_count"], 544)
        self.assertEqual(v["vocab_size"], 546)
        self.assertEqual(v["hash"], v["stored_hash"])
        self.assertEqual(min(v["mapping"].values()), 2)

    def test_card_index_unknown_low_confidence_name(self):
        self.assertGreater(cv.card_index({"id": "10001210"}), 1)
        self.assertEqual(cv.card_index({"id": "99999999"}), 1)
        self.assertEqual(cv.card_index(
            {"id": "10001210", "id_confidence": "low"}), 1)
        self.assertEqual(cv.card_index({"name": "偵探的放大鏡"}),
                         cv.card_index({"id": "10001210"}))
        self.assertEqual(cv.card_index(
            {"id": "99999999", "original_card_id": "10001210"}),
            cv.card_index({"id": "10001210"}))

    def test_append_only(self):
        existing = {"mapping": {"10001210": 2}, "names": {}}
        out = cv.generate_vocab(existing=existing)
        self.assertEqual(out["mapping"]["10001210"], 2)
        self.assertGreater(out["card_count"], 500)

    def test_mask_and_dropout(self):
        ids = np.array([[0, 5, 9, 1] + [0] * 15])
        masked = cv.mask_card_ids(ids, False)
        self.assertEqual(masked[0, :4].tolist(), [0, 1, 1, 1])
        rng = np.random.default_rng(0)
        dropped = cv.mask_card_ids(
            np.tile(np.arange(2, 21), (200, 1)), True, rng=rng,
            item_dropout=0.05, sample_dropout=0.05)
        frac = float((dropped == 1).mean())
        self.assertTrue(0.05 < frac < 0.16, frac)
        self.assertAlmostEqual(cv.unknown_rate(
            np.array([[0, 1, 5]])), 0.5)


class BufferTest(unittest.TestCase):
    def test_schema4_roundtrip_and_old_rejected(self):
        self.assertEqual(sm.BUFFER_SCHEMA, 4)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "buf.npz")
            ids = [0] * 19; ids[0] = 42
            info = sm.append_training_samples(
                [_sample(ids)], path=path)
            self.assertTrue(info["ok"], info)
            arrays, meta = sm.load_buffer_arrays(path=path)
            self.assertEqual(arrays["card_ids"].dtype, np.int16)
            self.assertEqual(int(arrays["card_ids"][0, 0]), 42)
            samples, _ = sm.load_training_samples(path=path)
            self.assertEqual(len(samples[0][0]), 5)
            # 舊 schema3 拒讀
            old = dict(arrays)
            np.savez(path, meta=np.asarray(json.dumps(
                {"schema": 3, "cumulative_added": 1})), **old)
            self.assertIsNone(sm.load_buffer_arrays(path=path))

    def test_old_4tuple_sample_synthesizes_unknown(self):
        arrays = sm._samples_to_arrays([_sample()])
        self.assertEqual(int(arrays["card_ids"][0, 0]), 1)
        self.assertEqual(int(arrays["card_ids"][0, 1]), 0)


class KnobMonitorTest(unittest.TestCase):
    def test_knob_first_and_defaults(self):
        self.assertEqual(KNOB_OPTIONS[1][0], "card_id")
        self.assertEqual(knob_by_key("card_id")["env"],
                         {"SV_CARD_ID": "1"})
        self.assertEqual(sm.EVO_ORDER_RELABEL, 1.0)
        self.assertEqual(sm.LETHAL_PI_EPS, 0.1)
        self.assertEqual(sm.SEARCH_EVO_MULT, 1.0)

    def test_monitor_and_masked_three_numbers(self):
        text = sm.format_search_distill_monitor({
            "card_id_enabled": 1, "card_id_unknown_rate": 0.03,
            "card_id_residual_median": 0.8,
            "evo_order_relabel": 1.0, "evo_order_events": 2,
            "evo_order_relabeled": 2, "evo_order_lost_face": 5})
        self.assertIn("card_id=1(unknown率0.03,殘差norm中位0.8)",
                      text)
        self.assertIn("evo_order=1.0(事件2,重標2,少傷5)", text)
        def rec(wr):
            return {"ok": True, "train_total_steps": 1,
                    "opponents": {"heuristic": {
                        "winrate": wr, "outcomes": []}}}
        out = format_compare_eval(rec(0.45), rec(0.50),
                                  b_masked_record=rec(0.46))
        self.assertIn("masked 三數（啟發式）：A 45.0%／B 50.0%"
                      "／B-masked 46.0%", out)


try:
    import torch  # noqa
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "無 torch，模型全等測試 skip")
class ModelTest(unittest.TestCase):
    def test_step0_equality_and_missing_keys(self):
        os.environ["SV_CARD_ID"] = "1"
        from module_4_brain import SVAlphaNetV2, _state_dict_mismatch
        torch.manual_seed(0)
        model = SVAlphaNetV2().eval()
        g = torch.randn(2, 47)
        hand = torch.zeros(2, 9, 24); hand[:, 0, 3] = 1
        my = torch.zeros(2, 5, 24); opp = torch.zeros(2, 5, 24)
        ids_a = torch.zeros(2, 19, dtype=torch.long)
        ids_a[:, 0] = 1
        ids_b = ids_a.clone(); ids_b[:, 0] = 42
        with torch.no_grad():
            la, va = model(g, hand, my, opp, ids_a)
            lb, vb = model(g, hand, my, opp, ids_b)
        self.assertTrue(torch.equal(la, lb))
        self.assertTrue(torch.equal(va, vb))
        self.assertEqual(model.card_residual_norm_median(), 0.0)
        state = {k: v for k, v in model.state_dict().items()
                 if not k.startswith(("card_embedding.",
                                      "card_proj."))}
        self.assertIsNone(_state_dict_mismatch(model, state))
        # codebook 篩選 max cos <= 0.7、sd~1
        w = model.card_embedding.weight.detach()[2:]
        cos = torch.nn.functional.normalize(w, dim=1)
        sim = cos @ cos.T
        sim.fill_diagonal_(-1)
        self.assertLessEqual(float(sim.max()), 0.7 + 1e-6)
        self.assertTrue(0.8 < float(w.std()) < 1.2)


if __name__ == "__main__":
    unittest.main()
