import base64
import json
import os
import pickle
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
import numpy as np
import llm_probe_export as probe
from module_2_simulator import SVHeadlessEnv


def _card(name, cost=1, atk=1, hp=1, **kw):
    c = {"card_id": kw.pop("card_id", 101101), "name": name,
         "cost": cost, "atk": atk, "hp": hp, "type": "follower",
         "class_id": 2, "keywords": [], "effects": {},
         "skill_text": kw.pop("skill_text", "")}
    c.update(kw)
    return c


def _env():
    deck = [_card(f"C{i}") for i in range(40)]
    env = SVHeadlessEnv(list(deck), list(deck), seed=7)
    return env


class TestLlmProbeExport(unittest.TestCase):
    def setUp(self):
        probe._counts_cache.clear()
        self._old = {k: os.environ.get(k) for k in
                     ("SV_LLM_PROBE_EXPORT", "SV_LLM_PROBE_PER_STRATUM")}
        os.environ.pop("SV_LLM_PROBE_EXPORT", None)
        os.environ.pop("SV_LLM_PROBE_PER_STRATUM", None)

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _args(self, env):
        mask = np.asarray(env.get_legal_mask(), dtype=float)
        logits = np.zeros(len(mask))
        legal = [a for a in range(len(mask)) if mask[a] > 0]
        logits[legal[0]] = 1.0
        pi = np.where(mask > 0, 1.0, 0.0)
        pi = pi / pi.sum()
        return mask, logits, pi, legal[0]

    def test_disabled_is_noop(self):
        env = _env()
        mask, logits, pi, action = self._args(env)
        self.assertFalse(probe.maybe_export_position(
            env, env.active, mask, logits, pi, action))

    def test_export_record_and_pickle_roundtrip(self):
        env = _env()
        mask, logits, pi, action = self._args(env)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "probe.jsonl")
            os.environ["SV_LLM_PROBE_EXPORT"] = path
            self.assertTrue(probe.maybe_export_position(
                env, env.active, mask, logits, pi, action,
                meta={"slug": "test"}))
            rec = json.loads(open(path, encoding="utf-8").readline())
        self.assertEqual(rec["model_argmax"], action)
        self.assertTrue(rec["legal_actions"])
        self.assertTrue(all("label" in a and "pi" in a
                            for a in rec["legal_actions"]))
        self.assertEqual(rec["opp_hand_count"],
                         len(env.hands[1 - env.active]))
        restored = pickle.loads(base64.b64decode(rec["env_pickle_b64"]))
        self.assertEqual(restored.turn, env.turn)
        self.assertEqual(len(restored.hands[env.active]),
                         len(env.hands[env.active]))

    def test_quota_per_stratum(self):
        env = _env()
        mask, logits, pi, action = self._args(env)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "probe.jsonl")
            os.environ["SV_LLM_PROBE_EXPORT"] = path
            os.environ["SV_LLM_PROBE_PER_STRATUM"] = "1"
            self.assertTrue(probe.maybe_export_position(
                env, env.active, mask, logits, pi, action))
            self.assertFalse(probe.maybe_export_position(
                env, env.active, mask, logits, pi, action))
            self.assertEqual(
                len(open(path, encoding="utf-8").readlines()), 1)

    def test_classify_priority(self):
        env = _env()
        actor = env.active
        self.assertEqual(probe.classify_stratum(
            env, actor, [0, 158], lethal_line=[0]), "near_lethal")
        self.assertEqual(probe.classify_stratum(
            env, actor, [117, 158]), "evolve")
        env.hands[actor] = [_card("融合卡", skill_text="融合：")]
        env.hp[1 - actor] = 20
        env.boards[actor] = []
        self.assertEqual(probe.classify_stratum(
            env, actor, [0, 158]), "hold")


if __name__ == "__main__":
    unittest.main()
