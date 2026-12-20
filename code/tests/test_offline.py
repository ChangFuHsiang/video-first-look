"""CPU-only tests of everything that does not need the model. Run: python -m unittest discover -s tests"""
import math
import os
import random
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from egee import data as D  # noqa: E402
from egee import policies as P  # noqa: E402
from egee.checkpoints import find_checkpoints  # noqa: E402
from egee.probe import log_softmax, readout  # noqa: E402
from egee.report import write_report  # noqa: E402
from egee.signals import evidence, parse_answer  # noqa: E402


def ck(pos, types, pi, wait_rank=None):
    return {"pos": pos, "types": types, "piV": pi, "wait_rank": wait_rank, "massV": 1.0}


def item(ckpts, prior, answer="A"):
    return {"id": "x", "answer": answer, "ckpts": ckpts, "prior": prior,
            "E": evidence(ckpts[0]["piV"], prior)}


U = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}


def peak(L, p):
    rest = (1 - p) / 3
    return {k: (p if k == L else rest) for k in "ABCD"}


class TestCheckpoints(unittest.TestCase):
    def test_markers_para_budget(self):
        pieces = ["Let", " me", " see", ".\n\n", "Wait", ",", " no", ".", " But", " wait", " ok"] + ["x"] * 300
        ck_, sub = find_checkpoints(pieces, fixed_interval=128, budgets=(128, 256))
        by = {c["pos"]: c["types"] for c in ck_}
        self.assertEqual(ck_[0]["pos"], 0)
        self.assertEqual(ck_[-1]["types"], ["end"])
        self.assertEqual(ck_[-1]["pos"], len(pieces))
        self.assertIn("para", by[4])               # cut right after ".\n\n"
        self.assertIn("marker:Wait", by[4])        # cut before "Wait"
        self.assertIn("marker:But wait", by[8])    # " But wait" starts at token 8
        self.assertIn("budget128", by[128])
        self.assertIn("fixed128", by[256])
        waits = {c["pos"]: c["wait_rank"] for c in ck_ if c["wait_rank"]}
        self.assertEqual(waits, {4: 1, 8: 2})
        self.assertFalse(sub)

    def test_subsample_keeps_markers(self):
        pieces = (["a", ".\n\n"] * 200) + [" Wait", ","] + [" b"] * 50
        ck_, sub = find_checkpoints(pieces, max_ckpts=20)
        self.assertTrue(sub)
        self.assertLessEqual(len(ck_), 20 + 8)
        self.assertTrue(any("marker:Wait" in c["types"] for c in ck_))
        self.assertEqual([c["pos"] for c in ck_], sorted(c["pos"] for c in ck_))


class TestProbe(unittest.TestCase):
    def test_readout_sums_variants(self):
        logits = np.full(10, -10.0)
        logits[1], logits[2], logits[3] = 2.0, 2.0, 0.0   # 'A'=1, ' A'=2, 'B'=3
        lp, mass = readout(log_softmax(logits), {"A": [1, 2], "B": [3]})
        p = {k: math.exp(v) for k, v in lp.items()}
        self.assertAlmostEqual(sum(p.values()), 1.0, places=9)
        self.assertAlmostEqual(p["A"] / p["B"], 2 * math.exp(2), places=6)
        self.assertGreater(mass, 0.99)

    def test_parse(self):
        self.assertEqual(parse_answer("The answer is \\boxed{C}.", "ABCD"), "C")
        self.assertEqual(parse_answer("B. Ate the medicine", "ABCD"), "B")
        self.assertIsNone(parse_answer("no idea", "ABCD"))


class TestPolicies(unittest.TestCase):
    def setUp(self):
        # first look: confident A, supported by video (prior uniform -> E(A) > 0, E(C) < 0)
        self.it = item([
            ck(0, ["t0"], peak("A", 0.9)),
            ck(100, ["marker:Wait"], peak("A", 0.6), 1),
            ck(200, ["marker:Wait", "budget128"], peak("C", 0.97), 2),
            ck(300, ["marker:Wait"], peak("C", 0.98), 3),
            ck(400, ["end"], peak("C", 0.99)),
        ], U, answer="A")

    def test_baselines(self):
        self.assertEqual(P.always_think(self.it).answer, "C")
        self.assertEqual(P.no_think(self.it).answer, "A")
        r = P.deer(self.it, 0.95)
        self.assertEqual((r.answer, r.stop_pos), ("C", 200))
        r = P.relay_stage1(self.it, 0.95, scheme="wait")
        self.assertEqual((r.answer, r.stop_pos), ("C", 300))
        self.assertEqual(P.s2f(self.it, 2).stop_pos, 200)
        self.assertEqual(P.token_budget(self.it, 128).stop_pos, 200)
        self.assertEqual(P.videoauto_gate(self.it, 0.85).stop_pos, 0)
        self.assertEqual(P.videoauto_gate(self.it, 0.95).answer, "C")

    def test_egee_d3_reverts_unsupported_revision(self):
        # E(C) = log(0.033+.01) - log(.25+.01) < -1  -> C is not ok while A is protected
        r = P.egee(self.it, lam0=0.95, lam=0.95, lam_r=0.8, k=1, gamma0=0.0, eta=1.0)
        self.assertEqual(r.answer, "A")
        self.assertEqual(r.reason, "end+D3")
        self.assertEqual(r.stop_pos, 400)   # D2 refused to exit on C, D3 reverted at the end

    def test_egee_d1(self):
        r = P.egee(self.it, lam0=0.85, lam=0.95, lam_r=0.8, k=1, gamma0=0.0, eta=1.0)
        self.assertEqual((r.answer, r.stop_pos, r.reason), ("A", 0, "D1"))

    def test_d1_blocked_without_evidence(self):
        it = item(self.it["ckpts"], peak("A", 0.95))  # prior already as confident -> E(A) < 0
        r = P.egee(it, lam0=0.85, lam=0.95, lam_r=0.8, k=1, gamma0=0.0, eta=1.0)
        self.assertNotEqual(r.reason, "D1")
        self.assertEqual(r.answer, "C")              # not protected -> revision accepted

    def test_edge_cases_v6(self):
        r = P.egee(self.it, lam0=1.01, lam=1.01, lam_r=1.01, k=1, gamma0=0.0, eta=1.0)
        self.assertEqual((r.answer, r.stop_pos), (P.always_think(self.it).answer, 400))
        r = P.egee(self.it, lam0=1.01, lam=0.0, lam_r=1.01, k=1, gamma0=0.0, eta=1.0, scheme="all")
        self.assertEqual(r.stop_pos, 100)
        self.assertEqual(P.deer(self.it, 1.01).stop_pos, 400)

    def test_oracles(self):
        self.assertEqual(P.oracle_exit(self.it).stop_pos, 200)
        self.assertEqual(P.oracle_correct(self.it).answer, "A")
        self.assertEqual(P.oracle_revert(self.it).answer, "A")


class TestData(unittest.TestCase):
    def test_split_stratified(self):
        groups = {f"g{i}": [{"id": f"g{i}/{j}"} for j in range(30)] for i in range(5)}
        order = D._stratified_order(groups, random.Random(0))
        out = D._split(order, 100, 25)
        self.assertEqual(len(out), 100)
        self.assertEqual(sum(o["split"] == "dev" for o in out), 25)
        dev_groups = {o["id"].split("/")[0] for o in out if o["split"] == "dev"}
        self.assertEqual(len(dev_groups), 5)


def synthetic_logs(n=120, seed=0):
    """Fake items/trajectories/probes in the on-disk formats, with a planted EGEE-friendly effect."""
    rng = random.Random(seed)
    items, trajs, probes = [], [], []
    for i in range(n):
        ans = rng.choice("ABCD")
        wrong = rng.choice([L for L in "ABCD" if L != ans])
        bench = "mmvu" if i % 2 else "mvbench"
        items.append({"id": f"s{i}", "benchmark": bench, "coarse_type": "reasoning" if i % 2 else "perception",
                      "task_type": "t", "split": "dev", "in_pilot": True, "answer": ans,
                      "options": list("ABCD")})
        n_cot = rng.randint(300, 1500)
        first_ok = rng.random() < 0.7
        a0 = ans if first_ok else wrong
        prior_peak = rng.random() < 0.3
        prior = peak(a0 if prior_peak else rng.choice("ABCD"), 0.5)
        drift = first_ok and rng.random() < 0.15
        final = wrong if drift else (ans if rng.random() < 0.8 else wrong)
        ckpts = [{"pos": 0, "types": ["t0"], "wait_rank": None, "pi": peak(a0, 0.92 if first_ok else 0.6)}]
        for k, pos in enumerate(range(150, n_cot, 150)):
            a = final if pos > n_cot / 2 else a0
            ckpts.append({"pos": pos, "types": ["marker:Wait", "para"] + (["fixed128"] if k % 2 else []),
                          "wait_rank": k + 1, "pi": peak(a, 0.7 + 0.29 * pos / n_cot)})
        ckpts.append({"pos": n_cot, "types": ["end"], "wait_rank": None, "pi": peak(final, 0.99)})
        lg = lambda pi: {"logp": {L: math.log(v) for L, v in pi.items()}, "mass": 0.97}  # noqa: E731
        probes.append({"id": f"s{i}", "subsampled": False,
                       "prior": lg(prior), "blank0": lg(peak(rng.choice("ABCD"), 0.4)),
                       "ckpts": [{"pos": c["pos"], "types": c["types"], "wait_rank": c["wait_rank"],
                                  "V": lg(c["pi"]), "noV": lg(peak(c["pi"] and max(c["pi"], key=c["pi"].get), 0.5))}
                                 for c in ckpts]})
        trajs.append({"id": f"s{i}", "n_cot_tokens": n_cot, "truncated": False,
                      "answer_text": f"The answer is {final}."})
    return items, trajs, probes


class TestEndToEnd(unittest.TestCase):
    def test_report_runs(self):
        items, trajs, probes = synthetic_logs()
        with tempfile.TemporaryDirectory() as d:
            write_report({"run_name": "synthetic", "model": "none"}, items, trajs, probes, [], d)
            txt = open(os.path.join(d, "report.md")).read()
            self.assertIn("Gate A", txt)
            self.assertIn("EGEE", txt)
            self.assertTrue(os.path.exists(os.path.join(d, "sweep.jsonl")))


if __name__ == "__main__":
    unittest.main()
