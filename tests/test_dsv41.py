import copy
import unittest

from examples.audit_dsv41 import check_replay
from rsinner import identity


class TestLogitEvidence(unittest.TestCase):
    def setUp(self):
        self.baseline = [
            dict(rank=i, worker=str(i), pid=i+1, tokens=[1, 2, 3, 4], graph_replays=1,
                 trace=[dict(ok=1, finite=1, raw="a", output="a", dtype="bf16", shape=[1, 4])])
            for i in range(8)]
        self.record = dict(key="base", checks=copy.deepcopy(self.baseline))
        self.record["ms"] = 20

    def check(self, bad=False):
        outputs = {str(i): dict(tokens=[1, 2, 3, 4], paired=[int(not bad)], layout=[["bf16", [1, 4]]])
                   for i in range(8)}
        hits = {str(i): {"post_logits": 1} for i in range(8)}
        data = dict(kind="apply", version="base", verdict=dict(ok=not bad, output=identity(outputs), hits=hits))
        return check_replay(self.record, "canary", data, self.baseline, self.baseline, bad)

    def test_injected_mismatch_with_unchanged_tokens(self):
        self.assertEqual(self.check()["calls"], 8)
        for w in self.record["checks"]:
            w["trace"][0].update(output="b", ok=0)
        self.assertEqual(self.check(bad=True)["mismatches"], 8)
        with self.assertRaisesRegex(ValueError, "paired"):
            self.check()

    def test_missing_rank(self):
        self.record["checks"].pop()
        with self.assertRaisesRegex(ValueError, "rank"):
            self.check()

    def test_replaced_worker(self):
        self.record["checks"][7]["pid"] += 1
        with self.assertRaisesRegex(ValueError, "worker"):
            self.check()

    def test_matching_pair_with_drifted_raw_logits(self):
        self.record["checks"][3]["trace"][0].update(raw="b", output="b")
        with self.assertRaisesRegex(ValueError, "raw logits"):
            self.check()

    def test_lost_graph_execution(self):
        self.record["checks"][4]["graph_replays"] = 0
        with self.assertRaisesRegex(ValueError, "missing calls"):
            self.check()
