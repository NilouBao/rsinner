"""Optional tensor checks. Run in a PyTorch environment with NumPy installed."""
import importlib.util
import unittest

from rsinner.validation import parallel_tensor_digest, paired_digests
from examples.dsv41_worker import paired


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "requires torch and numpy")
class TensorTests(unittest.TestCase):
    def test_parallel_digest(self):
        import torch
        x = torch.arange(5_000_000, dtype=torch.int32)
        h = parallel_tensor_digest(x)
        self.assertEqual(h, parallel_tensor_digest(x, workers=1))
        self.assertNotEqual(h, parallel_tensor_digest(x.reshape(2, -1)))
        self.assertNotEqual(h, parallel_tensor_digest(x.view(torch.float32)))
        x.data[-1] += 1
        self.assertNotEqual(h, parallel_tensor_digest(x))

    def test_noncontiguous_signed_zero_and_dtype(self):
        import torch
        x = torch.zeros(3, 4).T
        for other in (x.clone(), -x, x.double(), x.flatten(), x + float("nan")):
            self.assertEqual(paired_digests(x, other), paired_digests(x, other, device_compare=True))
        self.assertFalse(paired_digests(x, -x, device_compare=True)[2])

    def test_bfloat16_and_failure_fallback(self):
        import torch
        x = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
        for compare in (True, False):
            for fn in (lambda y: y * 2, lambda y: y * float("nan")):
                out, event = paired(fn, x, device_compare=compare)
                self.assertIs(out, x)
                self.assertFalse(event["ok"])
                self.assertNotEqual(event["raw"], event["output"])
            out, event = paired(lambda y: y.clone(), x, device_compare=compare)
            self.assertTrue(event["ok"])
            self.assertIsNot(out, x)
            self.assertTrue(torch.equal(out, x))
