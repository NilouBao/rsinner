"""CPU microbenchmark. Excludes inference, collectives and accelerator transfers."""
import argparse
import json
from statistics import median
from time import perf_counter

from rsinner.safety import tensor_digest
from rsinner.validation import parallel_tensor_digest, paired_digests


def measure(cases, repeats):
    answers = {name: fn() for name, fn in cases.items()}
    times = {name: [] for name in cases}
    for i in range(repeats):
        order = list(cases) if i % 2 == 0 else list(reversed(cases))
        for name in order:
            start = perf_counter()
            value = cases[name]()
            times[name].append((perf_counter() - start) * 1000)
            if value != answers[name]:
                raise RuntimeError(f"unstable result from {name}")
    return answers, {k: round(median(v), 3) for k, v in times.items()}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", default=128, type=int)
    parser.add_argument("--repeats", default=9, type=int)
    args = parser.parse_args()
    if args.repeats < 1 or args.mib < 1:
        parser.error("size and repeats must be positive")
    torch.manual_seed(42)
    weight = torch.randint(0, 256, (args.mib, 1024, 1024), dtype=torch.uint8)
    methods = {"sha256": lambda: tensor_digest(weight)}
    for workers in (1, 2, 4):
        methods[f"blocks-{workers}"] = lambda n=workers: parallel_tensor_digest(weight, workers=n)
    answers, hashes = measure(methods, args.repeats)
    if len({answers[k] for k in answers if k.startswith("blocks")}) != 1:
        raise RuntimeError("thread count changed the fingerprint")
    raw = torch.randn((6, 129280), dtype=torch.bfloat16)
    copy = raw.clone()
    outputs, pairs = measure({"dual_digest": lambda: paired_digests(raw, copy),
                              "compare_then_digest": lambda: paired_digests(raw, copy, device_compare=True)},
                             args.repeats)
    if len(set(outputs.values())) != 1:
        raise RuntimeError("comparison modes disagree")
    print(json.dumps(dict(device="cpu", torch=torch.__version__, threads=torch.get_num_threads(),
                          size_mib=args.mib, repeats=args.repeats, snapshot_ms=hashes, pair_ms=pairs)))


if __name__ == "__main__":
    main()
