"""Bounded replay and exact tensor checks for isolated, quiescent replicas."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

from .runtime import encode
from .safety import Rejected, tensor_digest


async def replay_ranks(ranks, request, *, concurrency=1):
    """Run bounded waves in rank order. Cancel and join siblings on any failure."""
    ordered = sorted(ranks)
    if (not ordered or len(ordered) != len(set(ordered)) or
            type(concurrency) is not int or not 1 <= concurrency <= len(ordered)):
        raise ValueError("invalid rank set or replay concurrency")
    results = {}
    for start in range(0, len(ordered), concurrency):
        tasks = {}
        try:
            for rank in ordered[start:start + concurrency]:
                tasks[rank] = asyncio.create_task(request(rank))
            values = await asyncio.gather(*tasks.values())
            results.update(zip(tasks, values))
        except BaseException:
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            raise
    return results


_BLOCK = 8 * 1024 * 1024


def _block_hash(block):
    return sha256(block).digest()


def _hash_blocks(header, blocks, workers):
    """Hash ordered, fixed-length leaves. At most workers+1 host blocks in flight."""
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 hash workers")
    root = sha256(encode(["rsinner-blocks-v1", _BLOCK, header]).encode())
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for block in blocks:
            pending.append(pool.submit(_block_hash, block))
            if len(pending) >= workers + 1:
                root.update(pending.popleft().result())
        for job in pending:
            root.update(job.result())
    return root.hexdigest()


def parallel_tensor_digest(tensor, *, workers=4):
    """Full-content fingerprint with CPU hashing overlapped with subsequent host copies.

    Uses a distinct versioned format. Pin the mode in the manifest and enroll a
    fresh reference. Caller must prevent writes until the entire snapshot finishes.
    """
    import torch
    if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta" or tensor.layout != torch.strided:
        raise Rejected("unsupported tensor storage")
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    # Only the caller touches torch and device streams. The memoryviews keep
    # their backing arrays alive until each CPU thread finishes hashing.
    blocks = (memoryview(block.cpu().numpy()) for block in raw.split(_BLOCK))
    return _hash_blocks([str(tensor.dtype), list(tensor.shape)], blocks, workers)


def paired_digests(raw, candidate, *, device_compare=False):
    """Preserve byte equality (including signed zero) and record divergent outputs."""
    import torch
    compatible = (candidate.shape == raw.shape and candidate.dtype == raw.dtype
                  and candidate.device == raw.device)
    equal = False
    if device_compare and compatible:
        def as_bytes(t):
            return t.detach().contiguous().reshape(-1).view(torch.uint8)
        equal = torch.equal(as_bytes(raw), as_bytes(candidate))
    source = tensor_digest(raw)
    actual = source if equal else tensor_digest(candidate)
    return source, actual, compatible and source == actual
