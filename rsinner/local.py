"""CPU reference adapter. Each rank owns one long-lived process."""
import asyncio
import multiprocessing as mp
import threading
from .runtime import Slots, encode, identity
from .safety import SafetyPolicy


def _worker(conn, rank, initial):
    counts = dict.fromkeys(initial["slots"], 0)
    slots = Slots(rank, initial, counts=counts)
    while True:
        request = conn.recv()
        if request is None:
            return
        op, args, fail = request
        try:
            if fail and op == "activate":
                raise RuntimeError(f"injected {op} failure before switch on rank {rank}")
            if op == "probe":
                before = counts.copy()
                outputs = {str(i): slots.call(name, *values) for i, (name, values) in enumerate(args)}
                result = dict(rank=rank, version=identity(slots.live[0]), outputs=outputs,
                              hits={k: v-before[k] for k,v in counts.items()})
            else:
                result = slots.call(*args) if op == "call" else slots.rpc(op, *args)
            if fail:
                raise RuntimeError(f"injected {op} failure on rank {rank}")
            conn.send((True, result))
        except Exception as exc:
            conn.send((False, repr(exc)))


class Local:
    def __init__(self, initial, count=2):
        self.ranks = set(range(count))
        self.paused, self.fail = False, set()
        self.io = threading.Lock()
        self.workers = []
        ctx = mp.get_context("spawn")
        for rank in range(count):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, rank, initial), daemon=True)
            p.start()
            child.close()
            self.workers.append((parent, p))

    def close(self):
        for conn, p in self.workers:
            try:
                conn.send(None)
            except OSError:
                pass
            p.join(2)
            if p.is_alive():
                p.terminate()
                p.join()
            conn.close()

    async def pause(self):
        self.paused = True

    async def resume(self):
        self.paused = False

    def _send(self, op, args):
        with self.io:
            if op == "call" and self.paused:
                raise RuntimeError("engine paused")
            return self._exchange(op, args)

    def _exchange(self, op, args):
        for i, (conn, _) in enumerate(self.workers):
            conn.send((op, args, (op, i) in self.fail))
        replies = []
        for conn, _ in self.workers:
            if not conn.poll(10):
                raise TimeoutError(op)
            replies.append(conn.recv())
        errors = [v for ok, v in replies if not ok]
        if errors:
            raise RuntimeError(errors)
        return [v for _, v in replies]

    async def broadcast(self, op, tx=None, base=None, candidate=None):
        return await asyncio.to_thread(self._send, op, (tx, base, candidate))

    async def call(self, *args):
        if self.paused:
            raise RuntimeError("engine paused")
        return await asyncio.to_thread(self._send, "call", args)

    def policy(self, cases, *, cold_manifest=None, **options):
        """Fixed stateless CPU inputs. Collect hits on the nested dependency calls too."""
        import json
        fixed = json.loads(encode(cases))
        if not fixed:
            raise ValueError("provide at least one case")
        async def replay(version):
            if not self.paused:
                raise RuntimeError("unfenced validation")
            return await asyncio.to_thread(self._send, "probe", fixed)
        if cold_manifest is not None:
            async def cold(version):
                manifest = cold_manifest(version)
                if identity(manifest) != version:
                    raise ValueError("cold source mismatch")
                def fresh():
                    other = Local(manifest, count=len(self.ranks))
                    try:
                        return other._send("probe", fixed)
                    finally:
                        other.close()
                return await asyncio.to_thread(fresh)
            options["cold_replay"] = cold
        return SafetyPolicy(suite=fixed, replay=replay, snapshot=lambda: {"stateless": True},
                            invalidate=lambda _: self.paused, **options)
