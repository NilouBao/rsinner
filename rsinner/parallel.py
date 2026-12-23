"""Execution evidence for an exclusive, drained world. No tensor dependencies."""
from uuid import uuid4

from .state import StatePolicy, call


class Replay:
    """Probe each DP replica. Local counters must advance on that replica only.

    local maps execution points to a PP stage (None means all stages).
    shared maps routed sites to global owners. Experts may execute for another
    DP replica, so their coverage is counted over the entire sweep.
    """
    def __init__(self, topology, observe, probe, *, local, shared=None):
        self.topology, self.observe, self.probe = topology, observe, probe
        if not local or set(local).intersection(shared or {}):
            raise ValueError("need a distinct local execution witness per DP replica")
        self.local = {}
        for site, stage in local.items():
            if stage is not None and (type(stage) is not int or not 0 <= stage < topology.pp):
                raise ValueError(f"unknown pipeline stage for {site}")
            self.local[site] = frozenset(i for i in topology.ranks
                                         if stage is None or topology.coords(i)[1] == stage)
        self.shared = {k: frozenset(v) for k, v in (shared or {}).items()}
        for name, owners in self.shared.items():
            if (not topology.ep or not owners or not owners <= topology.ranks
                    or any(type(i) is not int for i in owners)):
                raise ValueError(f"invalid expert ownership for {name}")

    def policy(self, *, snapshot, install, invalidate):
        return StatePolicy(snapshot=snapshot, install=install, invalidate=invalidate, verify=self)

    async def read(self, version):
        rows = await call(self.observe)
        self.topology.verify(rows)
        result = {}
        for row in rows:
            rank = row["rank"]
            if row["version"] != version or not row["worker"] or not row["pid"]:
                raise ConnectionError("stale live execution witness")
            counts = row["counts"]
            for name, owners in {**self.local, **self.shared}.items():
                n = counts.get(name, None if rank in owners else 0)
                if type(n) is not int or n < 0:
                    raise ValueError(f"missing counter {name} on rank {rank}")
            result[rank] = (row["pid"], row["worker"], dict(counts))
        if len({v[:2] for v in result.values()}) != self.topology.size:
            raise ConnectionError("duplicate worker in replay observations")
        return result

    async def __call__(self, version, kind):
        prior = await self.read(version)
        errors, samples = [], []
        routed = {name: set() for name in self.shared}
        for dp in range(self.topology.dp):
            verdict = await call(self.probe, dp, version, kind)
            if not isinstance(verdict, dict) or verdict.get("ok") is not True:
                errors.append(f"DP {dp} output rejected")
            current = await self.read(version)
            hits = {}
            for rank in sorted(self.topology.ranks):
                if current[rank][:2] != prior[rank][:2]:
                    raise ConnectionError("worker changed during replay")
                for name, owners in {**self.local, **self.shared}.items():
                    delta = current[rank][2].get(name, 0) - prior[rank][2].get(name, 0)
                    if delta < 0 or (rank not in owners and delta):
                        errors.append(f"unexpected {name} counter on rank {rank}")
                    if delta > 0:
                        hits.setdefault(name, []).append(rank)
                        if name in routed:
                            routed[name].add(rank)
            for name, owners in self.local.items():
                expected = sorted(i for i in owners if self.topology.coords(i)[0] == dp)
                if hits.get(name, []) != expected:
                    errors.append(f"DP {dp} {name} expected {expected}, got {hits.get(name, [])}")
            samples.append(dict(dp=dp, result=verdict, hits=hits))
            prior = current
        for name, owners in self.shared.items():
            if routed[name] != owners:
                errors.append(f"missing {name} on ranks {sorted(owners - routed[name])}")
        participants = [[r, *prior[r][:2]] for r in sorted(prior)]
        return dict(ok=not errors, layout=self.topology.digest, participants=participants,
                    errors=errors, samples=samples)


class BatchedReplay(Replay):
    """Concurrent forwards on independent replicas with worker-tagged replies.

    probe_batch(ranks, version, kind, probe_id) must complete every forward
    before returning. Each result is bound to the worker that ran it.
    """
    def __init__(self, topology, observe, probe_batch, *, sites, width):
        if topology.size != topology.dp or topology.ep or topology.sp:
            raise ValueError("batched probes require independent DP replicas")
        if type(width) is not int or not 1 <= width <= topology.dp:
            raise ValueError("invalid replay width")
        super().__init__(topology, observe, probe_batch, local={k: None for k in sites})
        self.width = width

    async def __call__(self, version, kind):
        prior = await self.read(version)
        errors, samples = [], []
        for start in range(0, self.topology.dp, self.width):
            ranks = tuple(range(start, min(start + self.width, self.topology.dp)))
            probe_id = uuid4().hex
            try:
                rows = await call(self.probe, ranks, version, kind, probe_id)
            except Exception as exc:
                raise ConnectionError("batch completion unknown") from exc
            if not isinstance(rows, (list, tuple)) or len(rows) != len(ranks):
                raise ConnectionError("incomplete replay batch")
            results = {}
            for row in rows:
                rank = row.get("rank") if isinstance(row, dict) else None
                if (type(rank) is not int or rank not in ranks or rank in results
                        or row.get("probe_id") != probe_id or row.get("version") != version
                        or (row.get("pid"), row.get("worker")) != prior[rank][:2]):
                    raise ConnectionError("stale, duplicate or misrouted replay result")
                results[rank] = row.get("result")
            current = await self.read(version)
            for rank in sorted(prior):
                if current[rank][:2] != prior[rank][:2]:
                    raise ConnectionError("worker changed during replay")
                hits = {}
                for site in self.local:
                    delta = current[rank][2][site] - prior[rank][2][site]
                    if delta > 0:
                        hits[site] = [rank]
                    if (rank in ranks and delta <= 0) or (rank not in ranks and delta != 0):
                        errors.append(f"unexpected {site} delta {delta} on rank {rank}")
                if rank in ranks:
                    result = results[rank]
                    if not isinstance(result, dict) or result.get("ok") is not True:
                        errors.append(f"DP {rank} output rejected")
                    samples.append(dict(dp=rank, probe_id=probe_id, result=result, hits=hits))
            prior = current
        return dict(ok=not errors, layout=self.topology.digest, width=self.width,
                    participants=[[r, *prior[r][:2]] for r in sorted(prior)],
                    errors=errors, samples=samples)
