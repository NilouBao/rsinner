"""Trusted, stateless eager functions. The host owns all mutable resources."""
import hashlib
import json
import os
import uuid
from graphlib import TopologicalSorter
from functools import lru_cache


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(manifest):
    return hashlib.sha256(encode(manifest).encode()).hexdigest()


def order(manifest):
    graph = {}
    for name, spec in manifest["slots"].items():
        if set(spec) != {"source", "deps"} or not isinstance(spec["source"], str):
            raise ValueError(f"invalid slot {name}")
        graph[name] = spec["deps"]
        if set(graph[name]) - manifest["slots"].keys():
            raise ValueError(f"missing dependency of {name}")
    return list(TopologicalSorter(graph).static_order())


def plan(old, new):
    if old["host"] != new["host"] or old["slots"].keys() != new["slots"].keys():
        raise ValueError("host or slot inventory changed, restart required")
    changed = []
    for name in order(new):
        spec = new["slots"][name]
        if spec != old["slots"][name] or set(spec["deps"]).intersection(changed):
            changed.append(name)
    return changed


@lru_cache(maxsize=128)
def compile_slot(name, source):
    return compile(source, f"<slot:{name}>", "exec")


def build(manifest, names, live):
    table = live.copy()
    for name in names:
        spec = manifest["slots"][name]
        ns = {"__name__": f"candidate_{name}"}
        exec(compile_slot(name, spec["source"]), ns)
        fn = ns["build"]({key: table[key] for key in spec["deps"]})
        if not callable(fn):
            raise TypeError(name)
        table[name] = fn
    return manifest, table


class Slots:
    def __init__(self, rank, manifest, *, attest=None):
        self.rank = rank
        self.attest = attest
        self.worker = uuid.uuid4().hex
        manifest = json.loads(encode(manifest))
        self.live = build(manifest, order(manifest), {})
        self.tx = self.previous = self.staged = None

    def call(self, name, *args, **kwargs):
        return self.live[1][name](*args, **kwargs)

    def rpc(self, op, tx, base, candidate=None):
        proof = self.attest() if self.attest else {}
        if self.attest and proof.get("rank") != self.rank:
            raise ConnectionError("global rank changed")
        current = identity(self.live[0])
        if op == "prepare":
            if not tx or self.tx or current != base:
                raise RuntimeError("busy or stale worker")
            self.staged = build(candidate, plan(self.live[0], candidate), self.live[1])
            self.previous, self.tx = self.live, tx
        elif op == "abort":
            if tx and self.tx == tx:
                self.live = self.previous
                self.previous = self.staged = self.tx = None
            elif self.tx or current != base:
                raise RuntimeError("cannot confirm abort")
        elif op in ("activate", "commit"):
            if not tx or self.tx != tx:
                raise RuntimeError("unknown transaction")
            if op == "activate":
                self.live = self.staged
            else:
                if self.live is not self.staged:
                    raise RuntimeError("not activated")
                self.previous = self.staged = self.tx = None
        elif op != "inspect":
            raise ValueError(op)
        return dict(proof, rank=self.rank, pid=os.getpid(), worker=self.worker, op=op, tx=tx,
                    prepared=identity(self.staged[0]) if self.staged else None,
                    version=identity(self.live[0]),
                    pending=self.tx, objects={k: id(v) for k, v in self.live[1].items()})
