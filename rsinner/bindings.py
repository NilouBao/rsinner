"""Explicit eager Python method boundaries for a single fenced inference worker."""
from collections import Counter
import hashlib
from .runtime import Slots

NATIVE = "def build(deps): return lambda original, record, *a, **kw: original(*a, **kw)"


class EagerBindings:
    """Bind instance methods once. Transactions only switch the Slots dispatch table.

    The caller owns model layout, synchronization, cache invalidation and quiescence.
    No scanning or rewriting of module files, weights or compiled graphs.
    """
    def __init__(self, rank, manifest, sites, *, eager):
        if not eager:
            raise ValueError("graph replay or compilation requires a separate invalidation path")
        if not sites or set(sites) != set(manifest["slots"]):
            raise ValueError("sites and manifest must match")
        self.slots = Slots(rank, manifest)
        self.calls = Counter({name: 0 for name in sites})
        self.trace = None
        self.signals = {}
        self.bound = []
        targets = set()
        for name, (owner, attr) in sites.items():
            previous = getattr(owner, attr)
            key = (id(owner), attr)
            if not callable(previous) or key in targets or hasattr(previous, "_rsinner_slot"):
                raise ValueError(f"{name}: invalid or already registered method")
            targets.add(key)
            self.bound.append((owner, attr, previous, attr in vars(owner), self._bind(name, previous)))
        installed = []
        try:
            for entry in self.bound:
                owner, attr, _, _, wrapper = entry
                setattr(owner, attr, wrapper)
                installed.append(entry)
            self.check()
        except BaseException:
            self._undo(installed)
            raise

    def _bind(self, name, original):
        def record(value):
            self.signals[name] = value

        def invoke(*args, **kwargs):
            result = self.slots.call(name, original, record, *args, **kwargs)
            self.calls[name] += 1
            if self.trace is not None:
                from .safety import output_digest, Rejected
                try:
                    self.trace[name].append(output_digest(result))
                except Rejected as exc:
                    self.trace[name].append({"invalid": str(exc)})
            return result
        invoke._rsinner_slot = name
        return invoke

    def check(self):
        for owner, attr, _, _, wrapper in self.bound:
            if getattr(owner, attr) is not wrapper:
                raise RuntimeError(f"lost binding: {wrapper._rsinner_slot}")

    def rpc(self, op, *args):
        self.check()
        row = self.slots.rpc(op, *args)
        if op in ("activate", "abort"):
            self.signals.clear()
        return row

    @staticmethod
    def _undo(entries):
        for owner, attr, original, local, _ in reversed(entries):
            if local:
                setattr(owner, attr, original)
            else:
                delattr(owner, attr)

    def unbind(self):
        if self.slots.tx:
            raise RuntimeError("transaction pending")
        self.check()
        self._undo(self.bound)
        self.bound.clear()

    def snapshot(self):
        return dict(self.rpc("inspect", None, None), calls=dict(self.calls), signals=dict(self.signals))

    def trace_start(self):
        self.check()
        if self.trace is not None:
            raise RuntimeError("trace already active")
        self.trace = {k: [] for k in self.calls}
        return True

    def trace_end(self):
        trace, self.trace = self.trace, None
        if trace is None:
            raise RuntimeError("no active trace")
        row = self.snapshot()
        return dict(rank=row["rank"], version=row["version"], hits={k: len(v) for k,v in trace.items()},
                    outputs={k: v for k,v in trace.items() if v})


def weight_signature(model):
    """Fingerprint parameter names and addresses, without reading tensor contents."""
    data = [(name, x.data_ptr()) for name, x in model.named_parameters()
            if getattr(x.device, "type", None) != "meta"]
    if not data:
        raise ValueError("no resident parameters")
    return dict(nparam=len(data), pointers=hashlib.sha256(repr(data).encode()).hexdigest())
