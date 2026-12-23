"""One exclusive vLLM engine. No HTTP, interleaved calls or streaming."""
import threading

from .runtime import identity
from .state import StatePolicy
from .topology import engine_topology


def check_capture(baseline, action, candidate, changed, rows):
    """Same checks for live ranks and offline replay of transaction receipts."""
    key = identity(candidate)
    host = candidate["host"]
    sizes = (sorted({int(k.rsplit("@", 1)[1]) for k in changed}) if host["granular"]
             else list(range(1, host["bucket"]+1)))
    first = rows[0]
    resident = first["resident"]
    if (action not in ("reuse", "recapture") or key not in resident or baseline not in resident
            or len(set(resident)) != len(resident)):
        raise RuntimeError("graph cache does not match the prepare vote")
    for r in rows:
        if (r["action"] != action or r["resident"] != resident or r["version"] not in resident
                or r["evicted"] != first["evicted"] or r["evicted"] in resident
                or r["recaptured"] != (sizes if action == "recapture" else [])):
            raise RuntimeError("rank capture or eviction mismatch")


class GraphReplica:
    """Collective prepare vote before any rank enters an HCCL graph capture."""
    split_prepare = True

    def __init__(self, engine, tp, sites, batch_size=1, *, index_sources=False, **options):
        self._engine = engine
        self._owner = threading.get_ident()
        self.topology = engine_topology(engine)
        if self.topology.tp != tp or self.topology.size != tp or self.topology.dcp != 1:
            raise ValueError("graph replica requires exactly one TP group and DCP=1")
        self.ranks = self.topology.ranks
        self.fenced = True
        self.lost = False
        self._fault = None
        self._vote = None
        self._indexed = index_sources
        self.topology.verify(self._rpc("topology"))
        if index_sources:
            baseline = self._collect("watch")
            if len({(r["index"], r["sources"]) for r in baseline}) != 1:
                raise RuntimeError("TP ranks disagree on original source files")
        manifests = self._rpc("install_group", sites, batch_size, **options)
        if (len(manifests) != tp or len({identity(m) for m in manifests}) != 1
                or manifests[0]["host"]["tp"] != tp
                or manifests[0]["host"].get("topology") != self.topology.spec()):
            raise RuntimeError("TP ranks disagree on model layout")
        self.manifest = manifests[0]
        self.initial = self.snapshots()
        self.installed_workers = {r["rank"]: (r["pid"], r["worker"]) for r in self.initial}
        self.base = identity(self.manifest)
        if any(s["version"] != self.base or s["pending"] for s in self.initial):
            raise RuntimeError("initial version mismatch")
        self.fenced = False

    def _rpc(self, *args, **kwargs):
        if self._owner != threading.get_ident() or self.lost:
            raise ConnectionError("replica unavailable")
        try:
            if engine_topology(self._engine) != self.topology:
                raise ConnectionError("engine topology changed")
            return self._engine.collective_rpc("rsi_graph", args=args, kwargs=kwargs, timeout=160)
        except Exception as exc:
            self.lost = self.fenced = True
            raise ConnectionError("collective delivery unknown, retire replica") from exc

    def _collect(self, op, **options):
        rows = self._rpc(op, **options)
        if len(rows) != len(self.ranks) or {r["rank"] for r in rows} != self.ranks:
            self.lost = self.fenced = True
            raise ConnectionError("partial collective")
        return sorted(rows, key=lambda r: r["rank"])

    def snapshots(self):
        rows = self._collect("snapshot")
        self.topology.verify(rows)
        return rows

    def scan(self, *, revisions=None):
        """Report affected layer/bucket slots. Never execute modified source files."""
        if self.fenced or not self._indexed:
            raise RuntimeError("scan requires index_sources=True and an idle replica")
        rows = self._collect("scan", revisions=revisions)
        if len({r["version"] for r in rows}) != 1:
            self.lost = self.fenced = True
            raise ConnectionError("split replica")
        if len({identity(r["report"]) for r in rows}) != 1:
            raise RuntimeError("TP ranks disagree on source changes")
        return dict(rows[0]["report"], version=rows[0]["version"])

    def precompile(self, patch):
        """Cache immutable code objects only. Never run candidate factories here."""
        from .runtime import compile_slot
        if self.fenced or not set(patch) <= self.manifest["slots"].keys():
            raise ValueError("invalid precompile request")
        for key, source in patch.items():
            compile_slot(key, source)
        rows = self._rpc("compile", patch)
        if len(rows) != len(self.ranks) or {r["rank"] for r in rows} != self.ranks:
            raise ConnectionError("incomplete precompile")
        return rows

    def state(self):
        rows = self.snapshots()
        if len({r["version"] for r in rows}) != 1 or len({r["pending"] for r in rows}) != 1:
            raise RuntimeError("split replica")
        return {"ranks": [{k: r[k] for k in ("rank", "nparam", "pointers", "pid", "worker")}
                          for r in rows]}

    def invalidate(self, changes):
        # No cross-request KV reuse, no open requests, no speculative or streaming state.
        rows = self._collect("sync")
        return all(r["ok"] for r in rows) and len({r["active"] for r in rows}) == 1

    def policy(self, verify):
        return StatePolicy(snapshot=self.state, install=lambda saved: self.state() == saved,
                           invalidate=self.invalidate, verify=verify)

    def inject_once(self, phase, rank):
        if phase not in ("prepare", "activate") or rank not in self.ranks:
            raise ValueError("only inject at non-collective boundaries")
        self._fault = (phase, rank)

    async def pause(self):
        if self.fenced or self.lost:
            raise RuntimeError("replica fenced")
        self.fenced = True

    async def resume(self):
        if self.lost:
            raise ConnectionError("cannot reopen lost replica")
        self.fenced = False

    async def broadcast(self, op, tx, base, candidate):
        if not self.fenced:
            raise RuntimeError("missing exclusive gate")
        fault = self._fault
        if fault and (op == fault[0] or op == "abort"):
            self._fault = None
        rows = self._rpc("group", op, tx, base, candidate, fault)
        if any(r.get("fatal") for r in rows):
            self.lost = True
            raise ConnectionError("capture failed, retire all ranks")
        if op == "prepare" and rows and not any(r.get("error") for r in rows):
            self._vote = (tx, rows[0]["strategy"])
        if op in ("abort", "commit"):
            self._vote = None
        return rows

    def verify_materialization(self, tx, candidate, changed, rows):
        """Validate actual cache contents and capture scope before activating any rank."""
        if not self._vote or self._vote[0] != tx:
            raise RuntimeError("missing graph prepare vote")
        check_capture(self.base, self._vote[1], candidate, changed, rows)

    def generate(self, *args, **kwargs):
        if self.fenced or self.lost or self._owner != threading.get_ident():
            raise RuntimeError("replica fenced")
        return self._engine.generate(*args, **kwargs)
