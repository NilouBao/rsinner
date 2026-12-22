"""One exclusive vLLM engine. No HTTP, interleaved calls or streaming."""
import threading

from .runtime import identity
from .state import StatePolicy
from .safety import SafetyPolicy, Rejected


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
        self.ranks = set(range(tp))
        self.fenced = True
        self.lost = False
        self._fault = None
        self._vote = None
        self._indexed = index_sources
        if index_sources:
            baseline = self._collect("watch")
            if len({(r["index"], r["sources"]) for r in baseline}) != 1:
                raise RuntimeError("TP ranks disagree on original source files")
        manifests = self._rpc("install_group", sites, batch_size, **options)
        if (len(manifests) != tp or len({identity(m) for m in manifests}) != 1
                or manifests[0]["host"]["tp"] != tp):
            raise RuntimeError("TP ranks disagree on model layout")
        self.manifest = manifests[0]
        self.initial = self.snapshots()
        self.base = identity(self.manifest)
        if any(s["version"] != self.base or s["pending"] for s in self.initial):
            raise RuntimeError("initial version mismatch")
        self.fenced = False

    def _rpc(self, *args, **kwargs):
        if self._owner != threading.get_ident() or self.lost:
            raise ConnectionError("replica unavailable")
        try:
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
        return self._collect("snapshot")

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

    def verified_policy(self, prompt=(67, 23, 55, 11)):
        """Validate all decode buckets and both output rows while external calls are fenced."""
        from vllm import SamplingParams
        if self.manifest["host"].get("ep"):
            raise Rejected("EP baseline not qualified for this graph adapter")
        prompt = tuple(prompt)
        if len(prompt) < 3 or not all(type(t) is int and t >= 0 for t in prompt):
            raise ValueError("use a fixed prefill longer than the largest decode bucket")
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False)
        sizes = range(1, self.manifest["host"]["bucket"]+1)

        def resources():
            return dict(ranks=self._collect("resources"))

        def replay(version):
            if not self.fenced:
                raise ConnectionError("graph verification requires an idle replica")
            rows = [dict(rank=r, version=version, hits={}, outputs={}) for r in sorted(self.ranks)]
            for batch in sizes:
                before = self._collect("evidence", batch=batch, start=True)
                try:
                    result = self._engine.generate([{"prompt_token_ids": list(prompt)} for _ in range(batch)],
                                                   params, use_tqdm=False)
                except Exception as exc:
                    self.lost = True
                    raise ConnectionError("graph replay failed, retire the process group") from exc
                after = self._collect("evidence", batch=batch, start=False)
                tokens = [list(r.outputs[0].token_ids) for r in result]
                if len(tokens) != batch or any(len(seq) != 4 or any(type(t) is not int for t in seq)
                                               for seq in tokens):
                    raise Rejected("unexpected token output")
                for row, root, a, b in zip(rows, self.initial, before, after):
                    if a["version"] != version or b["version"] != version or any(
                            root[k] != a[k] or root[k] != b[k] for k in ("pid", "worker", "pointers")):
                        raise ConnectionError("replica identity drift")
                    row["hits"].update(replay_hits(root, a, b, batch, self.manifest["slots"]))
                    row["outputs"][str(batch)] = dict(tokens=tokens, hidden=b["all_hidden"])
            return rows
        return SafetyPolicy(suite=dict(prompt=prompt, greedy=4, batches=list(sizes)),
                            snapshot=resources, invalidate=self.invalidate, replay=replay)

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


def replay_hits(root, before, after, batch, slots):
    """A native graph is pinned by identity. Every captured replacement has a unique stamp."""
    key = str(batch)
    stamp = after["stamp"]
    native = root["graph_map"][key] == after["graph_map"][key]
    if (after["replays"]-before["replays"] != 3 or after["buckets"] != [batch]*3
            or before["python_calls"] != after["python_calls"]
            or before["graph_map"] != after["graph_map"] or before["stamp"] != stamp
            or (stamp == 0) != native or (after["version"] == root["version"] and not native)
            or (native and after["requires_capture"])):
        raise Rejected("stale graph, unexpected replay bucket or eager fallback")
    hits = {s: 3 for s in slots if s.endswith("@"+key)}
    if after["proofs"] != {s: stamp * hits.get(s, 0) for s in slots}:
        raise Rejected("missing or stale graph execution stamp")
    return hits
