"""Single controller per engine. An unresolved transaction fences the engine."""
import asyncio
import json
import sqlite3
import time
import uuid
from typing import Protocol

from .runtime import encode, identity, plan, order
from .discovery import dependencies


class Adapter(Protocol):
    ranks: set[int]
    async def pause(self): ...
    async def resume(self): ...
    async def broadcast(self, op, tx, base, candidate) -> list[dict]: ...


class RecoveryRequired(RuntimeError):
    pass


def _dp_evidence(topology, verdict):
    """A positive verdict needs at least one complete local stage per DP."""
    samples = verdict.get("samples")
    if ("participants" not in verdict or verdict.get("errors")
            or not isinstance(samples, list) or len(samples) != topology.dp):
        return False
    for dp, sample in enumerate(samples):
        if (not isinstance(sample, dict) or type(sample.get("dp")) is not int
                or sample["dp"] != dp or not isinstance(sample.get("result"), dict)
                or sample["result"].get("ok") is not True
                or not isinstance(sample.get("hits"), dict)):
            return False
        local = {i for i in topology.ranks if topology.coords(i)[0] == dp}
        stages = [{i for i in local if topology.coords(i)[1] == stage}
                  for stage in range(topology.pp)]
        witnessed = False
        for name, ranks in sample["hits"].items():
            if (not name or not isinstance(ranks, list) or not ranks
                    or any(type(i) is not int or i not in topology.ranks for i in ranks)
                    or len(set(ranks)) != len(ranks)):
                return False
            if set(ranks) == local or set(ranks) in stages:
                witnessed = True
            elif not topology.ep:
                return False
        if not witnessed:
            return False
    return True


class Loop:
    def __init__(self, path, adapter: Adapter, initial, timeout=60, *, state=None):
        self.adapter, self.timeout = adapter, timeout
        self.state = state
        self.ranks = frozenset(adapter.ranks)
        self.topology = getattr(adapter, "topology", None)
        spec = initial["host"].get("topology")
        if self.topology is not None:
            if self.topology.ranks != self.ranks or self.topology.spec() != spec:
                raise ValueError("adapter ranks or manifest disagree with host topology")
            if self.topology.size > 1 and state is None:
                raise ValueError("distributed updates require a host verification policy")
        elif spec is not None:
            raise ValueError("topology-aware version requires a matching adapter")
        self.workers = getattr(adapter, "installed_workers", None)
        if self.workers is not None:
            self.workers = dict(self.workers)
        self.lock = asyncio.Lock()
        order(initial)
        if not adapter.ranks:
            raise ValueError("empty rank set")
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS versions(id PRIMARY KEY, body);
            CREATE TABLE IF NOT EXISTS head(singleton PRIMARY KEY, version);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, ts, tx, phase, detail);
            CREATE TABLE IF NOT EXISTS pending(singleton PRIMARY KEY, tx);
            CREATE TABLE IF NOT EXISTS host_state(version PRIMARY KEY, body);
            CREATE TABLE IF NOT EXISTS roster(rank INTEGER PRIMARY KEY, pid, worker);
        """)
        if self.db.execute("SELECT 1 FROM head").fetchone():
            saved = self.version(self.head)["host"].get("topology")
            if saved != spec:
                self.db.close()
                raise ValueError("database belongs to another topology")
            if self.topology:
                self.workers = {i: (pid, w) for i, pid, w in self.db.execute(
                    "SELECT rank,pid,worker FROM roster")} or self.workers
        with self.db:
            self._store(initial)
            self.db.execute("INSERT OR IGNORE INTO head VALUES(1,?)", (identity(initial),))
            if self.topology and self.workers and not self.db.execute("SELECT 1 FROM roster").fetchone():
                self._save_roster(self.workers)

    def _store(self, m):
        self.db.execute("INSERT OR IGNORE INTO versions VALUES(?,?)", (identity(m), encode(m)))

    def _save_state(self, version, settings):
        self.db.execute("INSERT OR IGNORE INTO host_state VALUES(?,?)", (version, encode(settings)))
        if self._load_state(version) != settings:
            raise RuntimeError("untracked host state drift")

    def _load_state(self, version):
        row = self.db.execute("SELECT body FROM host_state WHERE version=?", (version,)).fetchone()
        if row is None:
            raise ValueError("no verified state checkpoint for version")
        return json.loads(row[0])

    async def _check_state(self, tx, version, kind, changed, expected=None, *, replacement=None):
        if expected is not None:
            await asyncio.wait_for(self.state.restore(expected, changed), self.timeout)
        else:
            await asyncio.wait_for(self.state.reset(changed), self.timeout)
        verdict = await asyncio.wait_for(self.state.check(version, kind, changed), self.timeout)
        with self.db:
            self._event(tx, "canary", version=version, kind=kind, verdict=verdict)
        if self.topology and self.topology.dp > 1 and verdict["ok"]:
            if not _dp_evidence(self.topology, verdict):
                raise RuntimeError("DP verification requires per-replica execution evidence")
        if self.topology and "participants" in verdict:
            roster = self.workers if replacement is None else replacement
            if (verdict.get("layout") != self.topology.digest or
                    verdict["participants"] != [[r, *roster[r]] for r in sorted(roster)]):
                raise ConnectionError("verification ran on a different worker set")
        if not verdict["ok"]:
            raise RuntimeError(f"{kind} canary rejected")
        settings = await asyncio.wait_for(self.state.read(), self.timeout)
        if expected is not None and settings != expected:
            raise RuntimeError("state drift during verification")
        return settings

    @property
    def head(self):
        return self.db.execute("SELECT version FROM head").fetchone()[0]

    def version(self, key):
        row = self.db.execute("SELECT body FROM versions WHERE id=?", (key,)).fetchone()
        if not row or identity(json.loads(row[0])) != key:
            raise ValueError("missing or corrupt snapshot")
        return json.loads(row[0])

    def _event(self, tx, phase, **data):
        self.db.execute("INSERT INTO events(ts,tx,phase,detail) VALUES(?,?,?,?)",
                        (time.time(), tx, phase, encode(data)))

    def history(self):
        return [dict(seq=i, time=t, tx=x, phase=p, **json.loads(d))
                for i,t,x,p,d in self.db.execute("SELECT * FROM events ORDER BY seq")]

    def record(self, version, **metrics):
        with self.db:
            if version != self.head or self.db.execute("SELECT * FROM pending").fetchone():
                raise RuntimeError("not a stable current version")
            self._event(uuid.uuid4().hex, "evaluation", version=version, metrics=metrics)

    def preview(self, base, patch):
        if base != self.head:
            raise ValueError("stale base")
        target = self.version(base)
        for name, source in patch.items():
            spec = target["slots"][name]
            spec["source"] = source
            spec["deps"] = list(dict.fromkeys([*spec["deps"], *dependencies(source)]))
        return target, plan(self.version(base), target)

    async def apply(self, base, patch):
        target, _ = self.preview(base, patch)
        return await self._change(base, target, "apply")

    async def prewarm(self, base, patch):
        """Build a resident candidate in a drained idle window. Never activate it."""
        if not getattr(self.adapter, "split_prepare", False):
            raise ValueError("adapter has no resident staging support")
        target, _ = self.preview(base, patch)
        return await self._change(base, target, "prewarm")

    async def restore(self, base, version):
        return await self._change(base, self.version(version), "restore")

    async def _rpc(self, op, tx, base, expected, candidate=None, *, replace=False):
        start = time.perf_counter()
        rows = await asyncio.wait_for(self.adapter.broadcast(op, tx, base, candidate), self.timeout)
        if self.topology:
            if getattr(self.adapter, "topology", None) != self.topology:
                raise ConnectionError("adapter topology changed")
            self.topology.verify(rows)
        if (self.adapter.ranks != self.ranks or len(rows) != len(self.ranks)
                or any(type(r.get("rank")) is not int for r in rows)
                or {r.get("rank") for r in rows} != self.ranks
                or any(r.get("tx") != tx or r.get("op") != op for r in rows)):
            raise ConnectionError(f"{op}: incomplete or stale collective")
        workers = {r["rank"]: (r.get("pid"), r.get("worker")) for r in rows}
        if (any(not pid or not key for pid, key in workers.values())
                or len(set(workers.values())) != len(workers)
                or (not replace and self.workers is not None and workers != self.workers)):
            raise ConnectionError(f"{op}: worker identity changed")
        if self.topology and replace and self.workers and set(workers.values()) & set(self.workers.values()):
            raise ConnectionError("restart requires replacement of the entire world")
        pending = tx if op in ("prepare", "materialize", "activate") else None
        prepared = identity(candidate) if op in ("prepare", "materialize") else expected if pending else None
        if any(r.get("error") for r in rows):
            with self.db:
                self._event(tx, "worker_failure", operation=op, workers=rows)
            raise RuntimeError(f"{op}: worker rejected change {[r.get('error') for r in rows]}")
        if any(r["version"] != expected or r["pending"] != pending
               or r.get("prepared") != prepared for r in rows):
            raise RuntimeError(f"{op}: inconsistent workers {rows}")
        if op == "prepare" and getattr(self.adapter, "split_prepare", False):
            if len({(r["strategy"], tuple(r.get("resident", ()))) for r in rows}) != 1:
                raise RuntimeError("rank graph inventories differ")
        with self.db:
            if self.topology and self.workers is None and not replace:
                self._save_roster(workers)
            self._event(tx, op, workers=rows, elapsed_ms=(time.perf_counter()-start)*1000)
        if not replace:
            self.workers = workers
        return rows

    def _save_roster(self, workers):
        self.db.execute("DELETE FROM roster")
        self.db.executemany("INSERT INTO roster VALUES(?,?,?)",
                            [(rank, *pair) for rank, pair in workers.items()])

    async def _change(self, base, target, kind):
        async with self.lock:
            tx, new = uuid.uuid4().hex, identity(target)
            changed = plan(self.version(base), target)
            if self.state is None and self.db.execute("SELECT 1 FROM host_state LIMIT 1").fetchone():
                raise RecoveryRequired("cannot bypass the state policy on an existing session")
            saved = self._load_state(new) if self.state and kind == "restore" else None
            with self.db:
                try:
                    self.db.execute("INSERT INTO pending VALUES(1,?)", (tx,))
                except sqlite3.IntegrityError as exc:
                    raise RecoveryRequired("resolve prior transaction first") from exc
                if base != self.head or not changed:
                    raise ValueError("stale base or empty change")
                self._store(target)
                self._event(tx, kind, base=base, target=new, affected=changed)
            failure = None
            try:
                gate_start = time.perf_counter()
                await asyncio.wait_for(self.adapter.pause(), self.timeout)
                await self._rpc("inspect", tx, base, base)
                if self.state:
                    prior = await asyncio.wait_for(self.state.read(), self.timeout)
                    with self.db:
                        self._save_state(base, prior)
                try:
                    await self._rpc("prepare", tx, base, base, target)
                    if getattr(self.adapter, "split_prepare", False):
                        rows = await self._rpc("materialize", tx, base, base, target)
                        validate = getattr(self.adapter, "verify_materialization", None)
                        if validate:
                            validate(tx, target, changed, rows)
                    if kind != "prewarm":
                        await self._rpc("activate", tx, base, new)
                        if self.state:
                            updated = await self._check_state(tx, new, kind, changed, saved)
                except (TimeoutError, asyncio.TimeoutError, ConnectionError):
                    raise  # delivery unknown, never race a late activation
                except Exception as exc:
                    failure = exc
                    with self.db:
                        self._event(tx, "decide_abort", error=repr(exc))
                    await self._rpc("abort", tx, base, base)
                    if self.state:
                        await self._check_state(tx, base, "abort", changed, prior)
                if failure is None and kind == "prewarm":
                    await self._rpc("abort", tx, base, base)
                    if self.state:
                        await self._check_state(tx, base, "prewarm", changed, prior)
                elif failure is None:
                    with self.db:
                        if self.state:
                            self._save_state(new, updated)
                        self.db.execute("UPDATE head SET version=?", (new,))
                        self._event(tx, "decide_commit", version=new)
                    await self._rpc("commit", tx, base, new)
                await asyncio.wait_for(self.adapter.resume(), self.timeout)
                with self.db:
                    final = "aborted" if failure else "prewarmed" if kind == "prewarm" else "committed"
                    self._event(tx, final, gate_ms=(time.perf_counter()-gate_start)*1000)
                    self.db.execute("DELETE FROM pending")
            except (Exception, asyncio.CancelledError) as exc:
                with self.db:
                    self._event(tx, "recovery_required", error=repr(exc))
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RecoveryRequired(f"keep traffic fenced, restart from {self.head}") from exc
            if failure:
                raise failure
            return new

    async def confirm_restart(self):
        """Operator must replace the entire group and fence traffic before calling."""
        async with self.lock:
            row = self.db.execute("SELECT tx FROM pending").fetchone()
            if not row:
                raise ValueError("no pending transaction")
            rows = await self._rpc("inspect", row[0], self.head, self.head, replace=True)
            if self.db.execute("SELECT 1 FROM host_state LIMIT 1").fetchone():
                if self.state is None:
                    raise RecoveryRequired("restart requires host state verification")
                replacement = {r["rank"]: (r["pid"], r["worker"]) for r in rows}
                await self._check_state(row[0], self.head, "restart",
                                        list(self.version(self.head)["slots"]), self._load_state(self.head),
                                        replacement=replacement)
            with self.db:
                self.workers = {r["rank"]: (r["pid"], r["worker"]) for r in rows}
                if self.topology:
                    self._save_roster(self.workers)
                self._event(row[0], "restart_confirmed", version=self.head)
                self.db.execute("DELETE FROM pending WHERE tx=?", row)
