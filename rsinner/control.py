"""Single controller per engine. An unresolved transaction fences the engine."""
import asyncio
import json
import sqlite3
import time
import uuid
from typing import Protocol

from .runtime import encode, identity, plan, order
from .discovery import dependencies
from .safety import Rejected, SafetyPolicy, static_check


class Adapter(Protocol):
    ranks: set[int]
    async def pause(self): ...
    async def resume(self): ...
    async def broadcast(self, op, tx, base, candidate) -> list[dict]: ...


class RecoveryRequired(RuntimeError):
    pass


class Loop:
    def __init__(self, path, adapter: Adapter, initial, timeout=60, *, state=None, diagnostic=False):
        self.adapter, self.timeout = adapter, timeout
        self.state = state
        self.ranks = frozenset(adapter.ranks)
        self.strict = isinstance(state, SafetyPolicy)
        self.diagnostic = diagnostic is True
        self.root = identity(initial)
        if self.strict:
            if self.diagnostic:
                raise ValueError("cannot combine a verified policy and diagnostic mode")
            state.ranks = self.ranks
        self.workers = None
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
            CREATE TABLE IF NOT EXISTS safety_contract(singleton PRIMARY KEY, body);
            CREATE TABLE IF NOT EXISTS evidence(version PRIMARY KEY, body, digest);
        """)
        with self.db:
            self._store(initial)
            self.db.execute("INSERT OR IGNORE INTO head VALUES(1,?)", (identity(initial),))

    def _mode(self):
        if not self.strict and not self.diagnostic:
            raise Rejected("SafetyPolicy required for updates. Diagnostic probes must opt in explicitly")
        contract = encode(dict(root=self.root, ranks=sorted(self.ranks), policy=self.state.contract)
                          if self.strict else {"diagnostic": True})
        row = self.db.execute("SELECT body FROM safety_contract").fetchone()
        if row and row[0] != contract:
            raise RecoveryRequired("cannot change or downgrade a session's safety contract")
        if not row:
            if self.db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone():
                raise RecoveryRequired("safety contract lost")
            if self.strict and (self.head != self.root or self.db.execute("SELECT 1 FROM events LIMIT 1").fetchone()):
                raise RecoveryRequired("unverified history cannot seed a trusted session")
            self.db.execute("INSERT INTO safety_contract VALUES (1,?)", (contract,))

    def _proof(self, version, values=None):
        if values is not None:
            self.db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?)",
                            (version, encode(values), identity([version, values])))
        row = self.db.execute("SELECT body,digest FROM evidence WHERE version=?", (version,)).fetchone()
        if not row or identity([version, json.loads(row[0])]) != row[1]:
            raise RecoveryRequired("missing or corrupt verified reference")
        if values is not None and row[0] != encode(values):
            raise RecoveryRequired("same-version output drift")
        return json.loads(row[0])

    async def _baseline(self, tx, base, changed, prior):
        if not self.db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone():
            if base != self.root or self.db.execute("SELECT 1 FROM events WHERE phase='reference'").fetchone():
                raise RecoveryRequired("trusted baseline lost")
            await asyncio.wait_for(self.state.reset(changed), self.timeout)
            try:
                values, hits = await asyncio.wait_for(
                    self.state.sample(base, changed, self.ranks), self.timeout)
            finally:
                await asyncio.wait_for(self.state.reset(changed), self.timeout)
            with self.db:
                self._proof(base, values)
                self._event(tx, "reference", version=base, digest=identity(values), hits=hits,
                            contract=self.state.contract, resources=identity(prior))
        await self._check_state(tx, base, "baseline", changed, prior)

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

    async def _check_state(self, tx, version, kind, changed, expected=None):
        if self.strict:
            self.state.reference = self._proof(self.root if kind == "apply" else version)
        if expected is not None and not (self.strict and kind == "baseline"):
            await asyncio.wait_for(self.state.restore(expected, changed), self.timeout)
        else:
            await asyncio.wait_for(self.state.reset(changed), self.timeout)
        try:
            verdict = await asyncio.wait_for(self.state.check(version, kind, changed), self.timeout)
        except (Exception, asyncio.CancelledError) as exc:
            with self.db:
                self._event(tx, "canary_error", version=version, kind=kind, error=repr(exc))
            raise
        with self.db:
            self._event(tx, "canary", version=version, kind=kind, verdict=verdict)
        if not verdict["ok"]:
            raise Rejected(f"{kind} canary rejected: {verdict.get('reason', 'verification failed')}")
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
        if self.strict:
            raise Rejected("use await loop.certify(version, **metrics) to recheck the measured state")
        with self.db:
            self._mode()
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
        if (self.adapter.ranks != self.ranks or len(rows) != len(self.ranks)
                or {r.get("rank") for r in rows} != self.ranks
                or any(r.get("tx") != tx or r.get("op") != op for r in rows)):
            raise ConnectionError(f"{op}: incomplete or stale collective")
        workers = {r["rank"]: (r.get("pid"), r.get("worker")) for r in rows}
        if (any(not pid or not key for pid, key in workers.values())
                or len(set(workers.values())) != len(workers)
                or (not replace and self.workers is not None and workers != self.workers)):
            raise ConnectionError(f"{op}: worker identity changed")
        self.workers = workers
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
            self._event(tx, op, workers=rows, elapsed_ms=(time.perf_counter()-start)*1000)
        return rows

    async def _change(self, base, target, kind):
        async with self.lock:
            tx, new = uuid.uuid4().hex, identity(target)
            changed = plan(self.version(base), target)
            with self.db:
                self._mode()
                if self.db.execute("SELECT 1 FROM pending").fetchone():
                    raise RecoveryRequired("resolve prior transaction first")
            if self.strict:
                try:
                    for name in changed:
                        static_check(name, target["slots"][name])
                except Rejected as exc:
                    with self.db:
                        self._store(target)
                        self._event(tx, "rejected", base=base, target=new, error=str(exc), stage="static")
                    raise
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
                    if self.strict:
                        await self._baseline(tx, base, changed, prior)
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
                            if self.strict and updated != prior:
                                raise Rejected("resource fingerprint changed")
                except (TimeoutError, asyncio.TimeoutError, ConnectionError):
                    raise  # delivery unknown, never race a late activation
                except Exception as exc:
                    failure = exc
                    with self.db:
                        self._event(tx, "decide_abort", error=repr(exc))
                    await self._rpc("abort", tx, base, base)
                    if self.state:
                        await self._check_state(tx, base, "abort", changed, prior)
                    if self.strict and kind == "restore":
                        raise RecoveryRequired("restore failed, retire the replica") from exc
                if failure is None and kind == "prewarm":
                    await self._rpc("abort", tx, base, base)
                    if self.state:
                        await self._check_state(tx, base, "prewarm", changed, prior)
                elif failure is None:
                    with self.db:
                        if self.state:
                            self._save_state(new, updated)
                        if self.strict:
                            self._proof(new, self.state.last)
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

    async def certify(self, version, **metrics):
        """Only attach a measured result after rechecking the running version under the gate."""
        if not self.strict:
            raise Rejected("diagnostic measurements cannot be certified")
        encode(metrics)
        async with self.lock:
            tx = uuid.uuid4().hex
            with self.db:
                self._mode()
                if version != self.head or self.db.execute("SELECT 1 FROM pending").fetchone():
                    raise RecoveryRequired("stale or unresolved measurement")
                fresh = version == self.root and not self.db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone()
                saved = None if fresh else self._load_state(version)
                self.db.execute("INSERT INTO pending VALUES(1,?)", (tx,))
                self._event(tx, "certify", version=version)
            try:
                await asyncio.wait_for(self.adapter.pause(), self.timeout)
                await self._rpc("inspect", tx, version, version)
                changed = list(self.version(version)["slots"])
                if fresh:
                    prior = await asyncio.wait_for(self.state.read(), self.timeout)
                    with self.db:
                        self._save_state(version, prior)
                    await self._baseline(tx, version, changed, prior)
                    saved = prior
                await self._check_state(tx, version, "certify", changed, saved)
                await asyncio.wait_for(self.adapter.resume(), self.timeout)
                with self.db:
                    self._event(tx, "evaluation", version=version, metrics=metrics, verified=True,
                                cold=self.state.cold_replay is not None)
                    self.db.execute("DELETE FROM pending WHERE tx=?", (tx,))
            except (Exception, asyncio.CancelledError) as exc:
                with self.db:
                    self._event(tx, "recovery_required", error=repr(exc))
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RecoveryRequired("measurement discarded, keep traffic fenced") from exc

    async def confirm_restart(self):
        """Operator must replace the entire group and fence traffic before calling."""
        async with self.lock:
            with self.db:
                self._mode()
            row = self.db.execute("SELECT tx FROM pending").fetchone()
            if not row:
                raise ValueError("no pending transaction")
            if self.strict:
                # Never turn a faulty baseline or an in-process retry into a trusted restart.
                prior = self.db.execute("SELECT detail FROM events WHERE tx=? AND phase='inspect' "
                                        "ORDER BY seq LIMIT 1", row).fetchone()
                if not prior or not self.db.execute("SELECT 1 FROM evidence WHERE version=?", (self.head,)).fetchone():
                    raise RecoveryRequired("no verified recovery point, start a new trusted session")
                retired = {w["worker"] for w in json.loads(prior[0])["workers"]}
            workers = await self._rpc("inspect", row[0], self.head, self.head, replace=True)
            if self.strict and any(w["worker"] in retired for w in workers):
                raise RecoveryRequired("old worker still present, replace the whole group")
            if self.db.execute("SELECT 1 FROM host_state LIMIT 1").fetchone():
                if self.state is None:
                    raise RecoveryRequired("restart requires host state verification")
                await self._check_state(row[0], self.head, "restart",
                                        list(self.version(self.head)["slots"]), self._load_state(self.head))
            with self.db:
                self._event(row[0], "restart_confirmed", version=self.head)
                self.db.execute("DELETE FROM pending WHERE tx=?", row)
