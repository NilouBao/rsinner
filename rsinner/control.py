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


class Loop:
    def __init__(self, path, adapter: Adapter, initial, timeout=60):
        self.adapter, self.timeout = adapter, timeout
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
        """)
        with self.db:
            self._store(initial)
            self.db.execute("INSERT OR IGNORE INTO head VALUES(1,?)", (identity(initial),))

    def _store(self, m):
        self.db.execute("INSERT OR IGNORE INTO versions VALUES(?,?)", (identity(m), encode(m)))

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

    async def restore(self, base, version):
        return await self._change(base, self.version(version), "restore")

    async def _rpc(self, op, tx, base, expected, candidate=None):
        rows = await asyncio.wait_for(self.adapter.broadcast(op, tx, base, candidate), self.timeout)
        pending = tx if op in ("prepare", "activate") else None
        if (len(rows) != len(self.adapter.ranks) or
                {r["rank"] for r in rows} != self.adapter.ranks or
                any(r["version"] != expected or r["pending"] != pending for r in rows)):
            raise RuntimeError(f"{op}: inconsistent workers {rows}")
        with self.db:
            self._event(tx, op, workers=rows)

    async def _change(self, base, target, kind):
        async with self.lock:
            tx, new = uuid.uuid4().hex, identity(target)
            changed = plan(self.version(base), target)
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
                await asyncio.wait_for(self.adapter.pause(), self.timeout)
                await self._rpc("inspect", tx, base, base)
                try:
                    await self._rpc("prepare", tx, base, base, target)
                    await self._rpc("activate", tx, base, new)
                except (TimeoutError, asyncio.TimeoutError, ConnectionError):
                    raise  # delivery unknown, never race a late activation
                except Exception as exc:
                    failure = exc
                    with self.db:
                        self._event(tx, "decide_abort", error=repr(exc))
                    await self._rpc("abort", tx, base, base)
                else:
                    with self.db:
                        self.db.execute("UPDATE head SET version=?", (new,))
                        self._event(tx, "decide_commit", version=new)
                    await self._rpc("commit", tx, base, new)
                await asyncio.wait_for(self.adapter.resume(), self.timeout)
                with self.db:
                    self._event(tx, "aborted" if failure else "committed")
                    self.db.execute("DELETE FROM pending")
            except Exception as exc:
                with self.db:
                    self._event(tx, "recovery_required", error=repr(exc))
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
            await self._rpc("inspect", row[0], self.head, self.head)
            with self.db:
                self._event(row[0], "restart_confirmed", version=self.head)
                self.db.execute("DELETE FROM pending WHERE tx=?", row)
