"""Host-owned state hooks. Never serialize device pointers or the contents of KV caches."""
import inspect
import json
from .runtime import encode


async def call(fn, *args):
    value = fn(*args)
    if inspect.isawaitable(value):
        return await value
    return value


class StatePolicy:
    """All callbacks run inside the exclusive gate, including trusted canary requests.

    snapshot: return stable JSON host settings, not live tensors.
    install: restore those settings. invalidate: drain and reset transient state.
    verify: check the effective implementation, return True or {"ok": bool, ...}.
    """
    def __init__(self, *, snapshot, install, invalidate, verify):
        self.snapshot = snapshot
        self.install = install
        self.invalidate = invalidate
        self.verify = verify

    async def read(self):
        value = await call(self.snapshot)
        if not isinstance(value, dict):
            raise TypeError("expected a JSON state object")
        return json.loads(encode(value))

    async def restore(self, saved, changed):
        if await call(self.install, json.loads(encode(saved))) is not True:
            raise RuntimeError("host settings restore failed")
        if await self.read() != saved:
            raise RuntimeError("restored state mismatch")
        await self.reset(changed)

    async def reset(self, changed):
        if await call(self.invalidate, tuple(changed)) is not True:
            raise RuntimeError("transient state invalidation failed")

    async def check(self, version, kind, changed):
        try:
            verdict = await call(self.verify, version, kind)
            if isinstance(verdict, bool):
                verdict = {"ok": verdict}
            if not isinstance(verdict, dict) or type(verdict.get("ok")) is not bool:
                raise ValueError("canary must provide an explicit boolean verdict")
            return json.loads(encode(verdict))
        finally:
            # Do not let a verification request populate caches for the next caller.
            await self.reset(changed)
