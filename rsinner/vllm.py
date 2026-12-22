"""AsyncLLM integration for a single externally drained eager replica."""
from .runtime import Slots


class WorkerExtension:
    def rsi_install(self, manifest):
        if not self.vllm_config.model_config.enforce_eager:
            raise RuntimeError("only eager workers supported")
        if hasattr(self, "_rsi_slots"):
            raise RuntimeError("already installed")
        slots = Slots(self.rank, manifest)
        self.model_runner.rsi_slots = self._rsi_slots = slots
        return slots.rpc("inspect", None, None)

    def rsi_transition(self, *args):
        return self._rsi_slots.rpc(*args)


class VLLMAdapter:
    def __init__(self, engine, ranks, gate):
        self.engine, self.ranks, self.gate = engine, set(ranks), gate

    async def pause(self):
        await self.gate.close_and_drain()
        await self.engine.pause_generation(mode="wait")
        await self.gate.assert_idle_and_synchronize()

    async def broadcast(self, op, tx, base, candidate):
        return await self.engine.collective_rpc(
            "rsi_transition", args=(op, tx, base, candidate))

    async def resume(self):
        await self.engine.resume_generation()
        await self.gate.open()
