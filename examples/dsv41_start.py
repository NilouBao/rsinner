"""Start an exclusive DS4.1 engine with a fresh evidence database."""
import asyncio
import json
import os
from pathlib import Path
import time
from lab2.config import settings


async def main():
    from examples.dsv41_run import exercise, validation_settings
    validation_settings(os.environ)
    name = os.environ.get("DS_RUN", "test")
    if Path(name + ".sqlite").exists():
        raise FileExistsError(name + ".sqlite")
    start = time.perf_counter()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    cfg = settings(dp=8, drafts=5, chunk=16640)
    cfg.update(worker_extension_cls="examples.dsv41_worker.Extension")
    print("CONFIG", json.dumps(cfg), flush=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**cfg))
    try:
        print("READY", time.perf_counter()-start, flush=True)
        await exercise(engine, cfg, name)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
