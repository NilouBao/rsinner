"""Dry run on real module instances. The proposed edit never touches installed sources."""
import argparse
import json
from pathlib import Path
from transformers import Qwen3MoeForCausalLM
from rsinner.discovery import inventory, resolve, SourceWatch
from rsinner.aclgraph import NATIVE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/tiny")
    args = parser.parse_args()
    model = Qwen3MoeForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    sites = inventory(model)
    watch = SourceWatch(model)
    target = next(k for k in sites if k.startswith("attention:"))
    span = watch.index[target]["spans"][0]
    path = Path(span["file"])
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    lines[span["end"]-1] = lines[span["end"]-1].rstrip() + b"  # proposed change\n"
    edits = {path: b"".join(lines)}
    for select in ("attention", "attention:*"):
        selected = resolve(sites, [select, "ffn"])
        slots = {f"{s}@{n}": dict(source=NATIVE, deps=[]) for s in selected for n in (1, 2)}
        manifest = {"host": {"sites": selected}, "slots": slots}
        report = watch.scan(manifest, revisions=edits)
        print("SCAN", json.dumps(dict(selector=select, methods=list(sites), **report)), flush=True)
        if (len(report["direct"]) != (2 if select == "attention" else 4)
                or len(report["unbound"]) != (1 if select == "attention" else 0)
                or report["unknown"] or report["requires_review"] != (select == "attention")):
            raise RuntimeError("incorrect impact analysis")
    if path.read_bytes() != original:
        raise RuntimeError("installed source changed")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
