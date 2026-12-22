"""Cross-check a completed DS4.1 eight-rank exercise without importing vLLM or torch."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

from rsinner import identity
from rsinner.safety_audit import audit, require
from examples.dsv41_worker import BASE, GOOD, BAD, NONFINITE, SLOT


def check_workers(rows, installed):
    require([w["rank"] for w in rows] == list(range(8)), "missing, reordered or duplicate rank")
    for w, old in zip(rows, installed):
        require((w["worker"], w["pid"]) == (old["worker"], old["pid"]), "worker changed")


def check_replay(record, phase, data, installed, reference, bad, *, raw_proof=False):
    require(record["key"] == data["version"], "replay version")
    checks = record["checks"]
    check_workers(checks, installed)
    outputs, hits = {}, {}
    graphs = mismatches = calls = 0
    for w, base in zip(checks, reference):
        rank = str(w["rank"])
        trace = w["trace"]
        require(len(w["tokens"]) == 4 and w["tokens"] == base["tokens"], "token drift")
        require(w["graph_replays"] > 0 and len(trace) == len(base["trace"]) > 0, "missing calls")
        graphs += w["graph_replays"]
        for e, orig in zip(trace, base["trace"]):
            require(e["finite"] == 1 and e["raw"] == orig["raw"], "raw logits drift")
            require((e["shape"], e["dtype"]) == (orig["shape"], orig["dtype"]), "layout drift")
            require(e["ok"] == (e["raw"] == e["output"]) == (not bad), "wrong paired result")
            mismatches += 1 - e["ok"]
        hits[rank] = {SLOT: len(trace)}
        calls += len(trace)
        outputs[rank] = dict(tokens=w["tokens"], paired=[e["ok"] for e in trace],
                             layout=[[e["dtype"], e["shape"]] for e in trace])
        if raw_proof:
            outputs[rank]["raw"] = [e["raw"] for e in trace]
    verdict = data if phase == "reference" else data["verdict"]
    require(verdict["hits"] == hits and verdict.get("ok", True) is (not bad), "coverage or verdict")
    require(identity(outputs) == verdict.get("digest", verdict.get("output")), "replay proof mismatch")
    return dict(kind=data.get("kind", phase), version=record["key"], ms=record["ms"],
                graphs=graphs, calls=calls, mismatches=mismatches)


def summarize(path):
    path = Path(path).with_suffix(".sqlite")
    result = audit(path)
    root = result["root"]
    require(result["state"] == "settled" and result["head"] == root
            and result["verified_records"] == 2, "incomplete run")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = {}
        for tx, phase, detail in db.execute("SELECT tx,phase,detail FROM events ORDER BY seq"):
            events.setdefault(tx, []).append((phase, json.loads(detail)))
        manifests = {k: json.loads(v) for k, v in db.execute("SELECT id,body FROM versions")}
        states = {k: json.loads(v) for k, v in db.execute("SELECT version,body FROM host_state")}
    host = manifests[root]["host"]
    lines = path.with_suffix(".records").read_text(encoding="utf-8").splitlines()
    require(lines[0].startswith("CONFIG ") and json.loads(lines[0][7:]) == host["config"], "config")
    require(lines[1].startswith("READY ") and all(x.startswith("DS7 ") for x in lines[2:]), "records")
    rows = [json.loads(x[4:]) for x in lines[2:]]
    require([r["event"] for r in rows[:2]+rows[-2:]] == ["installed", "warm", "pass", "end"],
            "missing start or finish")
    installed = rows[0]["rows"]
    check_workers(installed, installed)
    require(len({w["worker"] for w in installed}) == 8 and
            all(w["version"] == root and not w["pending"] for w in installed), "installation")
    resources = states[root]["ranks"]
    check_workers(resources, installed)
    for old, res in zip(installed, resources):
        require(res["pointers"] == old["pointers"] and res["counters"] == res["nparam"] == old["nparam"]
                and list(res["projection"]) == old["heads"] and old["heads"], "parameter coverage")
    require(rows[0]["head"] == rows[-2]["head"] == rows[-1]["head"] == root
            and not rows[-1]["fenced"] and rows[-2]["events"] == result["events"], "final state")
    expected = ["static", "apply-1", "certified", "restore-1", "scale-x2", "partial-activation",
                "non-finite"] + [f"{op}-{i}" for i in range(2, 6) for op in ("apply", "restore")] + ["final"]
    require([r["label"] for r in rows if r["event"] == "step"] == expected
            and len(events) == len(expected), "expected five full rounds")
    items = iter(rows[2:-2])
    steps, baseline, head = [], None, root
    for label, (tx, group) in zip(expected, events.items()):
        start = next(items)
        require(start["event"] == "start" and start["label"] == label and start["base"] == head,
                "transaction start")
        target = group[0][1].get("target", head)
        expected_src = {"static": "def build(d): return lambda x: x.zero_()", "scale-x2": BAD,
                        "non-finite": NONFINITE, "final": BASE}.get(
                            label, BASE if label.startswith("restore-") else GOOD)
        require(manifests[target]["slots"] == {SLOT: dict(source=expected_src, deps=[])}
                and manifests[target]["host"] == host, "unexpected candidate")
        decision = group[-1][0]
        fail = label in {"partial-activation", "scale-x2", "non-finite"}
        want = ("aborted" if fail else "rejected" if label == "static" else
                "evaluation" if label in ("certified", "final") else "committed")
        require(decision == want, "unexpected decision")
        replays, split, activate_ms, reason = [], [], None, None
        for phase, d in group:
            if "workers" in d:
                check_workers(d["workers"], installed)
                if phase in ("abort", "commit"):
                    require(all(w["pending"] is None for w in d["workers"]), "residual transaction")
            if phase == "worker_failure":
                require(label == "partial-activation" and d["operation"] == "activate", "worker failure")
                split = [w["rank"] for w in d["workers"] if w.get("error")]
                require(split == [7] and [w["version"] for w in d["workers"]] == [target]*7+[head],
                        "unexpected split")
            if phase == "activate":
                activate_ms = d["elapsed_ms"]
            if phase in ("reference", "canary"):
                record = next(items)
                require(record["event"] == "replay", "missing replay")
                if phase == "reference":
                    baseline = record["checks"]
                bad = label in ("scale-x2", "non-finite") and d.get("kind") == "apply"
                replays.append(check_replay(record, phase, d, installed, baseline, bad,
                                            raw_proof=host.get("validation", {}).get("raw_proof", False)))
        require(bool(split) == (label == "partial-activation"), "missing split")
        if fail or decision == "rejected":
            blocked = next(items)
            require(blocked["event"] == "blocked" and blocked["label"] == label, "missing failure")
            reason = blocked["reason"]
        if label in ("scale-x2", "non-finite"):
            require(any(r["mismatches"] and r["version"] == target for r in replays), "fault not run")
        if decision == "committed":
            head = target
        step = next(items)
        require((step["event"], step["tx"], step["label"], step["decision"], step["version"])
                == ("step", tx, label, decision, head), "step receipt")
        require(step["gate_ms"] == group[-1][1].get("gate_ms")
                and sum(r["ms"] for r in replays) == step["times"].get("replay", 0), "timings")
        steps.append(dict(step, base=start["base"], target=target, activate_ms=activate_ms,
                          reason=reason, replays=replays, failed_ranks=split))
    require(next(items, None) is None and head == root, "unmatched events")
    sweeps = [r for s in steps for r in s["replays"]]
    require(rows[1]["requests"] == 8 and rows[-2]["total_requests"] == 8*(1+len(sweeps)), "requests")
    metrics = {}
    for kind in ("apply", "restore"):
        group = [s for s in steps if s["label"].startswith(kind+"-")]
        metrics[kind] = dict(
            wall_ms=median(s["wall_ms"] for s in group),
            activate_ms=median(s["activate_ms"] for s in group),
            rpc_ms=median(s["times"]["ds_transition"] for s in group),
            replay_ms=median(s["times"]["replay"] for s in group),
            resources_ms=median(s["times"]["ds_resources"] for s in group),
            check_share=sum(s["times"]["replay"]+s["times"]["ds_resources"] for s in group)
                        / sum(s["wall_ms"] for s in group))
    def timestamp(row):
        return datetime.fromtimestamp(row["ts"], timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    if "validation" in host:
        for kind, values in metrics.items():
            group = [s for s in steps if s["label"].startswith(kind+"-")]
            for name in ("sync", "parameters", "projection"):
                key = "resource_" + name
                values[key + "_ms"] = median(s["times"][key] for s in group)
    return dict({k: host[k] for k in ("validation",) if k in host},
                model=host["model"], package=host["package"], image=host["image"], config=host["config"],
                ready_s=float(lines[1][6:]), start=timestamp(rows[2]), end=timestamp(rows[-1]),
                steps=steps, metrics=metrics, events=result["events"], head=head, pending=result["pending"],
                ranks=resources, sweeps=len(sweeps), requests=rows[-2]["total_requests"],
                tokens=[w["tokens"] for w in baseline],
                digests={s: sha256(path.with_suffix(s).read_bytes()).hexdigest() for s in (".sqlite", ".records")},
                **{k: sum(r[k] for r in sweeps) for k in ("calls", "graphs", "mismatches")})


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
