"""Verify the replica probe's SQLite evidence without executing stored code."""
import json
from contextlib import closing
from pathlib import Path
import sqlite3
from statistics import median
import sys

from .runtime import identity, plan
from .replica import check_capture
from .topology import Topology


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "damaged database")
        check(not db.execute("SELECT tx FROM pending").fetchall(), "pending change")
        (head,), = db.execute("SELECT version FROM head").fetchall()
        versions = {k: json.loads(v) for k, v in db.execute("SELECT id,body FROM versions")}
        states = {k: json.loads(v) for k, v in db.execute("SELECT version,body FROM host_state")}
        events = [(tx, phase, json.loads(detail)) for tx, phase, detail in
                  db.execute("SELECT tx,phase,detail FROM events ORDER BY seq")]
    check(all(identity(m) == k for k, m in versions.items()), "bad snapshot hash")
    host = versions[head]["host"]
    count = host["tp"]
    check(host["mode"] == "FULL_DECODE_ONLY" and host["bucket"] == 2, "wrong execution mode")
    ranks = set(range(count))
    groups = {}
    timings = {}
    evaluations = {}
    for tx, phase, data in events:
        if phase != "evaluation":
            groups.setdefault(tx, []).append((phase, data))
            continue
        metrics = data["metrics"]
        if "timing" in metrics:
            row = metrics["timing"]
            check(row["tx"] not in timings, "duplicate timing")
            timings[row["tx"]] = row
            evaluations[row["tx"]] = data["version"]
    check(groups and groups.keys() == timings.keys(), "incomplete measurements")
    meta = events[0][2]["metrics"]
    initial = meta["initial"]
    topology = None
    if "topology" in host:
        topology = Topology(**{k: v for k, v in host["topology"].items() if k != "order"})
        check(topology.spec() == host["topology"] and topology.size == topology.tp == count
              and topology.dcp == 1 and topology.ep == host["ep"], "invalid graph topology")
        topology.verify(initial)
    check([r["rank"] for r in initial] == list(range(count)), "bad initial ranks")
    check(all(r["version"] == head and not r["pending"] for r in initial), "unstable baseline")
    check(len({r["worker"] for r in initial}) == count, "duplicate worker")
    registry = [{"rank": r["rank"], "pid": r["pid"], "worker": r["worker"],
                 "nparam": r["nparam"], "pointers": r["pointers"]} for r in initial]
    check(head in states and all(s["ranks"] == registry for s in states.values()), "resident identity mismatch")
    signatures = {}
    eviction_count = 0

    def witness(key, samples):
        check([s["batch"] for s in samples] == [1, 2], "missing input size")
        result = []
        changed = plan(versions[head], versions[key])
        for batch, sample in enumerate(samples, 1):
            check(len(sample["tokens"]) == batch and all(len(t) == 4 for t in sample["tokens"]),
                  "wrong output size")
            check([r["rank"] for r in sample["ranks"]] == list(range(count)), "missing rank")
            for r in sample["ranks"]:
                check(r["buckets"] == [batch]*3 and r["banks"] <= 3, "incorrect graph dispatch")
                expected = {s: 3 if f"{s}@{batch}" in changed else 0 for s in host["sites"]}
                check(r["hits"] == expected, "marker mismatch")
                if key == head:
                    check(r["graphs"] == initial[r["rank"]]["graph_map"], "did not restore original graph")
                elif host["granular"]:
                    diff = {k for k, g in initial[r["rank"]]["graph_map"].items() if r["graphs"][k] != g}
                    check(diff == {x.rsplit("@", 1)[1] for x in changed}, "wrong graph scope")
            sig = [sample["tokens"], [r["hidden"] for r in sample["ranks"]]]
            if key != head:
                check((sig != signatures[head][batch-1]) ==
                      any(s.endswith(f"@{batch}") for s in changed), "candidate output scope mismatch")
            result.append(sig)
        check(signatures.setdefault(key, result) == result, "same-version output mismatch")

    witness(head, meta["native"])
    active = head
    summary = []
    for tx, phases in groups.items():
        kind, start = phases[0]
        target = start["target"]
        timing = timings[tx]
        label = timing["label"]
        scope = plan(versions[active], versions[target])
        check(start["base"] == active and sorted(scope) == sorted(start["affected"]), "broken version chain")
        expected = [kind, "inspect"]
        if label == "fail-prepare":
            expected += ["worker_failure"]
        else:
            expected += ["prepare", "materialize"]
            if label == "fail-activate":
                expected += ["worker_failure"]
            elif kind != "prewarm":
                expected += ["activate", "canary"]
        if label.startswith("fail-"):
            expected += ["decide_abort", "abort", "canary", "aborted"]
        elif kind == "prewarm":
            expected += ["abort", "canary", "prewarmed"]
        else:
            expected += ["decide_commit", "commit", "committed"]
        check([p for p, _ in phases] == expected, f"incomplete phases for {label}")
        check(timing["decision"] == expected[-1], "wrong terminal status")
        strategy = None
        for p, data in phases:
            if p == "canary":
                key = target if data["kind"] in ("apply", "restore") else active
                verdict = data["verdict"]
                check(data["version"] == key and verdict["ok"] ==
                      (label != "fail-canary" or data["kind"] == "abort"), "wrong canary decision")
                witness(key, verdict["samples"])
            if p == "decide_commit":
                check(data["version"] == target and target in states, "checkpoint missing")
            if p not in ("inspect", "prepare", "materialize", "activate", "abort", "commit", "worker_failure"):
                continue
            rows = data["workers"]
            if topology:
                topology.verify(rows)
            op = data.get("operation", p)
            check(len(rows) == count and {r["rank"] for r in rows} == ranks, "partial rank set")
            if p == "worker_failure":
                check([r["rank"] for r in rows if r.get("error")] == [count-1]
                      and label == "fail-"+op, "wrong injected fault")
            if p == "prepare":
                votes = {(r["strategy"], tuple(r["resident"])) for r in rows}
                check(len(votes) == 1, "graph vote disagreement")
                strategy, resident = votes.pop()
                check(strategy == ("reuse" if target in resident else "recapture"), "incorrect vote")
            if p == "materialize":
                try:
                    check_capture(head, strategy, versions[target], scope, rows)
                except RuntimeError as err:
                    raise ValueError(str(err)) from err
                check(timing["evicted"] == bool(rows[0]["evicted"]), "incorrect eviction flag")
                eviction_count += int(bool(rows[0]["evicted"]))
            for r in rows:
                init = initial[r["rank"]]
                check(r["pid"] == init["pid"] and r["worker"] == init["worker"]
                      and r["tx"] == tx and r["op"] == op, "bad transaction receipt")
                if r.get("error"):
                    check(p == "worker_failure", "unexpected rank failure")
                    continue
                want = target if op in ("activate", "commit") else active
                staged = op in ("prepare", "materialize", "activate")
                check(r["version"] == want and r["pending"] == (tx if staged else None)
                      and r["prepared"] == (target if staged else None), "bad worker state")
                if op == "materialize":
                    sizes = sorted({int(k.rsplit("@", 1)[1]) for k in scope})
                    expected_sizes = (sizes if host["granular"] else [1, 2]) if r["action"] == "recapture" else []
                    check(r["recaptured"] == expected_sizes and r["action"] == timing["action"],
                          "incorrect materialization")
        if expected[-1] == "committed":
            active = target
        check(evaluations[tx] == active, "wrong post-transaction head")
        summary.append(timing)
    labels = [r["label"] for r in summary]
    check(labels[:6] == ["fail-prepare", "prewarm", "fail-activate", "fail-canary", "warmed", "undo-warmed"]
          and labels[6:12] == [s+str(i) for i in range(3) for s in ("cold-", "undo-cold-")]
          and len(labels) >= 14 and labels[12:] == [s+str(i) for i in range((len(labels)-12)//2)
                                                     for s in ("cached-", "undo-cached-")],
          "missing fault or cache exercise")
    check(active == head and eviction_count > 0, "no eviction or incomplete restore")
    stats = {}
    for prefix in ("cold-", "cached-", "undo-"):
        selected = [s for s in summary if s["label"].startswith(prefix)]
        check(all(s["action"] == ("recapture" if prefix=="cold-" else "reuse") for s in selected),
              "unexpected cache result")
        stats[prefix.rstrip("-")] = {k: round(median(s[k] for s in selected), 3)
                                     for k in ("wall_ms", "gate_ms", "capture_ms", "verify_ms")}
    return dict(host=host, head=head, vllm=meta["vllm"], ascend=meta["ascend"],
                worker_pids=[r["pid"] for r in initial], sites=len(meta["inventory"]),
                events=len(events), versions=len(versions), transactions=len(groups),
                evictions=eviction_count, median_ms=stats, measurements=summary)


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2))
