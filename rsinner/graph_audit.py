"""Read-only validator for examples/graph_probe.py. Does not execute stored functions."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from .runtime import identity, plan


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(db_path):
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "damaged database")
        check(not db.execute("SELECT 1 FROM pending").fetchone(), "transaction still pending")
        versions = {k: json.loads(v) for k, v in db.execute("SELECT id, body FROM versions")}
        check(all(identity(m) == k for k, m in versions.items()), "bad snapshot hash")
        (head,), = db.execute("SELECT version FROM head").fetchall()
        events = [(tx, phase, json.loads(detail)) for tx, phase, detail in
                  db.execute("SELECT tx,phase,detail FROM events ORDER BY seq")]
    return validate_events(versions, head, events)


def validate_events(versions, head, events):
    sites = set(versions[head]["slots"])
    host = versions[head]["host"]
    size = host["bucket"]
    check(host["mode"] == "FULL_DECODE_ONLY" and size in (1, 2), "wrong graph mode")
    check(set(host["sites"]) == sites and sites, "wrong site inventory")
    groups = {frozenset([k]) for k in sites} | {frozenset(sites)}
    check(len(events) == 2 + 32*len(groups), "incomplete graph run")
    check(len(versions) == 1+len(groups), "wrong number of snapshots")
    rows = []
    banks = {}
    seen = set()
    live = head

    def probe(event, stage, changed, action=None):
        (_, phase, data) = event
        check(phase == "evaluation" and data["version"] == live, "misplaced evaluation")
        r = data["metrics"]["probe"]
        check(r["stage"] == stage and not r["pending"] and r["version"] == live, "wrong stage/version")
        check(r["shadow"] == (stage == "python-only"), "invalid negative control")
        check(len(r["tokens"]) == 4 and r["replay_delta"] == 3, "decode did not fully replay")
        check(r["python_delta"] == dict.fromkeys(sites, 0), "unexpected Python forward")
        check(r["hits"] == {s: 3 if s in changed else 0 for s in sites}, "missing NPU marker")
        check(len(set(r["graph"])) == size and r["hidden"] and r.get("bucket", 1) == 1,
              "missing graph identity or decoder output")
        if size == 2 or "buckets" in r:
            check(r["buckets"] == [1, 1, 1], "mixed graph sizes in single-request decode")
        if size == 2:
            pair = r["pair"]
            check(pair["bucket"] == 2 and pair["buckets"] == [2, 2, 2] and pair["replay_delta"] == 3 and
                  pair["replays"] == r["replays"] + 3 and pair["hidden"] and
                  len(pair["tokens"]) == 4, "missing two-request replay")
            check(all(pair[k] == r[k] for k in ("stage", "pid", "nparam", "pointers", "graph",
                  "hits", "python_delta", "version", "shadow", "pending")), "paired batch mismatch")
        if rows:
            check(all(r[k] == rows[0][k] for k in ("pid", "nparam", "pointers")),
                  "worker or parameter addresses changed")
        if live in banks:
            old = banks[live]
            check(old["graph"] == r["graph"], "graph was not reused")
            check(old["tokens"] == r["tokens"], "token mismatch for same graph")
            check(old["hidden"] == r["hidden"], "hidden state mismatch for same graph")
            check(old["replays"]+3*size == r["replays"], "replay count mismatch")
            if size == 2:
                check(old["pair"]["tokens"] == pair["tokens"], "paired token mismatch")
                check(old["pair"]["hidden"] == pair["hidden"], "paired hidden state mismatch")
        else:
            check(all(set(b["graph"]).isdisjoint(r["graph"]) for b in banks.values()),
                  "graph ID reused across versions")
            if changed:
                check(r["hidden"] != rows[0]["hidden"], "candidate left hidden state unchanged")
                if size == 2:
                    check(pair["hidden"] != rows[0]["pair"]["hidden"], "paired intervention absent")
        banks[live] = r
        rows.append(dict(r, action=action, same_hidden_as_native=not rows or r["hidden"] == rows[0]["hidden"]))

    probe(events[0], "native", set())
    probe(events[1], "python-only", set())
    for i in range(2, len(events), 32):
        label = events[i+7][2]["metrics"]["probe"]["stage"].removeprefix("capture-")
        group = frozenset(label.split("+"))
        check(group in groups, "duplicate or unknown group")
        groups.remove(group)
        for j, stage in enumerate(("capture", "restore", "reuse", "final")):
            first = i+j*8
            changes = events[first:first+7]
            tx, kind, start = changes[0]
            check(tx not in seen and all(x[0] == tx for x in changes), "broken transaction")
            seen.add(tx)
            check([x[1] for x in changes] == ["apply" if j%2 == 0 else "restore", "inspect",
                  "prepare", "activate", "decide_commit", "commit", "committed"], "bad phases")
            target = start["target"]
            check(start["base"] == live and changes[4][2]["version"] == target, "broken chain")
            check((target == head) == (kind == "restore"), "incorrect rollback target")
            check(set(plan(versions[live], versions[target])) == set(start["affected"]) == group,
                  "incorrect patch scope")
            action = "recapture" if j == 0 else "reuse"
            for _, phase, data in [changes[x] for x in (1, 2, 3, 5)]:
                w, = data["workers"]
                expected = live if phase in ("inspect", "prepare") else target
                check(w["rank"] == 0 and w["pid"] == rows[0]["pid"] and
                      w["version"] == expected, "worker receipt mismatch")
                check(w["pending"] == (tx if phase in ("prepare", "activate") else None),
                      "worker transaction mismatch")
                if phase == "prepare":
                    check(w["action"] == action, "unexpected recapture or reuse")
            live = target
            probe(events[first+7], stage+"-"+label, group if j%2 == 0 else set(), action)
            check(changes[5][2]["workers"][0]["graph"] == rows[-1]["graph"], "wrong committed graph")
    check(live == head and not groups, "incomplete restore")
    return dict(host=host, head=head, versions=len(versions), events=len(events), pending=0,
                transactions=len(seen), replays=size*sum(r["replay_delta"] for r in rows), rows=rows)


if __name__ == "__main__":
    print(json.dumps(validate(sys.argv[1]), indent=2))
