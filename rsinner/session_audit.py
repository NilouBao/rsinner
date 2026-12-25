"""Read-only evidence audit for closed exclusive Eager sessions. Never imports patches."""
import argparse
from itertools import groupby
import json
from pathlib import Path
import sqlite3

from .runtime import identity, plan
from .topology import Topology


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("BEGIN")
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "damaged database")
        require(not db.execute("SELECT tx FROM pending").fetchone(), "unresolved transaction")
        versions = {k: json.loads(v) for k, v in db.execute("SELECT id,body FROM versions")}
        require(all(identity(m) == k for k, m in versions.items()), "snapshot hash mismatch")
        head, = db.execute("SELECT version FROM head WHERE singleton=1").fetchone()
        roster = [list(r) for r in db.execute("SELECT rank,pid,worker FROM roster ORDER BY rank")]
        events = [(seq, tx, phase, json.loads(detail)) for seq, tx, phase, detail in
                  db.execute("SELECT seq,tx,phase,detail FROM events ORDER BY seq")]
        states = dict(db.execute("SELECT version,body FROM host_state"))
    finally:
        db.close()

    require(events and events[0][2] == "evaluation", "missing baseline")
    base = current = events[0][3]["version"]
    host = versions[base]["host"]
    require(host["mode"] == "exclusive-eager" and len(roster) == 1, "wrong protocol")
    topology = Topology()
    require(host["topology"] == topology.spec() and roster[0][0] == 0, "wrong worker layout")
    sites = set(host["sites"])

    def verification(v, expected):
        require(v["participants"] == roster and v["layout"] == topology.digest, "different worker")
        require(v["ok"] is expected and len(v["samples"]) == 1, "wrong replay verdict")
        sample, = v["samples"]
        result = sample["result"]
        require(sample["dp"] == 0 and result["reference"] == host["reference"], "reference drift")
        if expected:
            require(not v["errors"] and sample["hits"] == {s: [0] for s in sites},
                    "incomplete execution witness")
            require(result["ok"] is True and result["finite"] is True and result["tokens_match"] is True
                    and result["actual"] == result["reference"] and result["first_difference"] is None,
                    "invalid output evidence")
        return result

    verification(events[0][3]["metrics"]["baseline"], True)
    confirmed = {base}
    seen = {events[0][1]}
    rows = []
    rejected = 0
    for tx, group in groupby(events[1:], key=lambda x: x[1]):
        group = list(group)
        require(tx not in seen and tx, "interleaved or repeated transaction")
        seen.add(tx)
        phases = [e[2] for e in group]
        first = group[0][3]
        if phases == ["evaluation"]:
            require(first["version"] == current and first["metrics"].get("rejected")
                    and first["metrics"].get("source_digest"), "invalid static rejection")
            rejected += 1
            continue
        kind = phases[0]
        require(kind in ("apply", "restore") and first["base"] == current, "broken version chain")
        target = first["target"]
        require(first["affected"] and plan(versions[current], versions[target]) == first["affected"],
                "wrong impact plan")
        require(kind != "restore" or target in confirmed, "restore of unconfirmed version")
        committed = phases[-1] == "committed"
        full = [kind, "inspect", "prepare", "activate", "canary"]
        if committed:
            require(phases == full + ["decide_commit", "commit", "committed"]
                    and group[5][3]["version"] == target, "invalid commit")
        else:
            require(phases[-4:] == ["decide_abort", "abort", "canary", "aborted"],
                    "unconfirmed undo")
            prefix = phases[:-4]
            require(prefix == full[:len(prefix)] or prefix in (
                [kind, "inspect", "worker_failure"], [kind, "inspect", "prepare", "worker_failure"]),
                "invalid abort order")
        for seq, _, phase, data in group:
            if phase in ("inspect", "prepare", "activate", "commit", "abort", "worker_failure"):
                workers = data["workers"]
                topology.verify(workers)
                w, = workers
                require([w["rank"], w["pid"], w["worker"]] == roster[0] and w["tx"] == tx,
                        "stale worker receipt")
                if phase == "worker_failure":
                    require(w.get("error") and w["op"] == data["operation"], "missing failure")
                    continue
                pending = phase in ("prepare", "activate")
                require(w["op"] == phase and not w.get("error") and
                        w["version"] == (target if phase in ("activate", "commit") else current)
                        and w["pending"] == (tx if pending else None)
                        and w["prepared"] == (target if pending else None), "invalid receipt")
            if phase == "canary":
                undo = not committed and seq == group[-2][0]
                require(data["version"] == (current if undo else target) and
                        data["kind"] == ("abort" if undo else kind), "wrong canary version")
                verification(data["verdict"], committed or undo)
        rows.append(dict(tx=tx, seq=[group[0][0], group[-1][0]], kind=kind, base=current, target=target,
                         affected=first["affected"], result=phases[-1], gate_ms=group[-1][3]["gate_ms"]))
        if committed:
            confirmed.add(target)
            current = target
    require(head == current, "head mismatch")
    if rows:
        require(set(states) == confirmed and len(set(states.values())) == 1, "resource history drift")
        require(json.loads(states[base])["content"] == host["content"], "weight fingerprint mismatch")
    return dict(base=base, head=head, events=len(events), static_rejections=rejected,
                snapshots=len(versions), confirmed=len(confirmed), transactions=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    print(json.dumps(audit(parser.parse_args().database), indent=2))
