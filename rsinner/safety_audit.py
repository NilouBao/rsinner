"""Read-only integrity and evidence checks. Never import or execute a recorded candidate."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from .runtime import identity, plan
from .safety import compare


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "damaged database")
        (body,), = db.execute("SELECT body FROM safety_contract").fetchall()
        contract = json.loads(body)
        require("policy" in contract, "diagnostic session")
        (head,), = db.execute("SELECT version FROM head").fetchall()
        pending = [tx for tx, in db.execute("SELECT tx FROM pending")]
        versions = {k: json.loads(v) for k,v in db.execute("SELECT id,body FROM versions")}
        states = {k: json.loads(v) for k,v in db.execute("SELECT version,body FROM host_state")}
        proofs = {}
        for k, body, digest in db.execute("SELECT version,body,digest FROM evidence"):
            proofs[k] = json.loads(body)
            require(identity([k, proofs[k]]) == digest and k in versions, "corrupt proof")
        events = [(tx, p, json.loads(d)) for tx,p,d in db.execute(
            "SELECT tx,phase,detail FROM events ORDER BY seq")]
    require(all(identity(m) == k for k,m in versions.items()), "corrupt source snapshot")
    root, policy = contract["root"], contract["policy"]
    ranks = {str(r) for r in contract["ranks"]}
    references = [d for _,p,d in events if p == "reference"]
    require(len(references) == 1 and root in proofs and root in states, "no unique baseline")
    reference = references[0]
    require(reference["version"] == root and reference["contract"] == policy
            and reference["digest"] == identity(proofs[root])
            and reference["resources"] == identity(states[root]), "reference mismatch")
    for k,out in proofs.items():
        require(set(out) == ranks and states.get(k) == states[root], "state or rank mismatch")
        compare(proofs[root], out, policy["atol"], policy["rtol"])
    groups = {}
    for tx,p,d in events:
        groups.setdefault(tx, []).append((p,d))
    active = root
    report, verified = [], 0
    unresolved = []
    for tx, seq in groups.items():
        kind, start = seq[0]
        end, last = seq[-1]
        phases = [p for p,_ in seq]
        if kind == "rejected":
            require(len(seq) == 1, "static rejection followed by execution")
            report.append(dict(tx=tx, action=kind, terminal=end, error=start["error"]))
            continue
        require(kind in ("apply", "restore", "prewarm", "certify"), "missing start")
        require(start.get("base", start.get("version")) == active, "broken version chain")
        target = start.get("target", active)
        changed = (list(versions[active]["slots"]) if kind == "certify" else
                   plan(versions[active], versions[target]))
        if kind != "certify":
            require(sorted(changed) == sorted(start["affected"]), "incorrect dependency coverage")
        checks, rejected = [], []
        decision = False
        for i, (phase, data) in enumerate(seq):
            if "workers" in data:
                rows = data["workers"]
                require(len(rows) == len(ranks) and {str(w["rank"]) for w in rows} == ranks
                        and all(w["tx"] == tx and w["op"] == data.get("operation", phase) for w in rows),
                        "partial or stale receipts")
                if phase in ("activate", "commit", "abort"):
                    key = active if phase == "abort" else target
                    require(all(w["version"] == key for w in rows), "rank version mismatch")
            if phase == "canary":
                verdict = data["verdict"]
                if verdict["ok"] is not True:
                    rejected.append([data["kind"], verdict.get("reason", "failed")])
                    continue
                op = data["kind"]
                key = data["version"]
                want = target if op in ("apply", "restore") else active
                require(key == want, "wrong verification version")
                expected = root if op == "apply" else key
                require(expected in proofs and verdict["reference"] == identity(proofs[expected]),
                        "untrusted verification reference")
                if key in proofs:
                    require(verdict["output"] == identity(proofs[key]), "wrong replay output")
                coverage = verdict["hits"]
                require(set(coverage) == ranks and all(
                    all(type(h.get(k)) is int and h[k] > 0 for k in changed) for h in coverage.values()),
                    "missing execution evidence")
                if policy["cold"] and op in ("apply", "restore", "certify"):
                    require(verdict.get("cold") == verdict["output"], "missing cold check")
                checks.append(op)
            if phase == "decide_commit":
                require(not decision and not rejected and kind in ("apply", "restore")
                        and checks == ["baseline", kind] and target in proofs
                        and data["version"] == target and "activate" in phases[:i]
                        and phases.index("activate") < i-1 and seq[i-1][0] == "canary",
                        "commit without verification")
                decision = True
                active = target
            if phase == "evaluation":
                require(kind == "certify" and not rejected and checks[-1:] == ["certify"]
                        and data.get("verified") is True and data["version"] == active
                        and data["cold"] == policy["cold"], "unverified measurement")
                verified += 1
        if end == "committed":
            require(decision and phases[-2] == "commit", "unconfirmed commit")
        elif end == "recovery_required":
            unresolved.append(tx)
        elif end in ("aborted", "prewarmed"):
            require(not decision and "abort" in phases and checks[-1:] ==
                    (["abort"] if end == "aborted" else ["prewarm"]), "unverified undo")
        elif end == "restart_confirmed":
            require(checks[-1:] == ["restart"], "unverified restart")
        else:
            require(end == "evaluation", "incomplete change")
        report.append(dict(tx=tx, action=kind, affected=changed, terminal=end, checks=checks,
                           failed=rejected, gate_ms=last.get("gate_ms"), error=last.get("error")))
    require(active == head and unresolved == pending, "unresolved decision or incorrect head")
    return dict(root=root, head=head, ranks=sorted(ranks), events=len(events), verified_records=verified,
                state="recovery_required" if pending else "settled", pending=pending, transactions=report)


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2))
