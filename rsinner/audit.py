"""Verify the offline SGLang probe from SQLite, without importing SGLang or executing patches."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from .runtime import identity, plan


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit_sglang(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "damaged database")
        require(not db.execute("SELECT 1 FROM pending").fetchone(), "unresolved transaction")
        versions = {k: json.loads(v) for k, v in db.execute("SELECT id, body FROM versions")}
        require(all(identity(m) == k for k, m in versions.items()), "snapshot hash mismatch")
        (head,), = db.execute("SELECT version FROM head").fetchall()
        events = [(tx, phase, json.loads(detail)) for tx, phase, detail in
                  db.execute("SELECT tx,phase,detail FROM events ORDER BY seq")]

    sites = versions[head]["host"]["sites"]
    require(versions[head]["host"]["engine"] == "sglang" and
            {"attention", "lm_head"} <= sites.keys() and ("mlp" in sites or "moe" in sites),
            "missing SGLang sites")
    require(events and events[0][1] == "evaluation", "missing baseline")
    native = events[0][2]["metrics"].get("probe")
    require(native is not None, "missing baseline probe")
    keys = ("pid", "nparam", "pointers")
    require(native["stage"] == "native" and native["version"] == head and
            native["nparam"] > 0 and len(native["tokens"]) == 3 and
            native["tokens"] != [42]*3, "invalid baseline or final head")
    current = head
    seen = set()
    rows = []
    steps = []
    tx = None
    changed = set()
    for key, phase, data in events:
        if phase in ("apply", "restore"):
            require(tx is None and key not in seen and len(rows) == len(steps)+1,
                    "overlapping or unmeasured change")
            tx, phases = key, []
            seen.add(key)
            target = data["target"]
            changed = set(plan(versions[current], versions[target]))
            require(data["base"] == current and changed and set(data["affected"]) == changed,
                    "broken version chain")
            kind = phase
        elif phase == "evaluation":
            require(data["metrics"].get("rollback_verified") is not False,
                    "restored output did not pass verification")
            row = data["metrics"].get("probe")
            require(row is not None, "missing probe metrics")
            require(tx is None and len(rows) == len(steps) and
                    data["version"] == row["version"] == current, "evaluation outside stable head")
            require(all(row[k] == native[k] for k in keys), "resident identity mismatch")
            require(set(row["hits"]) == set(sites) and min(row["hits"].values()) > 0,
                    "unobserved site")
            active = set(plan(versions[head], versions[current]))
            require(set(row["signals"]) == active, "probe markers disagree with version")
            if not active:
                require(row["tokens"] == native["tokens"], "restore output differs")
            for name in active:
                value = row["signals"][name]
                if name == "lm_head":
                    require(value == 42 and row["tokens"] == [42]*3, "head intervention absent")
                else:
                    require(value[0] > 0 and value[1] == 0, "hidden state intervention absent")
            rows.append(row)
        else:
            require(tx is not None and tx == key, "orphan phase")
            phases.append(phase)
            if phase in ("inspect", "prepare", "activate", "commit", "abort"):
                worker, = data["workers"]
                expected = target if phase in ("activate", "commit") else current
                pending = key if phase in ("prepare", "activate") else None
                require(worker["pid"] == native["pid"] and worker["rank"] == 0 and
                        worker["version"] == expected and worker["pending"] == pending,
                        "inconsistent worker receipt")
            if phase == "decide_commit":
                require(data["version"] == target, "incorrect commit decision")
            if phase == "decide_abort":
                require("injected failure" in data["error"], "unexpected build failure")
            if phase == "committed":
                require(phases == ["inspect", "prepare", "activate", "decide_commit", "commit",
                                   "committed"], "incomplete commit")
                require((kind == "restore") == (target == head), "unexpected restore target")
                current = target
            if phase == "aborted":
                require(phases == ["inspect", "decide_abort", "abort", "aborted"] and
                        kind == "apply", "incomplete abort")
                kind = "abort"
            if phase in ("committed", "aborted"):
                steps.append(dict(tx=tx, kind=kind, affected=sorted(changed), target=target,
                                  active=current))
                tx = None
    require(tx is None and current == head and len(rows) == len(steps)+1, "unfinished run")
    names = [row["stage"] for row in rows]
    require(names[:2] == ["native", "abort"] and steps[0]["kind"] == "abort" and
            names[-2:] == ["joint", "final"] and len(rows) == 4+2*len(sites),
            "missing probe stages")
    tested = set()
    for i in range(2, len(rows), 2):
        final = i == len(rows)-2
        site = names[i].removeprefix("patch-")
        expected = set(sites) if final else {site}
        if not final:
            tested.add(site)
            require(names[i:i+2] == ["patch-"+site, "restore-"+site], "unpaired probe")
        for step, kind in zip(steps[i-1:i+1], ["apply", "restore"]):
            require(step["kind"] == kind and set(step["affected"]) == expected, "wrong patch scope")
    require(tested == set(sites), "missing individual tests")
    return dict(model=versions[head]["host"]["model"], head=head, sites=sites,
                versions=len(versions), events=len(events), pending=0, steps=steps, rows=rows)


if __name__ == "__main__":
    print(json.dumps(audit_sglang(sys.argv[1]), indent=2, ensure_ascii=False))
