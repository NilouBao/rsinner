"""Reconcile the controller journal with RPC acknowledgements, worker counters and requests."""
from contextlib import closing
import csv
import json
import sqlite3
from analysis2 import src, part, events, phases, fmt, rounds


def export(data):
    with (src / 'transactions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        rows = [{k: v for k, v in tx.items() if k != 'workers'} for tx in data['changes']]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (src / 'timeline.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')),
                                      encoding='utf-8')


def journal(ph):
    uri = (src / f'loop-{ph}.sqlite').as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        versions = {k: json.loads(s) for k, s in db.execute('select id,body from versions')}
        transactions, evaluations = {}, []
        for seq, tx, op, detail in db.execute('select seq,tx,phase,detail from events order by seq'):
            if op == 'evaluation':
                evaluations.append((seq, tx, json.loads(detail)))
            else:
                transactions.setdefault(tx, {})[op] = (seq, json.loads(detail))
    return versions, transactions, evaluations


def build():
    if not __debug__:
        raise RuntimeError('Run without -O')
    txs, points, hosts, request_links, sources = [], [], {}, {}, {}
    confirm = 0
    for ph in phases:
        if not part('installed', ph):
            continue
        initial = part('installed', ph)[0]['rows']
        hosts[ph] = [{k: w[k] for k in ('rank','pid','ptr','nparam')} for w in initial]
        base = initial[0]['version']
        versions, db_events, evaluations = journal(ph)
        topology = versions[base]['host'].get('topology')
        size = len(initial)
        for key, body in versions.items():
            saved = body['slots']['sample']['source']
            assert saved.endswith("ctx.dispatch('stock', *args, **kw)") == (key == base)
            sources[key] = dict(source=saved, plugin_sha256=body['host']['plugin'])
        current, current_tx = base, None
        rpc, pending_requests, phase_round = [], [], 0
        previous_objects = begin = end = None
        for r in events:
            if r['phase'] != ph:
                continue
            ev = r['event']
            if ev == 'rpc':
                rpc.append(r)
            if ev == 'switch':
                assert not pending_requests and not begin
                assert [v['op'] for v in rpc] == ['inspect','prepare','activate','commit']
                key = rpc[0]['tx']
                assert all(v['tx'] == key and v['acks'] == size for v in rpc)
                journal_row = db_events.pop(key)
                op = 'restore' if r['method'] == 'stock' else 'apply'
                seq, spec = journal_row[op]
                assert spec['affected'] == ['sample'] and spec['base'] == current == r['old']
                assert spec['target'] == r['new'] and (r['new'] == base) == (op == 'restore')
                manifest = versions[r['new']]
                assert manifest['host'] == versions[base]['host']
                assert manifest['slots']['sample']['source'].endswith(
                    "ctx.dispatch(" + repr(r['method']) + ", *args, **kw)")
                objs = {}
                for v in rpc:
                    name = v['op']
                    workers = journal_row[name][1]['workers']
                    assert [w['rank'] for w in workers] == list(range(size))
                    assert all(w['pid'] == initial[w['rank']]['pid'] for w in workers)
                    objs[name] = [w['objects']['sample'] for w in workers]
                assert objs['inspect'] == objs['prepare'] and objs['activate'] == objs['commit']
                assert previous_objects is None or previous_objects == objs['inspect']
                changes = list(zip(objs['inspect'], objs['commit']))
                assert len(changes) == size and all(old != new for old, new in changes)
                previous_objects = objs['commit']
                current = r['new']
                current_tx = dict(switch_no=len(txs)+1, phase=ph, local_time=fmt(r['ts']),
                                  op=op, tx=key, tag=r['tag'], method=r['method'],
                                  old=r['old'], new=current, ms=round(r['ms'],3),
                                  seq_start=seq, seq_commit=journal_row['committed'][0],
                                  changed_ranks=len(changes), workers=changes,
                                  **{v['op']+'_ms':round(v['ms'],4) for v in rpc},
                                  first_round=None, last_round=None, first_request=None,
                                  last_request=None, requests=0, calls=0, fast=0)
                txs.append(current_tx)
                rpc = []
            if ev == 'workers':
                assert all(w['version'] == current for w in r['rows'])
                if r['tag'].endswith('-begin'):
                    assert begin is None
                    begin = r
                elif r['tag'].endswith('-end'):
                    end = r
                else:
                    assert r['tag'] == 'restored' and current == base
            if ev == 'request':
                assert r['version'] == current
                assert r['id'] not in request_links
                request_links[r['id']] = dict(round_no=None, switch_no=None, tx=None)
                if r['kind'] not in ('warm','prefill_warm'):
                    assert begin and r['tag']+'-begin' == begin['tag']
                    pending_requests.append(r)
            if ev == 'round':
                assert r is rounds[len(points)]
                assert r['tag']+'-end' == end['tag'] and r['version'] == current
                seq, eval_id, measurement = evaluations[phase_round]
                assert measurement['version'] == current
                phase_round += 1
                if r['kind'] == 'confirm':
                    confirm += 1
                for field in ('hits','fast','drafts','checks','failures'):
                    values = [b.get(field,0)-a.get(field,0) for a,b in zip(begin['rows'],end['rows'])]
                    if topology:
                        assert min(values) >= 0 and sum(values) == r.get(field,0)
                        if field == 'hits':
                            hit = {i // topology['tp'] for i, n in enumerate(values) if n}
                            assert hit == {q['dp_rank'] for q in pending_requests}
                    else:
                        assert values == [r.get(field,0)] + [0]*7, (ph,r['tag'],field,values)
                assert len(pending_requests) == r['n'] and r['hits'] > 0
                assert r['method'] == (current_tx['method'] if current_tx else 'stock')
                assert r['method'] != 'stock' or r['fast'] == 0
                row = dict(round_no=len(points)+1, confirm_no=confirm if r['kind']=='confirm' else None,
                           phase_round=phase_round, phase=ph, time=fmt(r['ts']), tag=r['tag'],
                           kind=r['kind'], method=r['method'], version=current, eval_tx=eval_id,
                           eval_seq=seq, switch_no=current_tx['switch_no'] if current_tx else None,
                           tx=current_tx['tx'] if current_tx else None, n=r['n'],
                           first_request=pending_requests[0]['id'], last_request=pending_requests[-1]['id'],
                           calls=r['hits'], fast=r['fast'], tps=r['tps'], tpot=r['tpot'], ttft=r['ttft'])
                points.append(row)
                for q in pending_requests:
                    request_links[q['id']] = {k:row[k] for k in ('round_no','switch_no','tx')}
                if current_tx:
                    assert current_tx['seq_commit'] < seq
                    if current_tx['first_round'] is None:
                        current_tx['first_round'] = row['round_no']
                        current_tx['first_request'] = row['first_request']
                    current_tx.update(last_round=row['round_no'], last_request=row['last_request'])
                    for attr, key in [('requests','n'),('calls','calls'),('fast','fast')]:
                        current_tx[attr] += row[key]
                pending_requests = []
                begin = end = None
        assert not db_events and phase_round == len(evaluations) and current == base
        assert not (rpc or begin or pending_requests) and part('workers', ph)[-1]['tag']=='restored'
    assert len(points) == len(rounds) and len(txs) == len(part('switch'))
    applied = [v for v in txs if v['op']=='apply']
    restored = [v for v in txs if v['op']=='restore']
    assert all(v['fast'] > 0 and v['requests'] for v in applied)
    assert all(v['fast'] == 0 for v in restored)
    served = [v for v in restored if v['requests']]
    totals = dict(apply=len(applied), restore=len(restored), restore_with_requests=len(served),
                  restore_without_requests=len(restored)-len(served),
                  restore_requests=sum(v['requests'] for v in served),
                  restored_calls=sum(v['calls'] for v in served),
                  applied_fast=sum(v['fast'] for v in applied), confirm=confirm,
                  distinct_candidates=len({v['method'] for v in applied}),
                  changed_rank_objects=sum(v['changed_ranks'] for v in txs))
    return dict(changes=txs, rounds=points, hosts=hosts, totals=totals, requests=request_links,
                sources=sources)


if __name__ == '__main__':
    evidence = build()
    print(evidence['totals'])
