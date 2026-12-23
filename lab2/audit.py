"""Verify run2h output hashes, per-rank commits, snapshots and original source bundles."""
from analysis2 import *
import hashlib, sqlite3, tarfile
import lineage
from contextlib import closing

def digest(b):
    return hashlib.sha256(b).hexdigest()

def ids_digest(ids):
    return digest(json.dumps(ids).encode())

def audit():
    for line in (src/'remote.sha256').read_text().splitlines():
        sha,name=line.split()
        assert digest((src/name).read_bytes())==sha,name
    for name in ('records.jsonl','usage.jsonl','tokens.jsonl'):
        lines=(src/name).read_text(encoding='utf-8').splitlines()
        assert len(lines)==len(read(name)),name
    inputs=json.loads((src/'samples.json').read_text())
    assert len(inputs)==4 and all(len(r['ids'])==r['n'] and ids_digest(r['ids'])==r['sha'] for r in inputs)
    assert len(requests)==len(tokens)==len(read('tokens.jsonl'))
    assert len(set(q['id'] for q in requests))==len(requests)
    for q in requests:
        ids=tokens[q['phase'],q['seq']]
        assert len(ids)==q['k'] and ids_digest(ids)==q['sha'],q['id']
        r=inputs[q['idx']]
        assert (r['trace'],r['req'])==(q['trace'],q['req'])
        assert (q['n']==r['n'] or q['kind']=='warm') and q['k']<=r['k']
        assert 0<q['first']<=q['wall']
    states={}
    report=dict(phases=states,requests=len(requests),matched_output_digests=len(tokens),
                checked_inputs=len(inputs),rounds=len(rounds),switches=len(part('switch')),
                matched_remote_sha256=4)
    for ph in phases:
        check=dict(reversed(l.split()) for l in (src/f'code-{ph}.txt').read_text().splitlines())
        with tarfile.open(src/f'code-{ph}.tar.gz') as t:
            for f,sha in check.items():
                assert digest(t.extractfile(f).read())==sha,(ph,f)
        assert check['lab2/plugin.py']==part('start',ph)[0]['host']['plugin']
        info=states[ph]=dict(source_files_verified=len(check),ready=bool(part('ready',ph)))
        if not part('installed',ph):continue
        initial=part('installed',ph)[0]['rows']
        base=initial[0]['version']
        signatures=[(r['rank'],r['pid'],r['ptr']) for r in initial]
        cfg=part('start',ph)[0]['host']['config']
        size=cfg['tensor_parallel_size']*cfg['data_parallel_size']
        assert [x[0] for x in signatures]==list(range(size))
        current=base
        acc=[]
        for r in events:
            if r['phase']!=ph:continue
            ev=r['event']
            if ev=='switch':
                assert current==r['old']
                current=r['new']
            if ev=='workers':
                assert all(w['version']==current for w in r['rows'])
                assert [(w['rank'],w['pid'],w['ptr']) for w in r['rows']]==signatures
            if ev=='request':
                assert r['version']==current
                if r['kind'] not in ('warm','prefill_warm'):acc.append(r)
            if ev=='round':
                assert all(a['version']==r['version'] and a['tag']==r['tag'] for a in acc)
                expected=metric(acc)
                assert all(math.isclose(expected[k],r[k],rel_tol=1e-8) for k in ('n','tps','tpot','wall','ttft'))
                acc=[]
        assert not acc
        db_uri=(src/f'loop-{ph}.sqlite').as_uri()+'?mode=ro'
        with closing(sqlite3.connect(db_uri,uri=True)) as db:
            assert db.execute('pragma integrity_check').fetchone()==('ok',)
            assert not db.execute('select * from pending').fetchall()
            assert db.execute('select version from head').fetchone()[0]==current==base
            versions=list(db.execute('select id,body from versions'))
            for key,body in versions:assert digest(body.encode())==key
            spec=json.loads(dict(versions)[base])['host'].get('topology')
            if spec:
                from rsinner import Topology
                layout=Topology(**{k:v for k,v in spec.items() if k!='order'})
                assert spec==layout.spec() and layout.size==size
                assert (layout.tp,layout.dp)==(cfg['tensor_parallel_size'],cfg['data_parallel_size'])
                layout.verify(initial)
                ref=part('baseline_sweep',ph)[0]['evidence']
                assert ref['ok'] and len(ref['samples'])==layout.dp
            txs=collections.defaultdict(dict)
            evaluations=[]
            for tx,op,detail in db.execute('select tx,phase,detail from events order by seq'):
                data=json.loads(detail)
                if op=='evaluation':evaluations.append(data['metrics']['metrics'])
                else:txs[tx][op]=data
            assert len(evaluations)==len(part('round',ph))
            for rec,r in zip(evaluations,part('round',ph)):
                assert all(r[k]==v for k,v in rec.items()),(ph,r['tag'])
            switches=part('switch',ph)
            assert len(txs)==len(switches)
            for (tx,ops),s in zip(txs.items(),switches):
                initial_op='restore' if s['method']=='stock' else 'apply'
                expected=['canary'] if spec else []
                assert list(ops)==[initial_op,'inspect','prepare','activate',*expected,'decide_commit','commit','committed']
                if spec:
                    check=ops['canary']
                    assert check['version']==s['new'] and check['kind']==initial_op
                    verdict=check['verdict']
                    assert verdict['ok'] and verdict['layout']==layout.digest
                    assert verdict['participants']==[[w['rank'],w['pid'],w['worker']] for w in initial]
                    assert [r['dp'] for r in verdict['samples']]==list(range(layout.dp))
                    for probe, native in zip(verdict['samples'],ref['samples']):
                        assert native['dp']==probe['dp'] and probe['result']==native['result']
                        owners=sorted(i for i in layout.ranks if layout.coords(i)[0]==probe['dp'])
                        assert probe['hits']['sample']==owners
                        if initial_op=='apply':assert probe['hits']['fast']==owners
                assert ops[initial_op]['base']==s['old'] and ops[initial_op]['target']==s['new']
                assert ops['decide_commit']['version']==s['new']
                for op in ('inspect','prepare','activate','commit'):
                    workers=ops[op]['workers']
                    assert sorted(w['rank'] for w in workers)==list(range(size))
                    if spec:layout.verify(workers)
                    for w in workers:
                        assert w['version']==s['old' if op in ('inspect','prepare') else 'new']
                        assert w['pid']==initial[w['rank']]['pid']
                        assert w['pending']==(tx if op in ('prepare','activate') else None)
            info.update(database_integrity='ok',versions=len(versions),commits=len(txs),evaluations=len(evaluations),
                        workers_per_commit=size,restored_to_base=current==base,base=base,
                        stable_pid_and_parameter_pointers=True,pending=0)
    timeline=lineage.build()
    report['lineage']=timeline['totals']
    lineage.export(timeline)
    (src/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    result=audit()
    print('PASS', {k:v for k,v in result.items() if k!='phases'})
