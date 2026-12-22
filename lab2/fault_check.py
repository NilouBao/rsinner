"""Reproduce the external controller's failure paths on eight local CPU processes."""
import asyncio
import datetime as dt
import hashlib
import json
import tempfile
from pathlib import Path
from rsinner import Loop, RecoveryRequired
from rsinner.local import Local

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'run2h'
N = 8
INITIAL = {'host': {'engine': 'local-cpu', 'ranks': N}, 'slots': {
    'sample': {'source': 'def build(d): return lambda x: x + 1', 'deps': []}}}
PATCH = {'sample': 'def build(d): return lambda x: x * 3'}
SECOND = {'sample': 'def build(d): return lambda x: x - 1'}


async def check(path):
    hashes = {}
    for name in ('control.py', 'runtime.py', 'local.py'):
        file = 'rsinner/' + name
        sha = hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
        for ph in 'BGKLMN':
            table = dict(reversed(s.split()) for s in (DATA / f'code-{ph}.txt').read_text().splitlines())
            assert table[file] == sha, (ph, name)
        hashes[file] = sha
    result = dict(backend='local CPU simulation', workers=N, files=hashes,
                  timestamp=dt.datetime.now(dt.timezone.utc).isoformat(), checks=[])
    engine = Local(INITIAL, N)
    loop = Loop(path, engine, INITIAL, diagnostic=True)
    base = loop.head

    async def verify(label, head, expected, last):
        state = await engine.broadcast('inspect')
        outputs = await engine.call('sample', 5)
        assert outputs == [expected] * N and not engine.paused
        assert head == loop.head and all(r['version'] == head and not r['pending'] for r in state)
        assert not loop.db.execute('select * from pending').fetchall()
        entries = loop.history()
        assert not last or entries[-1]['phase'] == last
        pids = [r['pid'] for r in state]
        assert len(set(pids)) == N
        result['checks'].append(dict(test=label, head=head, outputs=outputs, pids=pids,
                                     last=last, tx=entries[-1]['tx'] if entries else None))
        return pids

    try:
        pids = await verify('initial', base, 6, None)
        first = await loop.apply(base, PATCH)
        assert await verify('apply_1', first, 15, 'committed') == pids
        second = await loop.apply(first, SECOND)
        assert await verify('apply_2', second, 4, 'committed') == pids
        # Reopen the controller from disk before restoring an intermediate version.
        loop.db.close()
        loop = Loop(path, engine, INITIAL, diagnostic=True)
        assert loop.head == second
        assert await loop.restore(second, first) == first
        assert await verify('restore_intermediate', first, 15, 'committed') == pids
        assert await loop.restore(first, base) == base
        assert await verify('restore_base', base, 6, 'committed') == pids

        try:
            await loop.apply(first, SECOND)
        except ValueError:
            assert await verify('stale_rejected', base, 6, 'committed') == pids
        else:
            raise AssertionError('stale writer accepted')

        for label, trigger, patch in [('invalid_source', None, {'sample': 'invalid syntax'}),
                                      ('partial_activation', ('activate', 7), PATCH)]:
            if trigger:
                engine.fail.add(trigger)
            try:
                await loop.apply(base, patch)
            except RuntimeError as err:
                assert ('injected activate' if trigger else 'SyntaxError') in str(err)
                assert await verify(label, base, 6, 'aborted') == pids
                assert loop.history()[-2]['phase'] == 'abort'
            else:
                raise AssertionError(label)
            engine.fail.clear()

        # Rank 7 executes commit then signals an error instead of returning the ack.
        engine.fail.add(('commit', 7))
        try:
            await loop.apply(base, PATCH)
        except RecoveryRequired:
            assert engine.paused and loop.head == first
            assert loop.history()[-1]['phase'] == 'recovery_required'
            assert loop.db.execute('select count(*) from pending').fetchone()[0] == 1
            try:
                await engine.call('sample', 5)
            except RuntimeError as err:
                assert 'paused' in str(err)
            else:
                raise AssertionError('call accepted after failed commit')
            result['checks'].append(dict(test='fence_after_commit_error', head=first,
                                         tx=loop.history()[-1]['tx'], pending=1, paused=True))
        else:
            raise AssertionError('commit failure not fenced')
        snapshot = loop.version(first)
        engine.close()
        loop.db.close()
        engine = Local(snapshot, N)
        await engine.pause()
        loop = Loop(path, engine, INITIAL, diagnostic=True)
        try:
            await loop.restore(first, base)
        except RecoveryRequired:
            pass
        else:
            raise AssertionError('pending transaction ignored')
        await loop.confirm_restart()
        await engine.resume()
        pids2 = await verify('confirm_rebuilt_workers', first, 15, 'restart_confirmed')
        assert pids2 != pids
        await loop.restore(first, base)
        assert await verify('restored_after_restart', base, 6, 'committed') == pids2
        result['decisions'] = [dict(tx=r['tx'], phase=r['phase'], seq=r['seq']) for r in loop.history()]
        return result
    finally:
        loop.db.close()
        engine.close()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    with tempfile.TemporaryDirectory() as temp:
        evidence = asyncio.run(check(Path(temp) / 'test.sqlite'))
    (DATA / 'cpu_checks.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print('PASS', [c['test'] for c in evidence['checks']])
