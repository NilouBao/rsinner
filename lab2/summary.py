"""Display per-phase status without copying large model logs."""
import json,sys,collections,statistics,os
from pathlib import Path
rows=[]
for line in Path('records.jsonl').read_text().splitlines():
    try: rows.append(json.loads(line))
    except ValueError: pass
for phase in dict.fromkeys(r['phase'] for r in rows):
    if len(sys.argv)>1 and phase not in sys.argv[1:]: continue
    e=[r for r in rows if r['phase']==phase]
    print(phase,'events',len(e),'requests',sum(r['event']=='request' for r in e))
    for r in e:
        if r['event'] in ['hot','ready','selection','reject','done','fallback']:print(r)
        if r['event']=='workers' and sum(v['events'] for v in r['rows']):
            print('profile',r['tag'],[(v['rank'],v['events'],round(v['profile_ms'],2),round(v['span_ms'],1)) for v in r['rows'] if v['events']])
    rounds=[r for r in e if r['event']=='round']
    for r in rounds:
        if r["kind"]!='confirm':
            print('%-5s %-24s %s %.4fms %.3ftps %.0fms hits %s/%s'%(r['tag'],r['method'],r['valid'],r['tpot'],r['tps'],r['ttft'],r['fast'],r['hits']))
    for m in set(r["method"] for r in rounds if r['kind']=='confirm'):
        a=[r for r in rounds if r['kind']=='confirm' and r['method']==m and r['valid']]
        if a:
            print(m,'matched',len(a),statistics.mean(r['tpot'] for r in a),statistics.mean(r['tps'] for r in a))
