"""Offline accounting for the 1222 AgentX serial run."""
from pathlib import Path
import math, json, statistics as st, collections, datetime as dt, csv, html
root=Path(__file__).resolve().parents[1]
src=root/'results'/'run2h'
def read(filename):
    data=[]
    for line in (src/filename).read_text(encoding="utf-8").splitlines():
        try:data.append(json.loads(line))
        except ValueError:pass
    return data
events=read('records.jsonl')
def part(ev,phase='',**keys):
    return [r for r in events if (not phase or phase==r["phase"]) and r["event"]==ev and all(r.get(k)==v for k,v in keys.items())]
tokens={(p,s):out for p,s,out in read('tokens.jsonl')}
phases=[r['phase'] for r in part('start')]
requests=part('request')
rounds=part('round')
for r in requests:
    r['id']=r['phase']+'-'+str(r['seq'])
    r['ttft']=1000*r['first']
    r['tpot']=(r['wall']-r['first'])*1000/(r['k']-1)
def timed(rows):
    return [r for r in rows if r['kind'] not in ['profile','shadow','warm','prefill_warm']]
def fmt(ts):
    return dt.datetime.fromtimestamp(ts,dt.timezone(dt.timedelta(hours=8))).strftime('%H:%M:%S')
def metric(rows):
    n=len(rows)
    if not n:return {}
    t=sum(r['wall'] for r in rows)
    first=sum(r['first'] for r in rows)
    k=sum(r['k'] for r in rows)
    return dict(n=n,wall=t,k=k,tps=k/t,ttft=1000*first/n,tpot=(t-first)*1000/(k-n),decode=(k-n)/(t-first),
       frac=first/t,card=8*t/3.6/k,same=sum(bool(r['match']) for r in rows),
       under=sum(r['tpot']<1 for r in rows),nblocks=sum(r['chunks'] for r in rows))
def describe(a):
    s=sorted(a)
    if not a:return '—'
    return '%.2f / %.2f'%(st.median(s),s[math.ceil(.95*len(s))-1])
def choose(p,method='stock',kind='confirm'):
    return [r for rnd,g in cycles(p,kind) if rnd['method']==method for r in g]
def cycles(p,kind='confirm'):
    # B used duplicate tags when both sides were stock. Use event order.
    block=[]
    for r in events:
        if r['phase']!=p or r.get('kind')!=kind:continue
        if r['event']=='request':block.append(r)
        if r['event']!='round':continue
        if (len(block)==4 and r['n']==4 and {a['idx'] for a in block}==set(range(4)) and
             all(a['version']==r['version'] and a['tag']==r['tag'] for a in block)):
            yield r,block
        block=[]
def paired(p):
    seen={}
    for r,g in cycles(p):
        sides=seen.setdefault(r['tag'].split('.')[0],{})
        sides[r['method']]=dict(metric(g),steps=r['drafts']/5)
    m=winner(p)
    if m and m!='stock':
        return [(s['stock'],s[m]) for s in seen.values() if 'stock' in s and m in s]
    return []
def winner(p):
    choices=part('selection',p)
    return choices[-1]['choice'] if choices else None
def table():
    for p in phases:
        sel=winner(p)
        print(p,sel,'nreq',len(part('request',p)), 'swaps',len(part('switch',p)))
        for m in ['stock']+([sel] if sel and sel!='stock' else []):
            a=choose(p,m)
            if a: print(m,' '.join(f'{k}={v:.4f}' for k,v in metric(a).items() if k in ['n','tps','tpot','ttft','same']))
        for r in part('round',p,kind='shadow'):
            print('shadow',r['tag'],r.get('checks'),r.get('failures'))
if __name__=='__main__':table()
