"""Exclusive single-client AsyncLLM. Emits durable records as requests complete."""
import asyncio, time, sys, json, os, hashlib, statistics
from pathlib import Path
from importlib.metadata import version
from rsinner import Loop, StatePolicy
from rsinner.parallel import Replay
from rsinner.topology import engine_topology
from rsinner.vllm import collect_all
from lab2.config import settings
from lab2.plugin import code

name = os.getenv("PHASE","A")
start = time.time()
samples = json.loads(Path("samples.json").read_text())
clock = time.perf_counter
def emit(event,**fields):
    line = json.dumps(dict(ts=time.time(), phase=name,event=event,**fields),ensure_ascii=False)
    print("R2",line,flush=True)
    with open("records.jsonl","a") as f:
        f.write(line+"\n")

class Adapter:
    def __init__(self, engine):
        self.engine=engine
        self.topology=engine_topology(engine)
        self.ranks=self.topology.ranks
        if self.topology.pp != 1 or self.topology.pcp != 1 or self.topology.dcp != 1:
            raise ValueError("sampling experiment requires TP x DP without CP or PP")
        self.busy=False
        self.paused=False
    async def call(self,op,*args):
        return await collect_all(self.engine, self.topology, op, *args)
    async def pause(self):
        if self.busy or self.paused:
            raise RuntimeError("not idle")
        self.paused=True
        await self.engine.pause_generation(mode="wait",clear_cache=False)
        await self.call('r2_inspect')
    async def broadcast(self,*args):
        t=clock()
        rows=await self.call("r2_transition",*args)
        emit("rpc",op=args[0],tx=args[1],ms=1000*(clock()-t),acks=len(rows))
        return rows
    async def resume(self):
        await self.engine.resume_generation()
        self.paused=False

def score(rows):
    t=sum(r['wall'] for r in rows)
    d=sum(r['wall']-r['first'] for r in rows)
    count=sum(r['k'] for r in rows)
    return dict(n=len(rows),wall=t,tps=count/t,ttft=1000*statistics.mean(r['first'] for r in rows),
                tpot=1000*d/(count-len(rows)),tokens=count)

def deadline():
    return float(Path('until-'+name+'.txt').read_text())
def left():
    return deadline()-time.time()

async def main():
    dp=int(os.getenv("DP","8"))
    cfg=settings(dp,int(os.getenv("DRAFT","5")),int(os.getenv("CHUNK","4096")),bool(int(os.getenv("EAGER","0"))))
    extra=json.loads(os.getenv('OVERRIDES','{}'))
    cfg.update(extra)
    if cfg.get("enable_prefix_caching") or Path('loop-'+name+'.sqlite').exists():
        raise ValueError("use a new session database with prefix caching disabled")
    host=dict(image='d85708de25c6',vllm=version("vllm"),ascend=version("vllm-ascend"),
              torch=version('torch'), torch_npu=version('torch-npu'), checkpoint="DeepSeek-V4.1-Flash-1017",
              config=cfg,plugin=hashlib.sha256(Path('lab2/plugin.py').read_bytes()).hexdigest())
    emit('start',host=host)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**cfg))
    emit("ready",seconds=time.time()-start)
    try:
        adapter=Adapter(engine)
    except Exception:
        engine.shutdown(timeout=12)
        raise
    dp=adapter.topology.dp
    m=adapter.topology.bind({"host":host,"slots":{"sample":{"source":code('stock'),"deps":[]}}})
    reference={}

    async def observe():
        return await adapter.call("r2_counts")

    async def resources():
        return {"ranks":[{k:r[k] for k in ("rank","pid","worker","ptr","nparam")}
                         for r in await adapter.call("r2_inspect")]}

    async def stable(saved):
        return await resources()==saved

    async def reset(changed):
        # Exclusive offline runner, no cross-request prefix reuse.
        return adapter.paused and not adapter.busy and not engine.vllm_config.cache_config.enable_prefix_caching

    async def probe(replica, version, kind):
        if not adapter.paused or adapter.busy:
            raise ConnectionError("probe requires an exclusive idle engine")
        params=SamplingParams(temperature=0.0,max_tokens=16,ignore_eos=True,detokenize=False,
                              output_kind=RequestOutputKind.DELTA)
        tokens=[]
        await engine.resume_generation()
        try:
            async for result in engine.generate({"prompt_token_ids":samples[2]["ids"][:256]},
                    params, f"probe-{replica}-{time.monotonic_ns()}",
                    data_parallel_rank=replica if dp>1 else None):
                tokens.extend(result.outputs[0].token_ids)
        finally:
            await engine.pause_generation(mode="wait",clear_cache=False)
        if kind=="baseline":
            reference[replica]=tokens
        return dict(ok=len(tokens)==16 and tokens==reference[replica],
                    digest=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())

    async def verify(version, kind):
        local={"sample":None}
        if version!=base:
            local["fast"]=None
        return await Replay(adapter.topology,observe,probe,local=local)(version,kind)

    policy=StatePolicy(snapshot=resources,install=stable,invalidate=reset,verify=verify)
    loop=Loop('loop-'+name+'.sqlite',adapter,m,timeout=120,state=policy)
    base=loop.head
    seq=0
    references={}
    prev=None
    async def inspect(tag,profile=False,shadow=False):
        nonlocal prev
        rows=await adapter.call("r2_inspect",profile,shadow)
        assert all(r["version"]==loop.head for r in rows)
        emit('workers',tag=tag,rows=rows)
        assert [(r["pid"],r["ptr"]) for r in rows]==[(r["pid"],r["ptr"]) for r in initial]
        delta={k:sum(r[k]-p[k] for r,p in zip(rows,prev)) for k in ('hits','fast','drafts','cpu_ns','checks','failures')}
        prev=rows
        return delta
    async def request(tag, idx, cap=None, kind="screen"):
        nonlocal seq
        assert not adapter.busy and not adapter.paused
        seq+=1
        row=samples[idx]
        ids=row["ids"]
        if kind=="warm":
            ids=ids[:256]
        k=min(row["k"],cap or row["k"])
        params=SamplingParams(temperature=0.0,max_tokens=k,ignore_eos=True,detokenize=False,
                              output_kind=RequestOutputKind.DELTA)
        out=[]
        chunks=0
        maximum=0
        first=None
        adapter.busy=True
        t=clock()
        target=(seq-1) % dp
        async for res in engine.generate({"prompt_token_ids":ids},params,f"{name}-{seq}",
                                        data_parallel_rank=target if dp>1 else None):
            tokens=res.outputs[0].token_ids
            if len(tokens):
                if first is None:
                    first=clock()-t
                chunks+=1
                maximum=max(maximum,len(tokens))
                out.extend(tokens)
        wall=clock()-t
        adapter.busy=False
        if len(out)!=k:
            raise RuntimeError(f"unexpected length {len(out)} != {k}")
        sha=hashlib.sha256(json.dumps(out).encode()).hexdigest()
        if kind=='base' and idx not in references:
            references[idx]=out
        ref=references.get(idx,[])[:k]
        match=ref==out if ref else None
        r=dict(tag=tag,kind=kind,idx=idx,n=len(ids),k=k,trace=row['trace'],req=row['req'],
               first=first,wall=wall,tpot=(wall-first)*1000/(k-1),tps=k/wall,sha=sha,match=match,
               equal=sum(x==y for x,y in zip(out,ref)),chunks=chunks,maximum=maximum,
               version=loop.head,seq=seq,dp_rank=target)
        emit('request',**r)
        with open("tokens.jsonl","a") as f:
            f.write(json.dumps([name,seq,out])+"\n")
        return r
    async def switch(tag,method):
        current=loop.head
        t=clock()
        if method=='stock':
            if current==base:return
            await loop.restore(current,base)
        else:
            if loop.version(current)["slots"]["sample"]["source"]==code(method):return
            await loop.apply(current,{"sample":code(method)})
        emit('switch',tag=tag,method=method,ms=1000*(clock()-t),old=current,new=loop.head)
    async def run(tag,method,kind,order,cap=None):
        await switch(tag,method)
        await inspect(tag+"-begin",kind=="profile",kind=="shadow")
        results=[]
        for idx in order:
            if left()<reserve and kind not in ("base","screen"):
                break
            results.append(await request(tag,idx,cap,kind))
        counts=await inspect(tag+"-end")
        if not results:return None
        metrics=score(results)
        passed=all(r['match'] for r in results) and len(results)==len(order)
        hit=counts['hits']>0 and (method=='stock' or counts['fast']>0)
        valid=hit and passed and not counts['failures']
        if kind=="shadow": valid=valid and counts["checks"]>0
        record=dict(tag=tag,method=method,kind=kind,version=loop.head,valid=valid,hit=hit,
                    passed=passed,**counts,**metrics)
        emit('round',**record)
        loop.record(loop.head,metrics=record)
        return record if valid else None
    try:
        await adapter.call('r2_topology')
        initial=prev=await adapter.call('r2_install',m)
        assert all(r['nparam'] and r['version']==base for r in initial)
        emit('installed',rows=initial)
        await adapter.pause()
        baseline=await verify(base,"baseline")
        if not baseline["ok"]:
            raise RuntimeError(f"incomplete baseline sweep: {baseline}")
        emit("baseline_sweep", evidence=baseline)
        await adapter.resume()
        await request("warm",2,32,"warm")
        emit("hot",seconds=time.time()-start)
        order=[2,0,3,1]
        reserve=5
        for i in order:
            await request('shape-warmup',i,32,'prefill_warm')
        a=await run("R00","stock","base",order)
        if not a:raise RuntimeError('invalid stock')
        reserve=max(4,a['wall']*.42)
        screen=[2,0]
        ref=await run("S00","stock","screen",screen,192)
        methods=["gather/select/argmax/range","prefill/index/argmax/range",
                 "verify/index/argmax/range","both/index/argmax/range",
                 "both/select/max/range","both/view/argmax/range",
                 "both/view/max/first","both/view/top1/range",
                 "both/view/tile128/range","both/view/tile256/range",
                 "both/view/tile512/range","both/select/argmax/first",
                 "gather/view/argmax/range","both/select/top1/first"]
        if name=='N':
            methods.extend(["both/view/argmax/cached","both/view/tile256/cached",
                            "both/view/argmax/cumprod","both/view/tile128/cached"])
        if not cfg["speculative_config"]:
            methods=[m for m in methods if not m.startswith('verify')]
        valid=[]
        if left()>reserve+10:
            await run('P00','stock','profile',[2],160)
        for i,method in enumerate(methods,1):
            if left()<max(2*a['wall'],reserve+20):break
            tag=f"R{i:02d}"
            r=await run(tag,method,"screen",screen,192)
            if r:valid.append(r)
            else:await switch(tag+'-undo','stock')
        if not valid:
            emit('fallback',reason='no validated fast path')
        valid.sort(key=lambda r:r['tpot'])
        candidates=valid[:4]
        if valid:
            byrate=max(valid,key=lambda r:r['tps'])
            if byrate not in candidates:candidates.append(byrate)
        if name=='N':
            for other in ('R10','R15','R16','R17','R18'):
                for r in valid:
                    if r['tag']==other and r not in candidates:
                        candidates.append(r)
        final=[]
        for c in candidates:
            if left()<a['wall']*1.6+10:break
            test=await run('H'+c['tag'][1:],c['method'],'shadow',order)
            if not test:
                await switch(c['tag']+'-undo','stock')
                continue
            r=await run('V'+c['tag'][1:],c['method'],'verify',order)
            if r:final.append(r)
            else:await switch(c['tag']+'-undo','stock')
        eligible=[r for r in final if r['tps']>=a['tps']*.97 and 'top1' not in r['method']]
        choice=min(eligible,key=lambda r:r["tpot"],default=None)
        best=choice['method'] if choice else 'stock'
        emit('selection',choice=best,screened=len(valid),verified=len(final))
        if best!='stock' and left()>reserve+10:
            await run('P01',best,'profile',[2],160)
        iteration=0
        while left()>reserve:
            iteration+=1
            pair=['stock',best] if iteration%2 else [best,'stock']
            for side,method in enumerate(pair):
                if left()<reserve:break
                tag=f"B{iteration:03d}.{side}"+('A' if method=='stock' else 'B')
                r=await run(tag,method,"confirm",order if iteration%2 else order[::-1])
                if not r and left()>reserve and method!='stock':
                    emit("reject",method=method,reason="confirm mismatch")
                    best='stock'
            if Path("stop-"+name).exists():break
        await switch("restore","stock")
        await inspect("restored")
        emit('done',left=left())
    finally:
        loop.db.close()
        engine.shutdown(timeout=12)

if __name__=="__main__":
    asyncio.run(main())
