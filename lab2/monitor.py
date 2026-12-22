"""Round-robin, best effort NPU utilization snapshots for our container."""
import time,subprocess,json,sys,re
from pathlib import Path
index=0
while time.time()<float(Path('deadline.txt').read_text())-5:
    rank=index%8
    try:
        p=subprocess.run(['docker','exec',sys.argv[1],'npu-smi','info','-t','usages','-i',str(rank)],capture_output=True,timeout=8)
        text=(p.stdout+p.stderr).decode(errors='replace')
        fields={}
        for line in text.splitlines():
            if ':' in line:
                key,v=line.rsplit(':',1)
                m=re.match(r'\s*(\d+(?:\.\d+)?)',v)
                if m:fields[key.strip()]=float(m.group(1))
        if not fields and index%8==0:
            with open('monitor-errors.log','a') as f:f.write(text[:400]+'\n')
        with open('usage.jsonl','a') as f:
            f.write(json.dumps(dict(ts=time.time(),rank=rank,fields=fields))+'\n')
    except Exception as e:
        print(repr(e),flush=True)
    index+=1
    time.sleep(5)
