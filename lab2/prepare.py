"""Check the four trace records directly against the Weka file, then tokenize by block."""
import hashlib, json, random
from pathlib import Path
from tokenizers import Tokenizer

t = Tokenizer.from_file('/model/tokenizer.json')
words = [t.encode(' '+s, add_special_tokens=False).ids[0]
         for s in 'red blue green yellow river tree road cat dog wind gold sun time home book rain house light data flow paper tool code wood world night'.split()
         if len(t.encode(' '+s, add_special_tokens=False).ids)==1]
def block(h):
    rng = random.Random(str(h))
    return [rng.choice(words) for _ in range(64)]

requests = {49:6,210:793,290:642,327:163}
rows=[]
with open('/traces.jsonl') as f:
    for i,line in enumerate(f):
        if i not in requests:
            continue
        r = json.loads(line)['requests'][requests[i]]
        ids = sum([block(h) for h in r['hash_ids']], [])
        assert len(ids)==r['in']
        assert t.encode(t.decode(ids), add_special_tokens=False).ids == ids
        rows.append(dict(trace=i,req=requests[i],n=r['in'],k=r['out'],
                        sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),ids=ids))
assert [(r['n'],r['k']) for r in rows]==[(5888,507),(16448,370),(1984,585),(8128,507)]
Path('samples.json').write_text(json.dumps(rows))
print([(r['trace'],r['n'],r['k'],r['sha'][:10]) for r in rows])
