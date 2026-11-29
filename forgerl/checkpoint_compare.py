"""Paired fixed-objective evaluation; missing verification is not silently dropped."""
import argparse,json,statistics,random
from pathlib import Path

def compare(base,candidate):
    def index(rows):
        out={}
        for r in rows:
            k=(r["task_id"],r["sample"])
            if k in out: raise ValueError("duplicate task/sample")
            if r.get("reward") not in (0,1): raise ValueError("missing or invalid reward")
            out[k]=r
        return out
    b,c=index(base),index(candidate)
    if not b or b.keys()!=c.keys(): raise ValueError("paired task/sample sets required")
    groups={}
    for k in b:
        x,y=b[k],c[k]
        for field in ("base_commit","system","prompt","image"):
            if x[field]!=y[field]: raise ValueError("configuration mismatch: "+field)
        groups.setdefault(k[0],[]).append(y["reward"]-x["reward"])
    deltas=[statistics.mean(v) for v in groups.values()]
    rng=random.Random(42)
    boot=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(2000))
    return {"tasks":len(groups),"episodes_per_checkpoint":len(b),"baseline_rate":statistics.mean(r["reward"] for r in b.values()),"candidate_rate":statistics.mean(r["reward"] for r in c.values()),"task_weighted_delta":statistics.mean(deltas),"bootstrap_95":[boot[50],boot[1949]],"per_task_delta":{k:statistics.mean(v) for k,v in groups.items()}}
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("baseline"); p.add_argument("candidate"); p.add_argument("--output",required=True); a=p.parse_args()
    def load(path): return [json.loads(s) for s in Path(path).read_text().splitlines()]
    Path(a.output).write_text(json.dumps(compare(load(a.baseline),load(a.candidate)),indent=2))
