"""Public benchmark ingestion with explicit agent/verifier separation."""
import argparse,json,hashlib
from pathlib import Path

def public_task(row):
    return {k:row[k] for k in ("instance_id","repo","base_commit","problem_statement")}

def load_tasks(dataset,split,revision,limit):
    from datasets import load_dataset
    rows=load_dataset(dataset,split=split,revision=revision)
    return [public_task(r) for r in rows.select(range(min(limit,len(rows))))]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="SWE-bench/SWE-bench_Lite")
    p.add_argument("--split",default="test")
    p.add_argument("--revision",required=True)
    p.add_argument("--limit",type=int,default=10)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if a.limit<1: p.error("positive limit required")
    tasks=load_tasks(a.dataset,a.split,a.revision,a.limit)
    out=Path(a.output)
    out.write_text("".join(json.dumps(t)+"\n" for t in tasks))
    out.with_suffix(".manifest.json").write_text(json.dumps({"dataset":a.dataset,"split":a.split,"revision":a.revision,"count":len(tasks),"sha256":hashlib.sha256(out.read_bytes()).hexdigest()},indent=2))
if __name__=="__main__": main()
