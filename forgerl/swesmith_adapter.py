"""Schema-gated SWE-smith ingestion."""
import argparse,json
from pathlib import Path
from .benchmarks import public_task
def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",default="SWE-bench/SWE-smith-py"); p.add_argument("--split",default="train"); p.add_argument("--revision",required=True); p.add_argument("--output",required=True); p.add_argument("--limit",type=int,default=100); a=p.parse_args()
    from datasets import load_dataset
    ds=load_dataset(a.dataset,split=a.split,revision=a.revision)
    if not {"instance_id","repo","base_commit","problem_statement"}<=set(ds.column_names): raise ValueError("explicit schema mapping required: "+str(ds.column_names))
    if a.limit<1: p.error("positive limit required")
    rows=[public_task(r) for r in ds.select(range(min(a.limit,len(ds))))]
    Path(a.output).write_text("".join(json.dumps(r)+"\n" for r in rows))
    Path(a.output+".manifest.json").write_text(json.dumps({"dataset":a.dataset,"revision":a.revision,"split":a.split,"count":len(rows)},indent=2))
if __name__=="__main__": main()
