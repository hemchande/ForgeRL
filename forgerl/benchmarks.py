"""Public benchmark ingestion with explicit agent/verifier separation."""
import argparse,json,hashlib
from pathlib import Path

def public_task(row):
    return {k:row[k] for k in ("instance_id","repo","base_commit","problem_statement")}

def load_tasks(dataset,split,revision,limit,private_output=None):
    from datasets import load_dataset
    rows=load_dataset(dataset,split=split,revision=revision)
    selected=rows.select(range(min(limit,len(rows))))
    if private_output:
        # Keep verifier metadata in a separate trusted directory; do not copy into agent images.
        fields=("instance_id","repo","base_commit","environment_setup_commit","problem_statement","hints_text","patch","test_patch","FAIL_TO_PASS","PASS_TO_PASS","version","created_at")
        with Path(private_output).open("x") as f:
            for r in selected: f.write(json.dumps({k:r[k] for k in fields if k in r})+"\n")
    return [public_task(r) for r in selected]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",default="SWE-bench/SWE-bench_Lite")
    p.add_argument("--split",default="test")
    p.add_argument("--revision",required=True)
    p.add_argument("--limit",type=int,default=10)
    p.add_argument("--output",required=True)
    p.add_argument("--private-output",help="Verifier-only metadata; keep outside all sandbox images/mounts")
    a=p.parse_args()
    if a.limit<1: p.error("positive limit required")
    if a.private_output and Path(a.private_output).resolve()==Path(a.output).resolve(): p.error("public and private paths must differ")
    tasks=load_tasks(a.dataset,a.split,a.revision,a.limit,a.private_output)
    out=Path(a.output)
    out.write_text("".join(json.dumps(t)+"\n" for t in tasks))
    out.with_suffix(".manifest.json").write_text(json.dumps({"dataset":a.dataset,"split":a.split,"revision":a.revision,"count":len(tasks),"sha256":hashlib.sha256(out.read_bytes()).hexdigest()},indent=2))
if __name__=="__main__": main()
