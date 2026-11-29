"""Bridge candidate patches to official SWE-bench evaluator and attach rewards."""
import argparse,json
from pathlib import Path

def predictions(rows,sample):
    seen=set()
    for r in rows:
        if r["sample"]!=sample: continue
        key=r["task_id"]
        if key in seen: raise ValueError("duplicate task/sample")
        seen.add(key)
        yield {"instance_id":key,"model_name_or_path":r["policy"],"model_patch":r["model_patch"] if r["termination"]!="error" else ""}

def attach(rows,report,sample):
    resolved=set(report["resolved_ids"])
    evaluated=set(report.get("completed_ids",[]))
    if not resolved<=evaluated: raise ValueError("inconsistent report")
    for r in rows:
        if r["sample"]!=sample: continue
        key=r["task_id"]
        yield {**r,"reward":int(key in resolved) if key in evaluated else None,"verification_status":"completed" if key in evaluated else "missing"}

def main():
    p=argparse.ArgumentParser(); p.add_argument("mode",choices=["predictions","rewards"]); p.add_argument("input"); p.add_argument("output"); p.add_argument("--sample",type=int,default=0); p.add_argument("--report")
    a=p.parse_args(); rows=[json.loads(s) for s in Path(a.input).read_text().splitlines()]
    if a.mode=="rewards" and not a.report: p.error("--report required")
    out=predictions(rows,a.sample) if a.mode=="predictions" else attach(rows,json.loads(Path(a.report).read_text()),a.sample)
    Path(a.output).write_text("".join(json.dumps(r)+"\n" for r in out))
if __name__=="__main__": main()
