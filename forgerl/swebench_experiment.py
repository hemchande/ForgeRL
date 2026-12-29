"""Read-only evaluation and paired harness comparison over verified SWE-bench outputs.

Generate one official predictions file per harness/sample using benchmark_results.
Official aggregate reports and optional per-instance test reports must be from
the corresponding prediction run; the operator supplies them outside agent worlds.
"""
import argparse, json, math, statistics, random
from pathlib import Path
from .code_eval import registry, failure_index, digest
from .code_rewards import aggregate, PROFILES

def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def cases(value):
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, list) or any(not isinstance(v,str) for v in value) or len(set(value)) != len(value):
        raise ValueError("invalid test list")
    return set(value)

def verification(row, report, private_task=None, detail=None):
    resolved = set(report["resolved_ids"])
    completed = set(report["completed_ids"])
    if not resolved <= completed: raise ValueError("inconsistent official report")
    iid = row["task_id"]
    bad = set()
    for key in ("error_ids","infra_failure_ids","infrastructure_failure_ids","ambiguous_failure_ids"):
        bad.update(report.get(key, []))
    status = "missing" if iid not in completed or iid in bad else ("passed" if iid in resolved else "failed")
    if (iid in report.get("empty_patch_ids", []) and row.get("termination") in {"finish","step_limit"}
            and row.get("model_patch")=="" and iid not in bad):
        status="failed"  # official empty prediction, not an infrastructure failure
    result = {"status": status, "report_sha256": digest(report)}
    if status=="missing" or private_task is None or detail is None: return result
    if private_task["instance_id"] != iid: raise ValueError("task mismatch")
    d = detail.get(iid, detail)
    if d.get("resolved") is not None and bool(d["resolved"]) != (status=="passed"):
        raise ValueError("per-instance/aggregate report mismatch")
    if d.get("patch_successfully_applied") is False: return result
    reports = d.get("tests_status", {})
    rates = {}
    for kind in ("FAIL_TO_PASS","PASS_TO_PASS"):
        expected = cases(private_task[kind])
        if not expected:
            if kind=="FAIL_TO_PASS": raise ValueError("empty target test set")
            continue
        r = reports.get(kind)
        if not isinstance(r,dict): return result
        success, failed = cases(r.get("success", [])), cases(r.get("failure", []))
        # Unknown/skipped tests are not fabricated as failures; decline partial score.
        if success & failed or success | failed != expected: return result
        rates[kind] = len(success)/len(expected)
    if "FAIL_TO_PASS" not in rates: return result
    result["test_pass_rates"] = rates
    result["partial_correctness"] = (.8*rates["FAIL_TO_PASS"]+.2*rates["PASS_TO_PASS"]
                                     if "PASS_TO_PASS" in rates else rates["FAIL_TO_PASS"])
    if status=="passed" and any(v!=1 for v in rates.values()): raise ValueError("passed report contains failed tests")
    if status=="failed" and all(v==1 for v in rates.values()): raise ValueError("failed report contains only passing tests")
    result["detail_sha256"] = digest(detail)
    return result

def paired(rows_a, rows_b):
    def index(rows):
        out={}
        for r in rows:
            k=(r["task_id"],r["sample"])
            if k in out: raise ValueError("duplicate pair")
            out[k]=r
        return out
    a,b=index(rows_a),index(rows_b)
    if not a or a.keys()!=b.keys(): raise ValueError("unmatched task/sample keys")
    groups={}
    missing=0
    metrics={"tokens":[],"agent_ms":[]}
    for k,x in a.items():
        y=b[k]
        for field in ("base_commit","image","prompt","policy","max_steps"):
            if x.get(field) is None or x.get(field)!=y.get(field): raise ValueError("configuration mismatch: "+field)
        if x.get("harness")==y.get("harness"): raise ValueError("expected different harnesses")
        if x["verification"]["status"] not in ("passed","failed") or y["verification"]["status"] not in ("passed","failed"):
            missing+=1
            continue
        xx=x["verification"]["status"]=="passed"; yy=y["verification"]["status"]=="passed"
        groups.setdefault(k[0],[]).append((xx,yy))
        if xx and yy:
            for key in metrics:
                v,w=x.get("telemetry",{}).get(key),y.get("telemetry",{}).get(key)
                if isinstance(v,(int,float)) and isinstance(w,(int,float)) and math.isfinite(v) and math.isfinite(w):
                    metrics[key].append(w-v)
    summary={"planned_pairs":len(a),"missing_pairs":missing,"complete":missing==0,
             "graded_pairs":sum(map(len,groups.values())),
             "joint_success_metric_deltas":{k:{"pairs":len(v),"mean_delta":statistics.mean(v) if v else None} for k,v in metrics.items()},
             "warning":"Model identifiers and task image match; verify served checkpoint, provider, budgets and CLI version externally. Native steps and Claude turns are not necessarily equivalent."}
    if groups and not missing:
        base=[statistics.mean(x for x,y in v) for v in groups.values()]
        cand=[statistics.mean(y for x,y in v) for v in groups.values()]
        deltas=[y-x for x,y in zip(base,cand)]
        rng=random.Random(42)
        boot=sorted(statistics.mean(rng.choices(deltas,k=len(deltas))) for _ in range(2000))
        summary.update(base_success=statistics.mean(base),candidate_success=statistics.mean(cand),
                       task_weighted_delta=statistics.mean(deltas),bootstrap_95=[boot[50],boot[1949]])
    return summary

def evaluate(traces, report_manifest, budgets, private_tasks=None, root=Path(".")):
    private_tasks=private_tasks or {}
    evaluations=[]; rewards=[]; rows=[]
    seen=set()
    for row in traces:
        key=(row["harness"],str(row["sample"]))
        identity=(row["harness"],row["task_id"],row["sample"])
        if identity in seen: raise ValueError("duplicate trajectory")
        seen.add(identity)
        spec=report_manifest[key[0]][key[1]]
        # Bind report provenance to exact submitted patch, not merely instance ID.
        submitted=read_rows(root/spec["predictions"])
        matches=[p for p in submitted if p["instance_id"]==row["task_id"]]
        expected_patch=row["model_patch"] if row["termination"]!="error" else ""
        if len(matches)!=1 or matches[0]["model_patch"]!=expected_patch or matches[0]["model_name_or_path"]!=row["policy"]:
            raise ValueError("verification prediction mismatch")
        report=json.loads((root/spec["report"]).read_text())
        detail_path=spec.get("details",{}).get(row["task_id"])
        detail=json.loads((root/detail_path).read_text()) if detail_path else None
        v=verification(row,report,private_tasks.get(row["task_id"]),detail)
        if row["termination"]=="error": v["status"]="missing"
        records=registry.evaluate(row,v,budgets)
        evaluations.extend(records)
        rewards.extend(aggregate(records,p) for p in PROFILES)
        rows.append({**row,"verification":v})
    return rows,evaluations,rewards

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--traces",nargs="+",required=True)
    p.add_argument("--reports",required=True)
    p.add_argument("--private-tasks")
    p.add_argument("--token-budget",type=int,required=True)
    p.add_argument("--latency-budget-ms",type=int,required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if min(a.token_budget,a.latency_budget_ms)<1: p.error("positive frozen budgets required")
    traces=[r for path in a.traces for r in read_rows(path)]
    private={r["instance_id"]:r for r in read_rows(a.private_tasks)} if a.private_tasks else {}
    manifest=Path(a.reports)
    rows,ev,rewards=evaluate(traces,json.loads(manifest.read_text()),{"tokens":a.token_budget,"agent_ms":a.latency_budget_ms},private,manifest.parent)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    for name,data in (("trajectories",rows),("evaluations",ev),("rewards",rewards)):
        (out/(name+".jsonl")).write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in data))
    (out/"failure_clusters.json").write_text(json.dumps(failure_index(ev),indent=2))
    groups={h:[r for r in rows if r["harness"]==h] for h in {r["harness"] for r in rows}}
    summary={"trajectories":len(rows),"profiles":list(PROFILES),"eligible_by_profile":{p:sum(r["training_eligible"] for r in rewards if r["profile_id"]==p) for p in PROFILES}}
    if set(groups)=={"forgerl","claude_code"}: summary["paired"]=paired(groups["forgerl"],groups["claude_code"])
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
