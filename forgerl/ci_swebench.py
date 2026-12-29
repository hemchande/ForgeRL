"""Bounded GitHub-hosted SWE-bench harness pilot.

Private verifier data, raw traces and vendor logs stay on the ephemeral runner.
Only fixed-schema summaries and provenance are published.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import importlib.metadata
from .swebench_experiment import read_rows, evaluate, paired
from .code_eval import failure_index, digest
from .benchmark_results import predictions

def checked_inputs(a):
    if not re.fullmatch(r"[0-9a-f]{40}",a.dataset_revision): raise ValueError("pin a 40-character dataset revision")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",a.claude_version): raise ValueError("pin a Claude Code release")
    if not re.fullmatch(r"claude-[A-Za-z0-9.-]+",a.model): raise ValueError("supply an exact Claude model ID")
    if not 1<=a.tasks<=2 or not 1<=a.samples<=2 or not 1<=a.steps<=20: raise ValueError("hosted pilot exceeds bounds")

def call(*argv, log=None, env=None):
    if log:
        with Path(log).open("ab") as f: subprocess.run(argv,check=True,stdout=f,stderr=subprocess.STDOUT,env=env)
    else: subprocess.run(argv,check=True,env=env)

def capture(*argv):
    return subprocess.check_output(argv,text=True,stderr=subprocess.DEVNULL).strip()

def prep(a):
    checked_inputs(a)
    root=Path(a.root); root.mkdir(exist_ok=False)
    (root/"private").mkdir(); (root/"public").mkdir()
    call(sys.executable,"-m","forgerl.benchmarks","--revision",a.dataset_revision,"--limit",str(a.tasks),
         "--output",str(root/"tasks.jsonl"),"--private-output",str(root/"private/tasks.jsonl"),log=root/"private/dataset.log")
    call(sys.executable,"-m","forgerl.provision",str(root/"tasks.jsonl"),str(root/"base-images.json"),log=root/"private/provision.log")
    base=json.loads((root/"base-images.json").read_text())
    if len(base)!=a.tasks: raise ValueError("dataset size differs from request")
    images={}; cli_versions={}
    # Avoid sending even the trusted dataset files as Docker build context.
    import tempfile
    with tempfile.TemporaryDirectory() as context:
        for i,(iid,image) in enumerate(base.items()):
            tag=f"forgerl-ci-agent:{i}"
            call("docker","build","-f","infra/Dockerfile.claude-agent","--build-arg","BASE_IMAGE="+image,
                 "--build-arg","CLAUDE_VERSION="+a.claude_version,"-t",tag,context,log=root/"private/image-build.log")
            image_id=capture("docker","image","inspect","--format","{{.Id}}",tag)
            version=capture("docker","run","--rm","--network","none","--entrypoint","claude",image_id,"--version")
            if not version.startswith(a.claude_version+" ") and version!=a.claude_version:
                raise ValueError("Claude Code version mismatch")
            images[iid]=image_id; cli_versions[iid]=version
    (root/"agent-images.json").write_text(json.dumps(images,indent=2))
    meta={"dataset_revision":a.dataset_revision,"model":a.model,"claude_version":a.claude_version,
          "cli_versions":cli_versions,"tasks":a.tasks,"samples":a.samples,"max_steps":a.steps,
          "base_images":base,"agent_image_ids":images,"verifier_version":importlib.metadata.version("swebench"),
          "repository_commit":capture("git","rev-parse","HEAD"),"status":"prepared_not_evaluated"}
    (root/"public/manifest.json").write_text(json.dumps(meta,indent=2))

def grade(a):
    from swebench.harness.run_evaluation import main as run_eval
    root=Path(a.root).resolve()
    private={r["instance_id"]:r for r in read_rows(root/"private/tasks.jsonl")}
    traces=[]; manifest={}
    for harness in ("forgerl","claude_code"):
        rows=read_rows(root/(harness+".jsonl"))
        if len(rows)!=a.tasks*a.samples: raise ValueError("incomplete rollout corpus")
        traces.extend(rows); manifest[harness]={}
        for sample in range(a.samples):
            run_id=f"{harness}-s{sample}"
            pred=root/(run_id+".predictions.jsonl")
            pred.write_text("".join(json.dumps(r)+"\n" for r in predictions(rows,sample)))
            report=Path(run_eval(dataset_name=str(root/"private/tasks.jsonl"),split="test",instance_ids=None,
                predictions_path=str(pred),max_workers=1,force_rebuild=False,cache_level="instance",
                clean=False,open_file_limit=4096,run_id=run_id,timeout=600,namespace="swebench",
                rewrite_reports=False,modal=False,instance_image_tag="latest",env_image_tag="latest"))
            # Pinned 4.1.0 emits per-instance test reports under this exact layout.
            details={}
            for iid in private:
                detail=Path("logs/run_evaluation")/run_id/a.model.replace("/","__")/iid/"report.json"
                if detail.is_file(): details[iid]=str(detail.resolve())
            manifest[harness][str(sample)]={"predictions":str(pred),"report":str(report.resolve()),"details":details}
    (root/"private/report-manifest.json").write_text(json.dumps(manifest,indent=2))
    rows,ev,rewards=evaluate(traces,manifest,{"tokens":20000,"agent_ms":300000},private,root)
    # Preserve private results only on the ephemeral runner; never upload raw tool
    # output or gold test metadata to public Actions artifacts.
    for name,data in (("trajectories",rows),("evaluations",ev),("rewards",rewards)):
        (root/"private"/(name+".jsonl")).write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in data))
    summary=paired([r for r in rows if r["harness"]=="forgerl"],[r for r in rows if r["harness"]=="claude_code"])
    summary["profile_coverage"]={}
    for r in rewards:
        name=r["profile_id"]; g=summary["profile_coverage"].setdefault(name,{"eligible":0,"total":0})
        g["eligible"]+=int(r["training_eligible"]); g["total"]+=1
    clusters=failure_index(ev)
    (root/"private/failure_clusters.json").write_text(json.dumps(clusters,indent=2))
    summary["failure_counts"]={label:{"records":g["count"],"trajectories":g["trajectory_count"]} for label,g in clusters.items()}
    (root/"public/summary.json").write_text(json.dumps(summary,indent=2))
    p=root/"public/manifest.json"; meta=json.loads(p.read_text())
    meta["status"]="evaluated" if summary["complete"] else "incomplete_verification"
    meta["verification_report_hashes"]={h:{i:digest(json.loads(Path(s["report"]).read_text())) for i,s in v.items()} for h,v in manifest.items()}
    p.write_text(json.dumps(meta,indent=2))
    if not summary["complete"]: raise RuntimeError("not all planned pairs received verified outcomes; see sanitized summary")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","grade"))
    p.add_argument("--root",default="run")
    p.add_argument("--dataset-revision",required=True)
    p.add_argument("--claude-version",required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--tasks",type=int,default=2); p.add_argument("--samples",type=int,default=1); p.add_argument("--steps",type=int,default=12)
    a=p.parse_args(); checked_inputs(a)
    (prep if a.stage=="prepare" else grade)(a)

if __name__=="__main__": main()
