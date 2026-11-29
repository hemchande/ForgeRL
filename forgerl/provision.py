"""Prepare clean agent images from trusted official SWE-bench instance images."""
import argparse,json,subprocess,re
from pathlib import Path

def run(*args):
    return subprocess.check_output(args,text=True).strip()

def provision(tasks,output,arch="x86_64"):
    images={}
    for task in tasks:
        iid=task["instance_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+",iid): raise ValueError("invalid instance id")
        tag="swebench/sweb.eval."+arch+"."+iid.replace("__","_1776_").lower()+":latest"
        run("docker","pull",tag)
        digest=run("docker","image","inspect","--format","{{index .RepoDigests 0}}",tag)
        # Do not reset or silently repair a mismatched image.
        head=run("docker","run","--rm","--network","none","--entrypoint","git","-w","/testbed",digest,"rev-parse","HEAD")
        if head!=task["base_commit"]: raise ValueError("base commit mismatch: "+iid)
        images[iid]=digest
        Path(output).write_text(json.dumps(images,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("tasks"); p.add_argument("output"); p.add_argument("--arch",default="x86_64"); a=p.parse_args()
    provision([json.loads(s) for s in Path(a.tasks).read_text().splitlines()],a.output,a.arch)
