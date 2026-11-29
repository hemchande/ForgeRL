"""Fixed-objective repository agent. Prebuilt trusted images required."""
import argparse,asyncio,json,uuid,re,os
from pathlib import Path
from .policy import ChatPolicy

SYSTEM = """Solve the fixed repository issue. Return one JSON object:
{"tool":"execute","command":"shell command"} or {"tool":"finish"}.
Work in /testbed. Inspect files, edit code, run relevant tests.
Do not modify git metadata or attempt to access hidden evaluation tests."""

async def command(*args,timeout=90,limit=48000):
    p=await asyncio.create_subprocess_exec(*args,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
    try:
        async def drain():
            data=bytearray(); truncated=False
            while True:
                chunk=await p.stdout.read(8192)
                if not chunk: break
                remaining=max(0,limit-len(data))
                data.extend(chunk[:remaining])
                truncated=truncated or len(chunk)>remaining
            await p.wait()
            return {"exit":p.returncode,"stdout":data.decode(errors="replace"),"truncated":truncated}
        return await asyncio.wait_for(drain(),timeout)
    except (TimeoutError,asyncio.CancelledError):
        if p.returncode is None: p.kill()
        await p.wait()
        raise

async def episode(task,image,model,sample,max_steps=20):
    name="forgerl-"+uuid.uuid4().hex
    trace=[]; patch=""; status="step_limit"; error=None
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":task["problem_statement"]}]
    async def execute(cmd,limit=48000):
        return await command("docker","exec","-w","/testbed",name,"sh","-lc",cmd,limit=limit)
    try:
        r=await command("docker","run","-d","--name",name,"--network","none","--cap-drop","ALL","--security-opt","no-new-privileges","--memory","4g","--cpus","2","--pids-limit","256","--entrypoint","/bin/sh",image,"-c","sleep 3600")
        if r["exit"]: raise RuntimeError("sandbox startup failed: "+r["stdout"][:500])
        commit=task["base_commit"]
        if not re.fullmatch("[0-9a-f]{40}",commit): raise ValueError("invalid base commit")
        r=await execute("git rev-parse HEAD")
        if r["exit"] or r["stdout"].strip()!=commit: raise RuntimeError("image commit mismatch")
        r=await execute("git status --porcelain")
        if r["exit"] or r["stdout"].strip(): raise RuntimeError("image worktree not clean")
        policy=ChatPolicy(model)
        for _ in range(max_steps):
            action,raw,logprobs=await policy.act(messages)
            if not isinstance(action,dict): action={"tool":"invalid"}
            tool=action.get("tool")
            if tool=="execute" and isinstance(action.get("command"),str) and len(action["command"])<=16000:
                obs=await execute(action["command"])
            elif tool=="finish": obs={}; status="finish"
            else: obs={"error":"invalid action"}
            trace.append({"action":action,"completion":raw,"logprobs":logprobs,"observation":obs})
            messages.extend([{"role":"assistant","content":raw or ""},{"role":"user","content":json.dumps(obs)}])
            if status=="finish": break
        r=await execute("git add -N -- . && git diff --binary "+commit,limit=2000000)
        if r["exit"] or r["truncated"]: raise RuntimeError("patch extraction failed")
        patch=r["stdout"]
    except Exception as e:
        status="error"; error=type(e).__name__+": "+str(e)[:500]
    finally:
        await command("docker","rm","-f",name)
    return {"episode_id":name,"task_id":task["instance_id"],"sample":sample,"policy":model,"system":SYSTEM,"prompt":task["problem_statement"],"trace":trace,"model_patch":patch,"termination":status,"error":error,"base_commit":task["base_commit"],"image":image}

async def run(a):
    tasks=[json.loads(s) for s in Path(a.tasks).read_text().splitlines()]
    images=json.loads(Path(a.images).read_text())
    sem=asyncio.Semaphore(a.workers)
    async def job(t,i):
        async with sem:
            row=await episode(t,images[t["instance_id"]],a.model,i,a.max_steps)
            with open(a.output,"a") as f: f.write(json.dumps(row)+"\n")
    if Path(a.output).exists(): raise ValueError("output already exists")
    if any(t["instance_id"] not in images for t in tasks): raise ValueError("missing environment image")
    await asyncio.gather(*(job(t,i) for t in tasks for i in range(a.samples)))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--tasks",required=True); p.add_argument("--images",required=True); p.add_argument("--model",required=True); p.add_argument("--output",required=True); p.add_argument("--samples",type=int,default=1); p.add_argument("--workers",type=int,default=2); p.add_argument("--max-steps",type=int,default=20)
    a=p.parse_args()
    if min(a.samples,a.workers,a.max_steps)<1: p.error("positive limits required")
    asyncio.run(run(a))
