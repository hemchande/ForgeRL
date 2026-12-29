"""Fixed-objective repository agent. Prebuilt trusted images required."""
import argparse,asyncio,json,uuid,re,time
from .claude_code import cli_args, parse_stream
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

async def episode(task,image,model,sample,max_steps=20, *, harness="forgerl", claude_network=None, claude_gateway=None, budget=1., no_logprobs=False):
    name="forgerl-"+uuid.uuid4().hex
    trace=[]; patch=""; status="step_limit"; error=None; telemetry={}; claude_data=None; started=False; cli_version=None
    network = "none" if harness == "forgerl" else claude_network
    if harness not in ("forgerl","claude_code") or (harness=="claude_code" and (not network or network in ("host","bridge","none") or not claude_gateway)):
        raise ValueError("Claude requires operator-provisioned restricted egress network and model gateway")
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":task["problem_statement"]}]
    async def execute(cmd,limit=48000):
        return await command("docker","exec","-w","/testbed",name,"sh","-lc",cmd,limit=limit)
    try:
        r=await command("docker","run","-d","--name",name,"--network",network,"--cap-drop","ALL","--security-opt","no-new-privileges","--memory","4g","--cpus","2","--pids-limit","256","--entrypoint","/bin/sh",image,"-c","sleep 3600")
        if r["exit"]: raise RuntimeError("sandbox startup failed: "+r["stdout"][:500])
        started=True
        commit=task["base_commit"]
        if not re.fullmatch("[0-9a-f]{40}",commit): raise ValueError("invalid base commit")
        r=await execute("git rev-parse HEAD")
        if r["exit"] or r["stdout"].strip()!=commit: raise RuntimeError("image commit mismatch")
        r=await execute("git status --porcelain")
        if r["exit"] or r["stdout"].strip(): raise RuntimeError("image worktree not clean")
        tick=time.monotonic()
        if harness == "claude_code":
            # Use the same pre-provisioned task image, with the pinned CLI installed.
            # Gateway address is not a credential; runner network must restrict egress.
            prompt=task["problem_statement"]+"\nSolve in /testbed. Do not modify git metadata or access hidden tests."
            version=await command("docker","exec",name,"claude","--version")
            if version["exit"]: raise RuntimeError("Claude Code CLI missing")
            cli_version=version["stdout"].strip()
            raw=await command("docker","exec","-w","/testbed","-e","ANTHROPIC_BASE_URL="+claude_gateway,"-e","ANTHROPIC_AUTH_TOKEN=forgerl-local-relay",
                              "-e","DISABLE_TELEMETRY=1","-e","DISABLE_ERROR_REPORTING=1","-e","CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192",
                              name,*cli_args(model,max_steps,budget,prompt),timeout=1800,limit=16_000_000)
            if raw["truncated"]: raise RuntimeError("Claude trace truncated")
            claude_data=parse_stream(raw["stdout"])
            trace=claude_data["trace"]; telemetry=claude_data["telemetry"]
            if claude_data["terminal_subtype"] in {"error_max_turns","error_max_budget_usd"}:
                status="step_limit"
            elif raw["exit"] or claude_data["is_error"] or claude_data["unmatched_tools"]:
                raise RuntimeError("Claude incomplete: "+str(claude_data["terminal_subtype"]))
            else: status="finish"
        else:
            policy=ChatPolicy(model); token_total=0; usage_complete=True
            for _ in range(max_steps):
                action,raw,logprobs,usage=await policy.act_with_metadata(messages,request_logprobs=not no_logprobs)
                total=usage.get("total_tokens")
                if isinstance(total,int) and not isinstance(total,bool) and total>=0: token_total+=total
                else: usage_complete=False
                if not isinstance(action,dict): action={"tool":"invalid"}
                tool=action.get("tool")
                if tool=="execute" and isinstance(action.get("command"),str) and len(action["command"])<=16000:
                    obs=await execute(action["command"])
                elif tool=="finish": obs={}; status="finish"
                else: obs={"error":"invalid action"}
                trace.append({"action":action,"completion":raw,"logprobs":logprobs,"observation":obs,"usage":usage})
                messages.extend([{"role":"assistant","content":raw or ""},{"role":"user","content":json.dumps(obs)}])
                if status=="finish": break
            telemetry={"tokens": token_total if usage_complete else None, "agent_ms": (time.monotonic()-tick)*1000}
        r=await execute("git add -N -- . && git diff --binary "+commit,limit=2000000)
        if r["exit"] or r["truncated"]: raise RuntimeError("patch extraction failed")
        patch=r["stdout"]
    except Exception as e:
        status="error"; error=type(e).__name__+": "+str(e)[:500]
    finally:
        if started:
            try:
                cleanup=await command("docker","rm","-f",name)
                if cleanup["exit"]: raise RuntimeError("container removal failed")
            except Exception as e: status="error"; error="cleanup: "+type(e).__name__
    return {"episode_id":name,"task_id":task["instance_id"],"sample":sample,"policy":model,"system":SYSTEM if harness=="forgerl" else "claude_code_default","prompt":task["problem_statement"],"trace":trace,"model_patch":patch,"termination":status,"error":error,"base_commit":task["base_commit"],"image":image,"harness":harness,"telemetry":telemetry,"claude_metadata":claude_data,"max_steps":max_steps,"claude_cli_version":cli_version,"claude_budget_usd":budget if harness=="claude_code" else None}

async def run(a):
    tasks=[json.loads(s) for s in Path(a.tasks).read_text().splitlines()]
    images=json.loads(Path(a.images).read_text())
    sem=asyncio.Semaphore(a.workers)
    async def job(t,i):
        async with sem:
            row=await episode(t,images[t["instance_id"]],a.model,i,a.max_steps,harness=a.harness,claude_network=a.claude_network,claude_gateway=a.claude_gateway,budget=a.budget,no_logprobs=a.no_logprobs)
            with open(a.output,"a") as f: f.write(json.dumps(row)+"\n")
    if Path(a.output).exists(): raise ValueError("output already exists")
    if any(t["instance_id"] not in images for t in tasks): raise ValueError("missing environment image")
    await asyncio.gather(*(job(t,i) for t in tasks for i in range(a.samples)))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--tasks",required=True); p.add_argument("--images",required=True); p.add_argument("--model",required=True); p.add_argument("--output",required=True); p.add_argument("--samples",type=int,default=1); p.add_argument("--workers",type=int,default=2); p.add_argument("--max-steps",type=int,default=20)
    p.add_argument("--harness",choices=["forgerl","claude_code"],default="forgerl"); p.add_argument("--claude-network"); p.add_argument("--claude-gateway"); p.add_argument("--budget",type=float,default=1.); p.add_argument("--no-logprobs",action="store_true")
    a=p.parse_args()
    if min(a.samples,a.workers,a.max_steps)<1: p.error("positive limits required")
    asyncio.run(run(a))
