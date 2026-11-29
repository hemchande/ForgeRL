"""Interactive harness benchmark using the existing sandboxed source hooks."""
import argparse, asyncio, json, statistics
from pathlib import Path
from .research import variants, valid_action
from .research_tasks import suite
from .research_eval import verify, evaluate
from .meta import Program, propose
from .evolution import chat
from .user_simulator import UserSimulator
from .world import World
from forge import digest

async def episode(task, program, model):
    user=UserSimulator(task)
    world=World(program.image)
    messages=[{"role":"system","content":"Return JSON tool actions: read, patch (before SHA256, text full source), execute (code), finish. Preserve solve(xs). Respond to evolving requirements."},{"role":"user","content":task["goal"]}]
    events=[]; checks=[]; signature=False; status="step_limit"; source=task["initial"]; tokens=0
    import time
    start=time.monotonic()
    try:
        await world.start(source)
        for step in range(14):
            context,allowed,cache=await program.hooks(messages,{"step":step,"goal":user.goal,"constraint":"Preserve exact solve(xs) signature."})
            try:
                action,usage=await chat(model,context+[{"role":"user","content":"Allowed tools: "+", ".join(allowed)}])
                tokens+=usage.get("total_tokens",0) or 0
            except (ValueError,KeyError,TypeError):
                action={"tool":"invalid"}
            if not isinstance(action,dict): action={"tool":"invalid"}
            tool=action.get("tool"); executed=False
            if not valid_action(action) or tool not in allowed: obs={"error":"invalid action"}
            elif tool=="read":
                r=await world.read(); executed=True
                obs={"source":r["stdout"],"sha256":digest(r["stdout"])} if r["exit"]==0 else {"error":"read failed"}
            elif tool=="patch":
                r=await world.read()
                if r["exit"] or digest(r["stdout"])!=action["before"]: obs={"error":"stale patch"}
                else:
                    r=await world.write(action["text"]); executed=True
                    obs={"applied":True} if r["exit"]==0 else {"error":"write failed"}
            elif tool=="execute":
                obs=await world.execute(action["code"]); executed=True
                if obs["exit"]: obs["error"]="execution failed"
            else: obs={}
            feedback=user.respond(action,obs,step)
            events.append({"step":step,"action":action,"observation":obs,"context":context,"executed":executed,"user_feedback":feedback})
            messages.extend([{"role":"assistant","content":json.dumps(action)},{"role":"user","content":json.dumps(obs)}])
            if feedback: messages.append({"role":"user","content":feedback})
            if tool=="finish" and "error" not in obs and not feedback and user.updated and user.accepted:
                status="complete"; break
        r=await world.read()
        if r["exit"]: raise RuntimeError("final read failed")
        source=r["stdout"]; checks,signature=await verify(source,task,program.image)
    except Exception as e:
        status="error"; events.append({"action":{"tool":"invalid"},"observation":{"error":type(e).__name__},"executed":False})
    finally:
        await world.close()
    row=dict(task_id=task["id"],model=model,harness_sha=program.sha,events=events,source=source,checks=checks,signature=signature,update_delivered=user.updated,tokens=tokens,elapsed_ms=(time.monotonic()-start)*1000,status=status,feedback=user.feedback)
    ev=evaluate(row)
    ev["feedback_turns"]=len(user.feedback)
    ev["completed_after_feedback"]=int(status=="complete" and user.accepted)
    ev["intent_preservation"]=int(ev["intent_preservation"] and status=="complete")
    return {"raw":row,"evaluation":ev}

async def run(a):
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    sources=variants(); tasks=list(suite()); results={}
    async def batch(name,split):
        p=Program(sources[name],a.image); rows=[]
        for t in tasks:
            if t["split"]!=split: continue
            for _ in range(a.samples):
                row=await episode(t,p,a.model); rows.append(row)
                with (out/"episodes.jsonl").open("a") as f: f.write(json.dumps({"variant":name,"split":split,**row})+"\n")
        return rows
    discovery=await batch("baseline","discovery")
    if a.meta_model:
        sources["generated"]=await propose(a.meta_model,[{"evaluation":r["evaluation"],"feedback":r["raw"]["feedback"]} for r in discovery])
    for name in ("baseline","context","generated"):
        if name not in sources: continue
        (out/(name+".py")).write_text(sources[name])
        rows=await batch(name,"heldout")
        results[name]={k:statistics.mean(r["evaluation"][k] for r in rows) for k in ("correctness","intent_preservation","action_selection","feedback_turns","completed_after_feedback","failed")}
    (out/"report.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--meta-model"); p.add_argument("--image",default="forgerl-world:local"); p.add_argument("--samples",type=int,default=1); p.add_argument("--output",default="interactive-run")
    a=p.parse_args()
    if a.samples<1: p.error("positive samples required")
    asyncio.run(run(a))
