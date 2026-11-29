from .task_runtime import Registry

registry = Registry()

@registry.register("rollout", concurrency=4, timeout=900)
async def run_rollout(payload, services):
    row = await services.rollout(task_id=payload["task_id"], sample=int(payload.get("sample",0)), model=payload["model"])
    key = await services.artifacts.put(row["episode_id"], row)
    return {"artifact": key, "reward": row["reward"]}

@registry.register("normalize", concurrency=2)
async def normalize_group(payload, services):
    rows = [await services.artifacts.get(key) for key in payload["episodes"]]
    if not rows or len({(r["task_id"],r["policy"],r.get("system","")) for r in rows}) != 1:
        raise ValueError("expected one nonempty policy/task group")
    if len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate episode")
    return services.normalize(rows)
