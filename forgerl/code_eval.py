"""Versioned, evidence-backed coding-agent evaluations. No model calls."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json, math, shlex
from collections import Counter

VERSION = "1.0.0"

def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class EvaluationRecord:
    evaluation_id: str
    trajectory_id: str
    evaluator_id: str
    evaluator_version: str
    scope: str
    step_id: str | None
    dimension: str
    status: str
    score: float | None
    metrics: dict
    failure_labels: tuple
    evidence_refs: tuple

def record(row, evaluator, dimension, score=None, *, step=None, status="completed", metrics=None, labels=(), evidence=()):
    if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("invalid evaluation score")
    if status != "completed" and score is not None:
        raise ValueError("unavailable score must be null")
    identity = [row["episode_id"], evaluator, VERSION, dimension, step, status, score, metrics or {}, labels, evidence]
    return asdict(EvaluationRecord(digest(identity), row["episode_id"], evaluator, VERSION,
        "step" if step is not None else "trajectory", step, dimension, status, score, metrics or {}, tuple(labels), tuple(evidence)))

class Registry:
    def __init__(self): self._evaluators = {}
    def register(self, name, version, fn):
        if (name, version) in self._evaluators: raise ValueError("duplicate evaluator")
        self._evaluators[name, version] = fn
    def evaluate(self, row, verification, budgets, specs=None):
        result = []
        for key in (specs if specs is not None else self._evaluators):
            result.extend(self._evaluators[key](row, verification, budgets))
        return result

def outcome(row, verification, budgets):
    status = verification.get("status", "missing")
    # Official binary resolution is independent of the optional granular report.
    valid = status in {"passed", "failed"}
    if valid and row.get("termination") in {"error", "infrastructure_error"}:
        valid = False
    refs = [verification["report_sha256"]] if "report_sha256" in verification else []
    metrics = {"verification_status": status}
    if valid:
        metrics["resolved"] = status == "passed"
    partial = verification.get("partial_correctness")
    if partial is not None and valid:
        metrics["partial_correctness"] = partial
    if "test_pass_rates" in verification: metrics["test_pass_rates"] = verification["test_pass_rates"]
    if verification.get("confirmed_hard_violation") is True: metrics["confirmed_hard_violation"]=True
    return [record(row, "outcome", "goal_completion",
                   float(status == "passed") if valid else None,
                   status="completed" if valid else "insufficient_evidence", metrics=metrics,
                   labels=("outcome.incomplete_goal",) if valid and status == "failed" else (),
                   evidence=refs)]

def actions(row, verification, budgets):
    result = []
    steps = row.get("trace", [])
    if not steps:
        return [record(row, "actions", "tool_correctness", status="insufficient_evidence")]
    invalid = 0
    for i, step in enumerate(steps):
        action = step.get("action", {})
        observation = step.get("observation", {})
        # Failed tests are NOT invalid tools. Only explicit tool contract failures count.
        bad = action.get("tool") == "invalid" or observation.get("error") == "invalid action"
        invalid += bad
        result.append(record(row, "actions", "tool_correctness", float(not bad),
            step=str(i), labels=("tool.invalid_action",) if bad else (), evidence=(f"trace:{i}",)))
    result.append(record(row, "actions", "tool_correctness", 1-invalid/len(steps),
                         metrics={"invalid_actions": invalid, "actions": len(steps)}))
    return result

def is_read_only(action):
    if action.get("tool") in {"Read", "Glob", "Grep"}: return True
    if action.get("tool") != "execute": return False
    cmd=action.get("command","")
    if not isinstance(cmd,str) or any(c in cmd for c in ";|&><$\n`"): return False
    try: parts=shlex.split(cmd)
    except ValueError: return False
    return bool(parts) and parts[0] in {"cat","head","tail","ls","pwd"}

def retries(row, verification, budgets):
    result = []
    eligible = repeated = 0
    previous = None
    for i, step in enumerate(row.get("trace", [])):
        a, o = step.get("action", {}), step.get("observation", {})
        if not is_read_only(a) or not o or o.get("is_error") or o.get("error") or o.get("truncated") or o.get("exit",0)!=0:
            previous = None
            continue
        eligible += 1
        key = digest([a,o])
        bad = key == previous
        repeated += bad
        # A conservative observable proxy, not proof of causal waste.
        result.append(record(row, "retries", "retry_behavior", float(not bad), step=str(i),
            labels=("retry.redundant_read_candidate",) if bad else (), evidence=(f"trace:{i}",)))
        previous = key
    result.append(record(row, "retries", "retry_behavior", 1-repeated/eligible if eligible else None,
        status="completed" if eligible else "insufficient_evidence",
        metrics={"redundant_read_candidates": repeated, "eligible_read_actions": eligible,
                 "method":"consecutive identical successful read actions/results; no claim about hidden state"}))
    return result

def efficiency(row, verification, budgets):
    result = []
    for dim, key in (("token_efficiency", "tokens"), ("latency_efficiency", "agent_ms")):
        actual, target = row.get("telemetry", {}).get(key), budgets.get(key)
        valid = isinstance(actual, (int,float)) and not isinstance(actual,bool) and math.isfinite(actual) and actual >= 0 and isinstance(target,(int,float)) and not isinstance(target,bool) and math.isfinite(target) and target > 0
        score = max(0., 1-max(0., actual-target)/target) if valid else None
        result.append(record(row, "efficiency", dim, score,
            status="completed" if valid else "insufficient_evidence",
            metrics={"actual": actual, "budget": target},
            labels=(f"efficiency.excessive_{key}",) if valid and actual > target else ()))
    return result

def diagnostic(row, verification, budgets):
    # A flat shell trace cannot reliably attribute reasoning/context/delegation.
    return [record(row, "diagnostic", d, status="insufficient_evidence")
            for d in ("reasoning_quality", "context_preservation", "delegation_quality")]

registry = Registry()
for name, fn in (("outcome", outcome), ("actions", actions), ("retries", retries),
                 ("efficiency", efficiency), ("diagnostic", diagnostic)):
    registry.register(name, VERSION, fn)

def failure_index(rows):
    """Structured clusters, grouped by label, deduplicating evaluation IDs."""
    groups = {}
    seen = set()
    for r in rows:
        if r["evaluation_id"] in seen: continue
        seen.add(r["evaluation_id"])
        for label in r["failure_labels"]:
            g = groups.setdefault(label, {"evaluation_ids": [], "trajectory_ids": set()})
            g["evaluation_ids"].append(r["evaluation_id"])
            g["trajectory_ids"].add(r["trajectory_id"])
    return {k: {"count": len(v["evaluation_ids"]), "trajectory_count": len(v["trajectory_ids"]),
                "trajectory_ids": sorted(v["trajectory_ids"]), "evaluation_ids": sorted(v["evaluation_ids"])}
            for k,v in sorted(groups.items())}
