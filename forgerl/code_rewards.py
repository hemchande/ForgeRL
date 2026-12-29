"""Pure reward profiles, separate from harness selection metrics."""
from .code_eval import digest, VERSION
import math

PROFILES = {
    "binary_v1": {},
    "partial_v1": {},
    "efficiency_only_v1": {"token_efficiency": 0.625, "latency_efficiency": 0.375},
    "decision_v1": {"tool_correctness": 0.65, "retry_behavior": 0.35},
    "balanced_v1": {"tool_correctness": 0.40, "retry_behavior": 0.20,
                    "token_efficiency": 0.25, "latency_efficiency": 0.15},
}

def aggregate(records, profile):
    if profile not in PROFILES: raise ValueError("unknown profile")
    if not records or len({r["trajectory_id"] for r in records}) != 1: raise ValueError("expected one trajectory")
    scores = {}
    for r in records:
        if r["scope"] != "trajectory": continue
        if r["evaluator_version"] != VERSION: raise ValueError("unexpected evaluator version")
        dim = r["dimension"]
        if dim in scores: raise ValueError("duplicate dimension")
        scores[dim] = r
    outcome = scores.get("goal_completion", {})
    passed = outcome.get("score") == 1
    eligible = outcome.get("status") == "completed"
    gate = "passed" if passed else "failed"
    reward = None
    components = {}
    weights = PROFILES[profile]
    if not eligible: gate = "missing_verification"
    elif outcome.get("metrics", {}).get("confirmed_hard_violation") is True: reward=-1.; gate="hard_violation"
    elif profile == "binary_v1": reward = float(passed)
    elif not passed:
        partial = outcome["metrics"].get("partial_correctness")
        if partial is None:
            # Binary fallback is explicit, not a fabricated partial score.
            gate = "failed_binary_fallback"
            reward = 0.
        elif not isinstance(partial,(float,int)) or not math.isfinite(partial) or not 0<=partial<=1:
            raise ValueError("invalid partial correctness")
        else: reward = .49*partial if weights else min(.99,partial)
    elif not weights: reward = 1.
    else:
        for dim in weights:
            r = scores.get(dim, {})
            if r.get("status") == "completed": components[dim] = r["score"]
        if set(components) != set(weights):
            # Do not compare a trajectory on a different effective objective.
            gate = "missing_behavioral_evidence"
            eligible = False
        else: reward = .70 + .30*sum(weights[k]*components[k] for k in weights)
    ids = sorted(r["evaluation_id"] for r in records)
    config = {"profile": profile,"weights": weights,"success_floor": .70,"failure_cap": .49,"version": 1}
    return {"reward_id": digest([ids,config]), "trajectory_id": records[0]["trajectory_id"],
            "profile_id": profile, "profile_sha256": digest(config), "evaluation_ids": ids,
            "component_scores": components, "gate_result": gate, "terminal_reward": reward,
            "training_eligible": eligible and reward is not None}
