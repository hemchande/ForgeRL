"""Claude Code CLI adapter for an operator-provisioned, isolated runner.

No credentials are installed or copied by this module. The caller must supply a
network with enforced egress restrictions and a scoped model-only gateway.
"""
import json

def cli_args(model, max_turns, budget, prompt):
    if max_turns < 1 or not 0 < budget <= 5: raise ValueError("bounded turns and USD budget required")
    return ["claude", "--print", "--output-format", "stream-json", "--verbose",
            "--model", model, "--max-turns", str(max_turns), "--max-budget-usd", str(budget),
            "--permission-mode", "acceptEdits", "--tools", "Read,Edit,Write,Glob,Grep,Bash",
            "--allowedTools", "Read,Edit,Write,Glob,Grep,Bash",
            "--disallowedTools", "WebSearch,WebFetch,Agent,Task,mcp__*",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--setting-sources", "", "--settings", '{"disableAllHooks":true}',
            "--", prompt]

def parse_stream(text):
    """Join tool_use and tool_result by ID, not by message order."""
    steps, pending, messages, final = [], {}, [], None
    for line in text.splitlines():
        if not line.strip(): continue
        e = json.loads(line)
        if e.get("type") == "assistant":
            msg = e.get("message", {})
            messages.append(msg)
            for block in msg.get("content", []):
                if block.get("type") != "tool_use": continue
                key = block["id"]
                if key in pending: raise ValueError("duplicate tool use ID")
                step = {"action": {"tool": block["name"], "arguments": block.get("input", {})},
                        "observation": {}, "tool_use_id": key}
                pending[key] = step
                steps.append(step)
        elif e.get("type") == "user":
            for block in e.get("message", {}).get("content", []):
                if not isinstance(block,dict) or block.get("type") != "tool_result": continue
                step = pending.pop(block.get("tool_use_id"), None)
                if step is None: continue
                step["observation"] = {"content": block.get("content"), "is_error": block.get("is_error", False)}
        elif e.get("type") == "result":
            if final is not None: raise ValueError("multiple terminal results")
            final = e
    if final is None: raise ValueError("missing Claude Code result")
    usage = final.get("usage") or {}
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    tokens = sum(usage.get(k,0) for k in keys) if all(k in usage for k in keys[:2]) else None
    return {"trace": steps, "telemetry": {"tokens": tokens, "agent_ms": final.get("duration_ms"),
             "provider_cost_usd": final.get("total_cost_usd")}, "reported_model_usage": final.get("modelUsage"),
            "terminal_subtype": final.get("subtype"), "is_error": final.get("is_error"),
            "unmatched_tools": len(pending), "result": final}
