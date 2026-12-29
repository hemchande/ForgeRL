#!/usr/bin/env bash
# Only called on a trusted ephemeral runner. Agent containers never receive the upstream key.
set -euo pipefail
umask 077
arm="$1"
: "${ANTHROPIC_API_KEY:?configure the repository secret}"
: "${MODEL:?}" "${TASKS:?}" "${SAMPLES:?}" "${STEPS:?}"
case "$arm" in forgerl|claude_code) ;; *) exit 2 ;; esac
net=forgerl-ci-internal
gateway=forgerl-ci-gateway
cleanup() { docker rm -f "$gateway" >/dev/null 2>&1 || true; docker network rm "$net" >/dev/null 2>&1 || true; }
trap cleanup EXIT
request_cap=$((TASKS * SAMPLES * (STEPS * 3 + 10)))
docker network create --internal "$net" >/dev/null
# Trusted relay gets one external route; agent only attaches to the internal net.
docker run -d --name "$gateway" --cap-drop ALL --security-opt no-new-privileges \
  --read-only --memory 256m --pids-limit 64 --network bridge -p 127.0.0.1:18080:8080 \
  -e ANTHROPIC_API_KEY -e FORGERL_MODEL="$MODEL" -e FORGERL_REQUEST_CAP="$request_cap" \
  -e FORGERL_OUTPUT_CAP=32768 forgerl-ci-gateway:local >/dev/null
docker network connect --alias forgerl-relay "$net" "$gateway"
unset ANTHROPIC_API_KEY
for i in {1..20}; do
  if curl -fsS http://127.0.0.1:18080/health >/dev/null; then break; fi
  sleep 1
done
curl -fsS http://127.0.0.1:18080/health >/dev/null
# Verify the agent-side network really is internal, not an ordinary bridge.
test "$(docker network inspect "$net" --format '{{.Internal}}')" = true
args=()
if [ "$arm" = claude_code ]; then
  args+=(--claude-network "$net" --claude-gateway http://forgerl-relay:8080 --budget 1)
fi
MODEL_PROTOCOL=anthropic MODEL_URL=http://127.0.0.1:18080/v1/messages \
  python -m forgerl.repository_rollout --tasks run/tasks.jsonl --images run/agent-images.json \
  --model "$MODEL" --harness "$arm" --samples "$SAMPLES" --max-steps "$STEPS" --workers 1 \
  --no-logprobs --output "run/$arm.jsonl" "${args[@]}" >"run/private/$arm.log" 2>&1
