# Task runtime and interview architecture

The existing model rollout pipeline is now exposed through a process-scoped registry, bounded async dispatcher and internal HTTP adapter. The same image can enable different task names using FORGERL_TASKS. LocalArtifacts atomically publishes JSON files; it is not distributed object storage.

```mermaid
flowchart LR
 HTTP --> Dispatcher
 Dispatcher --> Registry
 Registry --> Rollout
 Registry --> Normalize
 Rollout --> Inference
 Rollout --> Sandbox
 Rollout --> Artifacts
 Normalize --> Artifacts
```

Run on a trusted Docker-capable host:
```sh
pip install -r requirements.runtime.txt
docker build -f Dockerfile.world -t forgerl-world:local .
export MODEL_URL=http://127.0.0.1:8000/v1/chat/completions
uvicorn forgerl.task_api:app --host 127.0.0.1 --port 8080
curl http://127.0.0.1:8080/tasks
curl -X POST http://127.0.0.1:8080/tasks/rollout -H 'Content-Type: application/json' -d '{"task_id":"divide","model":"mock"}'
```
Start the existing mock inference server separately for a deterministic smoke test. The worker image supports the HTTP runtime but does not include a Docker CLI or sandbox credentials; use host execution for rollout until a remote sandbox adapter is implemented. Do not mount a privileged Docker socket into an internet-facing API.

## Interview evidence
- Existing Docker end-to-end smoke test: six scripted episodes, real sandbox and multiprocessing workers. [CI](https://github.com/hemchande/ForgeRL/actions/runs/46058586663).
- Harness fixture experiment: deterministic regression test, not evidence of model improvement.
- Real-model benchmark [run](https://github.com/hemchande/ForgeRL/actions/runs/46072912594) failed at benchmark execution after inference startup. No real-model improvement claim.
- Registry and local artifact adapter: new unit tests; CI verification pending at publication.

## Next milestones
Durable broker with acknowledgments, job leases and idempotency; external scheduler; remote sandbox service; shared inference connection pool; PostgreSQL and object storage; tokenizer-aligned rollout export and trainer integration. Existing Temporal path is separate from this runtime. HTTP calls wait for completion; this is not durable asynchronous submission. No public authentication or admission control beyond in-process concurrency. Local artifact files require a persistent volume to survive pod replacement.
