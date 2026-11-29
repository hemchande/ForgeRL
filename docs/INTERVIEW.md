# Interview walkthrough

## 90-second overview
ForgeRL separates policy inference, agent control, isolated execution, independent verification and trajectory persistence. It explores two optimization loops: reward-labeled experience for model post-training and evaluated evidence for harness source evolution. The task runtime adds a reusable registry and bounded dispatcher with HTTP and RabbitMQ adapters.

## Demo
1. Show the passing Docker smoke test and six deterministic episodes.
2. Explain a rollout in pipeline.py: context, action, observation, final source, independent verifier.
3. Show runtime.py multiprocessing workers and task_runtime.py async dispatcher; distinguish process and coroutine concurrency.
4. Show task_queue.py: persistent messages, publisher confirms, result before ack. Explain duplicate execution on crash and why idempotency is next.
5. Show source_experiment.py and research.py: discovery/heldout separation, candidate source, fresh rollouts, ablations.
6. Explain why fixture improvement is not model improvement, and why group advantages are not a trainer.

## Evidence and limitations
- [Docker smoke test](https://github.com/hemchande/ForgeRL/actions/runs/46058586663): passed.
- [Fixture harness experiment](https://github.com/hemchande/ForgeRL/actions/runs/46070968929): passed.
- [Real-model benchmark](https://github.com/hemchande/ForgeRL/actions/runs/46072912594): failed in benchmark execution; root cause not established.
- New runtime tests and broker integration require verification. No production scale or adversarial security claims.

## Design questions
- How would you recover after a worker dies after publishing a result but before ack?
- How would you bound inference demand across pods rather than per process?
- How would you isolate untrusted code without granting Docker socket access?
- How would you prevent verifier reward hacking?
- How would you export tokenizer-aligned action masks and behavior logprobs for GRPO?
- How would you distinguish model improvement from harness improvement?
- Why does changed harness behavior require fresh rollouts rather than fixed action replay?

## Next steps
Durable job state and idempotency, remote sandbox API, broker integration CI, distributed storage, real-model benchmark repair, heldout statistics, token-level trainer export. Keep these explicitly separate from demonstrated features.
