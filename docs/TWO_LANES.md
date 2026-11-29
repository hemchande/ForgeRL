# Controlled model and harness experiments

Lane A freezes the harness and compares policy checkpoints on disjoint coding objectives using executable rewards. Existing Docker CI exercises three synthetic tasks with deterministic inference; it is not post-training. A real token-level trainer, action masks, checkpoint evaluation and real model benchmark repair remain necessary.

Lane B freezes the model and uses a stateful simulated user. The interactive runner triggers a requirement change after a successful patch, premature finish, or fallback step; failed actions elicit recovery feedback and the first subsequent finish elicits a request to test. Hidden expected outputs are never provided to the simulator. This is deterministic simulated feedback, not measured human sentiment. It does not yet verify that the requested test was actually performed. Cache hooks are not exercised in this runner.

```sh
python -m forgerl.interactive --model YOUR_MODEL --meta-model YOUR_MODEL --samples 2
```

Requires the existing Docker world image and OpenAI-compatible inference endpoint. Discovery evidence is used to propose source; candidate source is frozen before heldout evaluation. Raw traces and scores are appended to JSONL; source and aggregate report are saved. No interactive benchmark has yet been run. Compare fixed model and harness variants, then a 2x2 checkpoint/harness experiment after training exists.
