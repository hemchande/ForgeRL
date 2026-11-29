# Checkpoint comparison
Run the same heldout fixed-goal tasks with the same repository images, harness prompt, sample count and generation settings for both checkpoints. Evaluate each sample with official SWE-bench, then concatenate rewarded rows per checkpoint. Keep all verification failures visible and resolve missing results before comparison.

```sh
python -m forgerl.checkpoint_compare baseline-rewards.jsonl trained-rewards.jsonl --output comparison.json
```

The comparison enforces matching task/sample keys, base commits, system prompts, user objectives and image strings. Use immutable image digests and record model checkpoint hashes and decoding settings externally; matching image tags alone does not guarantee identical images. Bootstrap resamples task-level mean differences, not independent episodes. Small or correlated repository samples make intervals descriptive. No checkpoint comparison has yet been executed on real model outputs.
