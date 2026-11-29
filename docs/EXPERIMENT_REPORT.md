# Experiment report protocol

Record git SHA, dataset revision, instance IDs, image digests, model revision, generation settings, sample count, seed, hardware, evaluator version and raw artifact checksums. Keep train and heldout repositories disjoint where possible; audit issue and patch overlap. Report missing verification separately.

## Current evidence
Historical Docker mock smoke and fixture harness tests passed. Real-model run 46072912594 failed on malformed JSON. Commit 8c0fb73 requests JSON mode and handles malformed actions. No real SWE-bench score, trained checkpoint or measured improvement yet.

## New adapters
provision.py pulls official instance images and checks base commit; naming convention and image contents need live verification. Official images must be audited for hidden tests before exposing them to an agent. GRPO loss accepts aligned per-token log probabilities and action masks, with per-episode normalized loss and group-relative advantages. It is not a complete trainer; exact behavior token capture and optimizer integration remain outstanding.
