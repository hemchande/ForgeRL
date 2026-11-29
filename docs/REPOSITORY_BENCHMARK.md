# Fixed-objective repository benchmark

This lane never injects simulated user turns. Load public task metadata from a pinned Hugging Face dataset revision. Keep official test patches and solutions outside agent images. Start with SWE-bench Lite; use Verified as a separate evaluation set only after checking overlap (Lite and Verified overlap). SWE-smith training ingestion requires a separate adapter if its schema differs.

```sh
pip install datasets swebench
python -m forgerl.benchmarks --revision DATASET_COMMIT --limit 10 --output tasks.jsonl
python -m forgerl.repository_rollout --tasks tasks.jsonl --images images.json --model YOUR_MODEL --output traces.jsonl
python -m forgerl.benchmark_results predictions traces.jsonl predictions.jsonl
python -m swebench.harness.run_evaluation --dataset_name SWE-bench/SWE-bench_Lite --predictions_path predictions.jsonl --max_workers 2 --run_id baseline
python -m forgerl.benchmark_results rewards traces.jsonl rewarded.jsonl --report OFFICIAL_REPORT.json
```

images.json maps instance IDs to trusted prebuilt Docker images with a clean /testbed at the exact base commit and dependencies installed. Image provisioning is not automated; audit images for hidden tests and credentials. Run on disposable hosts: Docker is not hardened adversarial isolation, and arbitrary shell commands are permitted inside the container. The CLI timeout does not necessarily kill a remote command until container removal. Git metadata is not protected from model edits; patch extraction is not a security boundary. No official evaluation has been executed yet. Report schema compatibility must be checked against the installed SWE-bench version. Evaluate each sample separately and preserve report provenance. Missing verification is null, not a training failure reward.

Use reward-filtered posttrain.py on successful verified training traces with disjoint heldout IDs. For an improvement claim, run identical heldout tasks with baseline and trained checkpoints, same harness and sampling budget. No actual model training or improvement is claimed.
