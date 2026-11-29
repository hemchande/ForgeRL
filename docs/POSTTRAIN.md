# Model post-training lane

A first real weight-update implementation uses reward-filtered supervised fine-tuning, not GRPO. Successful model-generated trajectories are converted into per-action chat examples; system, user and observation tokens are masked. The tokenizer's chat template must produce a matching prefix; incompatible or overlength examples are skipped. Train and heldout task IDs must be disjoint. Use genuine model-generated trajectories, not mock traces, for an empirical claim.

```sh
pip install -r requirements.training.txt
python -m forgerl.posttrain model-rollouts.jsonl --model Qwen/Qwen2.5-Coder-1.5B-Instruct --train-tasks divide reverse --heldout-tasks unique --output checkpoints/sft
```

Task IDs above assume the bundled registry. Serve base and saved checkpoint separately using a compatible inference server, then run the same heldout objective suite, fixed harness and sampling settings. Existing bundled tasks are far too small for a generalization claim. No training run or checkpoint improvement has been verified. Full parameter SFT may require substantial memory; use a GPU environment. Next: expand coding objectives, record exact behavior token IDs/logprobs, add on-policy GRPO and paired checkpoint evaluation.
