# SWE-bench coding-agent harness comparison

This evaluation lane compares **actual Claude Code CLI** against ForgeRL's JSON shell-action harness, not a Claude imitation. No optimizer/backpropagation runs in this lane. GRPO remains a separate optimization target; these remote chat traces are not exact-token training samples.

## Data boundaries

Pin the SWE-bench Lite dataset revision and use the same task IDs/sample indices for both harnesses. The agent-facing projection contains only instance_id, repo, base_commit and problem_statement. Keep environment_setup_commit, version and created_at as trusted provisioning/provenance metadata; hints_text is withheld by default. Keep reference patch, test_patch, FAIL_TO_PASS and PASS_TO_PASS exclusively in the verifier lane. Do not mount the private dataset or verifier logs in the agent container.

## Run on a dedicated disposable Docker host

Prerequisites: Docker, pinned SWE-bench and datasets Python dependencies, a known model revision served through an OpenAI-compatible endpoint for ForgeRL and an Anthropic-compatible scoped model gateway for Claude Code. Install a pinned genuine Claude Code CLI into trusted **agent** images derived from clean official instance images; record image digests in agent-images.json (both arms must use the same images). Verify the base commit and clean tree. Never put hidden tests, credentials, Docker sockets, or host mounts into agent images. Audit repository/project hooks and settings. Run with a non-root image user when compatible.

Claude Code needs inference network access: configure a dedicated network with externally enforced deny-by-default egress allowing only the scoped, budgeted Anthropic-compatible gateway. A Docker network name alone does **not** enforce egress isolation. The adapter refuses the default bridge, host and none networks, but the operator must verify network policy, gateway authentication and spending controls before use. No provider key is injected by this adapter; the gateway/runner must implement safe authentication. Do not expose unrestricted model credentials to generated shell commands. The CLI budget is an estimate, not an enforcement boundary. Neither Docker nor Git patch extraction is a hardened hostile-agent security boundary.

Start with two tasks and one sample per arm. Pin identical served checkpoint if possible. Claude turns and ForgeRL action steps are not equivalent; the native policy has temperature 0.7 and max output 1024 per call. This is a harness-system comparison, not a controlled causal claim about proprietary internal logic. Use comparable external total cost, token and wall-time caps before scaling.

    mkdir -p run/private
    python -m forgerl.benchmarks --revision DATASET_COMMIT --limit 2 --output run/tasks.jsonl --private-output run/private/tasks.jsonl
    python -m forgerl.provision run/tasks.jsonl run/base-images.json
    # Prepare and audit derived images with pinned Claude Code CLI, then create run/agent-images.json.
    export MODEL_URL=https://YOUR_GATEWAY/v1/chat/completions
    python -m forgerl.repository_rollout --tasks run/tasks.jsonl --images run/agent-images.json --model SAME_PINNED_MODEL --no-logprobs --harness forgerl --output run/forge.jsonl --samples 1 --workers 1 --max-steps 20
    python -m forgerl.repository_rollout --tasks run/tasks.jsonl --images run/agent-images.json --model SAME_PINNED_MODEL --harness claude_code --claude-network RESTRICTED_GATEWAY_NETWORK --claude-gateway http://SCOPED_GATEWAY --budget 1 --output run/claude.jsonl --samples 1 --workers 1 --max-steps 20

Export predictions per sample and use official SWE-bench evaluation (fresh official verifier image, not the mutable agent container). Pin the verifier package and dataset revision; if the installed CLI cannot pin the revision, supply a local pinned dataset supported by that version. Do not rely on the dataset moving default.

    python -m forgerl.benchmark_results predictions run/forge.jsonl run/forge.predictions.jsonl --sample 0
    python -m forgerl.benchmark_results predictions run/claude.jsonl run/claude.predictions.jsonl --sample 0
    python -m swebench.harness.run_evaluation --dataset_name SWE-bench/SWE-bench_Lite --predictions_path run/forge.predictions.jsonl --max_workers 1 --run_id forge-s0
    python -m swebench.harness.run_evaluation --dataset_name SWE-bench/SWE-bench_Lite --predictions_path run/claude.predictions.jsonl --max_workers 1 --run_id claude-s0

Locate official aggregate reports for each run and construct run/reports.json (paths relative to that file):

    {
      "forgerl": {"0": {"predictions": "forge.predictions.jsonl", "report": "forge.report.json"}},
      "claude_code": {"0": {"predictions": "claude.predictions.jsonl", "report": "claude.report.json"}}
    }

Optional details maps instance_id to the official per-instance report containing tests_status with FAIL_TO_PASS and PASS_TO_PASS success/failure arrays. Use the pinned verifier's documented grading output; if unavailable, partial credit uses an explicit binary fallback. The experiment checks prediction patch and model against the trace; the operator must ensure the report actually came from those predictions and mark any ambiguous/infrastructure failures as missing. Do not silently grade unverified traces. Record report/dataset/image hashes and gateway/checkpoint/CLI versions with the run.

    python -m forgerl.swebench_experiment --traces run/forge.jsonl run/claude.jsonl --reports run/reports.json --private-tasks run/private/tasks.jsonl --token-budget 20000 --latency-budget-ms 300000 --output run/evaluation

Outputs: trajectories.jsonl, evaluations.jsonl, rewards.jsonl, failure_clusters.json and summary.json. Keep these private until audited for credentials or sensitive tool output. Structured clusters deduplicate evaluation IDs; reasoning/context/delegation are explicitly unknown until evidence-backed evaluators exist.

## Reward profiles

Binary correctness and partial test credit are baseline controls. Partial correctness is 0.8 target-test pass fraction + 0.2 regression-test pass fraction (renormalize for absent regression set); use only fully accounted test IDs. Composite failures max at 0.49; verified successes occupy 0.70–1.0. Composite profiles consume deterministic contract validity, consecutive identical successful read operations (a conservative redundancy proxy, not proof of causal waste), provider tokens and elapsed agent time. The efficiency-only profile is usable when read evidence is missing. Never impute unknown scores or penalize a legitimate failing test. Hard violations require independent evidence and are not automatically inferred from a shell trace. All weights are illustrative pilot choices. Actual model-level GRPO is not part of this runner.

Compare verified task success independently of reward. Report paired task-weighted success difference with descriptive bootstrap intervals only for complete matched sets; failure counts and missing pairs are visible. Efficiency metrics compare jointly successful paired samples; separately inspect total usage for all trajectories. The current parser records tool events, not exact tokens or reliable per-tool timings. Native action validity and Claude tool handling are imperfect proxies, not fully equivalent. Validate usage totals and latency semantics across providers before interpreting composite score differences.

## Validation status

Local unit/fixture tests exercise evaluation schema, grading adapters, CLI event parser and group pairing. No live Docker, Claude Code credentials or SWE-bench verification were available in the development environment. No performance results or model improvement are claimed.

## GitHub-hosted runner

The workflow `.github/workflows/swebench-harness.yml` runs a no-credentials Docker smoke test on PRs (synthetic, not a real SWE-bench benchmark). After the workflow is on the default branch, use Actions → SWE-bench harness comparison → Run workflow. The default `prepare` mode provisions real pinned SWE-bench task images without inference. Choose `compare` explicitly for paid calls. The runner defaults to two tasks and one sample per harness; limits are two tasks, two samples and twenty steps.

Configure the repository Actions secret `ANTHROPIC_API_KEY` through GitHub Settings → Secrets and variables → Actions. Supply an exact accessible Claude API model ID and pinned npm CLI version; both harnesses use the same fixed model through a narrow Anthropic relay. Native token generation is via the Anthropic Messages API, not trainable GRPO token data. A strict model string check rejects unexpected model responses on the native arm; CLI-reported model usage is retained privately. The relay only permits Messages and Count Tokens requests, fixes upstream host, strips client credentials, and limits requests/body/output tokens. The relay key exists only in a trusted container. The CLI receives a dummy local token and attaches to an internal Docker network; no host storage mounts or Docker socket are exposed. This network pattern is not a hardened hostile-code sandbox: use an ephemeral disposable host, narrow provider budgets, and dedicated credentials. Request caps do not guarantee a dollar cap. Never enable paid execution on PR events.

The official verifier is pinned to SWE-bench 4.1.0 and receives the actual local pinned dataset JSONL; it executes separately after the relay is removed. Empty predictions from completed agents are official negative outcomes, while errors/missing reports prevent complete paired claims. Only aggregate comparison/coverage/failure counts and provenance are uploaded to Actions. Raw traces, predictions, hidden metadata and logs stay private on the ephemeral runner and are discarded. The comparison workflow is intentionally new: Docker smoke tests and CLI/provisioning/official verification must succeed on Actions before claiming validated live results.
