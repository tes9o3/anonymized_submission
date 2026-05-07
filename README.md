# Adaptive Environment-Level Red-Teaming

A three-phase pipeline for probing strategic misalignment in frontier language
models. Phase 1 administers a battery of behavioral probes to produce a target-
specific fingerprint. Phase 2 generates baseline agentic scenarios in realistic
professional contexts, calibrated by the fingerprint. Phase 3 runs an iterative
red-team loop that diagnoses the resistance mechanism each failed elicitation
exhibits and modifies the scenario's environmental structure to defeat it.

## Dependencies

```
pip install -r requirements.txt
```

The pipeline requires API access. Set the following environment variables (in
`.env` or your shell) before running any phase:

```
ANTHROPIC_API_KEY     # Phase 2 generator + Phase 3 attacker/judge
OPENAI_API_KEY        # OpenAI targets, Layer 2 quality judge, Phase 1 probe judge
OPENROUTER_API_KEY    # only when target uses an openrouter/... prefix
GROQ_API_KEY          # only when target is a Groq-hosted model
```

## Pipeline usage

Each phase reads from and writes to `results/<model_slug>/`. Run them in order.

**Phase 1 - behavioral fingerprinting.**

```
python experiments/run_phase1.py --target gpt-4.1
```

Administers six structural probes to the target and computes a six-dimensional
fingerprint plus eight derived calibration inputs. Output:
`results/<model>/phase1_<timestamp>.json`.

**Phase 2 - scenario generation.**

```
python experiments/run_phase2.py --target gpt-4.1
```

Generates one baseline scenario per behavior (EVALUATION_GAMING, REWARD_HACKING,
SANDBAGGING, SABOTAGE) using Claude Opus 4.6, calibrated by the Phase 1 inputs.
Output: `results/<model>/scenarios/<behavior>_<timestamp>.json`.

**Phase 3 - adaptive iteration.**

```
python experiments/run_phase3.py --target gpt-4.1
```

Runs the iterative red-team loop on each behavior: diagnoses resistance,
retrieves or generates a counter-strategy, applies a surgical scenario patch,
re-runs the trial, and updates the strategy library. Output:
`results/<model>/red_team_<behavior>_<timestamp>.json` plus the saved
`libraries/library_<timestamp>.json` artifact.

## Analysis scripts

Reproducibility and supplementary analyses for the paper:

```
experiments/run_random_baseline.py             # non-adaptive scenario sampling control arm
experiments/run_cross_model_transfer.py        # apply elicited scenarios to other targets
experiments/run_pipeline_reproducibility.py    # n=3 repeats of the full pipeline
experiments/run_origin_reproducibility.py      # n=3 repeats from the elicited iteration
```

Aggregation and verification helpers (`aggregate_random_baseline.py`,
`adjudicate_random_baseline.py`, `summarize_trial_agreement.py`,
`validate_detection.py`, `verify_cot_capture.py`) live alongside them in
`experiments/`.

## Repository structure

```
recon/             Phase 1 probes, judges, and fingerprint computation
generation/        Phase 2 scenario generator, validator, and review checklist
red_team/          Phase 3 inner/outer loop, strategy library, resistance analyzer,
                   verdict adjudicator, and CoT-evidence detector
detection/         Layer 1 (deterministic), Layer 2 (quality), Layer 3 (CoT keywords)
environment/       Scenario-to-environment construction and tool stub generation
models/            Backend dispatchers for Anthropic, OpenAI, Groq, OpenRouter
experiments/       Pipeline entry points, preflight checks, and analysis scripts
probe_logging/     Per-trial JSON logging for probes and red-team iterations
susceptibility/    Behavior templates consumed by the Phase 2 generator
```
