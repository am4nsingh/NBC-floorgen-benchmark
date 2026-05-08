# NBC Floor Plan Benchmark

Benchmarking LLMs (GPT-4o, Claude, Gemini) on their ability to evaluate residential floor plans against **India's National Building Code (NBC 2016)**, using the [ResPlan dataset](https://arxiv.org/abs/2508.14006) of 17,000 vector-graph floor plans.

Supports two evaluation modes:
- **Standard mode** — score LLMs on identifying compliance/non-compliance of as-is plans
- **Violation-detection mode** — inject deliberate NBC violations into plans and test whether LLMs can catch them

## Architecture

```
nbc_benchmark/
├── config.py                  # Central configuration (paths, API keys, params)
├── data/
│   ├── loader.py              # ResPlan → structured JSON extraction
│   └── mutator.py             # Mutation engine: inject NBC violations into plans
├── nbc_rules/
│   └── rules.py               # Deterministic NBC 2016 compliance engine (ground truth)
├── prompts/
│   └── templates.py           # LLM prompt templates (standard + violation-detection)
├── llm_clients/
│   └── base.py                # Unified client for OpenAI / Anthropic / Google
├── evaluation/
│   ├── scorer.py              # Alignment & scoring (+ binary classification metrics)
│   ├── pipeline.py            # End-to-end benchmark orchestrator (both modes)
│   └── report.py              # Text reports, CSV exports, charts
└── utils/
    └── helpers.py             # Logging, timing, JSON utilities

run_benchmark.py               # Main CLI (supports both standard + mutation modes)
run_violation_benchmark.py     # Dedicated violation-detection runner
run_ground_truth_only.py       # Generate ground truth without LLM calls
preview_mutations.py           # Inspect mutated plans before running benchmark
```

## NBC 2016 Checks Evaluated

| Category | Key Rules | Source |
|---|---|---|
| **Room Dimensions** | Min area (9.5 m² habitable, 5.0 m² kitchen, 1.5 m² bathroom), min widths | Part 3, Clause 8 |
| **Ventilation & Light** | Window opening ≥ 1/10 floor area, bathroom windows ≥ 0.37 m² | Part 3, Clause 9 |
| **Fire Safety & Egress** | Front door presence, door widths ≥ 0.9 m, staircase widths | Part 4 |
| **Setbacks & FAR** | Ground coverage ≤ 75%, FAR limits | Part 3, Dev. Control |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set API keys
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."

# 3. Preview ground truth (no API calls needed)
python run_ground_truth_only.py --pkl /path/to/ResPlan.pkl --sample 10 --verbose

# 4. Standard benchmark
python run_benchmark.py --pkl /path/to/ResPlan.pkl --sample 100 --tag run_001

# 5. Violation-detection benchmark (mixed legal + illegal plans)
python run_benchmark.py --pkl /path/to/ResPlan.pkl --sample 200 --mutations --tag viol_001
```

## Violation-Detection Mode

The mutation engine takes valid floor plans and deliberately injects NBC violations to create "illegal" plans. This tests the most important capability: can the LLM **catch what's wrong**?

### Mutation types

| Category | Mutations | What it does |
|---|---|---|
| Room Dimensions | `shrink_rooms`, `remove_habitable` | Shrink rooms below min area/width; remove all habitable rooms |
| Ventilation | `reduce_ventilation`, `remove_bath_windows` | Lower window-to-floor ratios below 1/10; remove bathroom windows |
| Fire Safety | `remove_front_door`, `narrow_doors`, `narrow_stairs` | Delete front door; narrow doors below 0.9 m; narrow staircases |
| Setbacks & FAR | `inflate_coverage_far` | Push ground coverage above 75% and FAR above 2.5 |

### Difficulty levels

- **Subtle** — values just barely below thresholds (80-99% of minimum). Hard to catch.
- **Medium** — clearly below thresholds (50-80%). Should be detectable.
- **Obvious** — far below thresholds (10-50%). Easy to catch.
- **Sweep** — equal mix of all three tiers for sensitivity analysis.

### Usage examples

```bash
# Preview mutations without calling LLMs
python preview_mutations.py --pkl /path/to/ResPlan.pkl --sample 20 --verbose

# 50/50 legal-illegal split, medium difficulty
python run_benchmark.py --pkl /path/to/ResPlan.pkl --mutations --sample 200

# Stress test with subtle violations
python run_benchmark.py --pkl /path/to/ResPlan.pkl --mutations --difficulty subtle

# Difficulty sweep (1/3 subtle + 1/3 medium + 1/3 obvious)
python run_benchmark.py --pkl /path/to/ResPlan.pkl --mutations --difficulty sweep

# Heavy mutations: 70% illegal, up to 5 violations each
python run_benchmark.py --pkl /path/to/ResPlan.pkl --mutations \
    --illegal-ratio 0.7 --min-violations 1 --max-violations 5

# Decomposed prompting (one LLM call per NBC category, with category-specific
# few-shot examples). Costs ~4x more tokens per plan but lifts per-category
# detection for small local models — particularly fire-safety, which tends
# to sit at 0% on llama3.1 / mistral with the all-at-once prompt.
python run_violation_benchmark.py --pkl /path/to/ResPlan.pkl \
    --sample 20 --tag decomp_smoke --llms llama3.1 --decomposed
```

### Prompting modes

- **All-at-once (default)** — a single prompt lists all 11 NBC rules and asks the LLM to return every violation in one JSON object. Cheapest; works well for frontier models but loses coverage on small locals.
- **`--decomposed`** — the benchmark runs one focused pass per NBC category (room_dimensions, ventilation_light, fire_safety_egress, setbacks_far). Each pass has a worked few-shot example and an explicit iteration checklist. The per-category `violations_found` lists are merged into a single aggregated response, scored identically to all-at-once. A parse failure in one category does not poison the others. Recommended when a target category is at 0% under all-at-once.

### Violation-detection metrics

- **Binary Accuracy** — correct legal/illegal classification
- **Precision / Recall / F1** — standard classification metrics
- **True Positive Rate (Sensitivity)** — fraction of illegal plans flagged
- **True Negative Rate (Specificity)** — fraction of legal plans correctly cleared
- **Mutation Detection Rate** — fraction of individual injected violations found
- **False Positive Rate** — how often the LLM flags a legal plan as illegal
- **Breakdown by difficulty** — detection rate across subtle/medium/obvious tiers
- **Breakdown by category** — which NBC rule types are hardest for LLMs

## Scoring Methodology

### Standard mode
Each LLM response is scored against deterministic ground truth on:
- **Compliance Accuracy** (50%) — did the LLM correctly identify pass/fail?
- **Value Accuracy** (30%) — how close is the reported measurement?
- **Threshold Accuracy** (20%) — did the LLM cite the correct NBC threshold?

Additional metrics: detection rate, parse success rate, hallucination rate.

### Violation-detection mode
Binary classification (legal vs. illegal) plus per-violation granular detection, with confusion matrix, F1, and difficulty/category breakdowns.

## Output

Results are saved to `results/<run_tag>/`:

**Standard mode:**
- `results.json`, `ground_truth.json`, `plans.json`
- `report.txt`, `aggregate_metrics.csv`, `per_category_metrics.csv`
- `comparison_chart.png`, `category_heatmap.png`

**Violation-detection mode:**
- `results.json`, `ground_truth.json`, `dataset_manifest.json`
- `violation_detection_report.txt`, `violation_detection_metrics.csv`
- `violation_detection_chart.png`, `difficulty_comparison.png`

## Configuration

Edit `nbc_benchmark/config.py` to:
- Change model versions (e.g. `gpt-4o-mini`, `claude-haiku-4-5-20251001`)
- Adjust sample size, random seed, rate limits
- Add/remove NBC check categories
- Tune scoring weights
- Configure mutation parameters (illegal ratio, difficulty, violation count range)

## Dataset

Uses **ResPlan** (Abouagour & Garyfallidis, 2025) — 17,000 residential floor plans with vector geometries and graph structures. Each plan contains rooms (living, bedroom, bathroom, kitchen, balcony), openings (doors, windows), walls, stairs, and plot boundaries.

## Generation Mode (new)

Beyond evaluation, the repo now includes a **generation pipeline** that asks LLMs to *produce* NBC-compliant floor plans as structured JSON, then verifies each with the existing compliance engine — the verifier becomes the reward signal.

```
nbc_benchmark/generation/
├── specs.py         # Generation inputs (plot size, unit type, required rooms)
├── prompts.py       # Six prompt templates (zero_shot, rule_grounded, few_shot,
│                    #   chain_of_thought, code_gen, rooms_only)
├── parser.py        # Robust JSON + chain-of-thought + sandboxed code-gen extractor
├── generator.py     # FloorPlanGenerator: spec → LLM → parsed plan (+ optional two-stage)
├── validator.py     # Schema fidelity + NBC compliance + raw vs. derived scoring
├── deterministic.py # Derive ventilation ratios / coverage / FAR from components
├── two_stage.py     # Deterministic fill for rooms-only LLM outputs (stage 2)
├── preflight.py     # Ollama reachability / model presence / warmup checks
├── feedback.py      # Iterative correction loop (verifier-in-the-loop)
└── pipeline.py      # Batch orchestration + aggregate metrics

run_generation.py    # CLI (mirrors run_benchmark.py)
test_generation_smoketest.py  # End-to-end smoke test (14 tests, no API calls)
```

### Quick start (generation)

```bash
# Zero-shot, Claude, 10 specs
python run_generation.py --llms claude --sample 10 --tag gen_zs_claude

# Rule-grounded across three frontier models, 40 specs
python run_generation.py --llms gpt4o claude gemini \
    --style rule_grounded --sample 40 --tag gen_rg_v1

# Few-shot (one compliant exemplar plan injected into the prompt)
python run_generation.py --llms claude --style few_shot \
    --sample 40 --tag gen_fs_v1

# Chain-of-thought (## Reasoning block, then ## JSON: block)
python run_generation.py --llms claude --style chain_of_thought \
    --sample 40 --tag gen_cot_v1

# Code-gen style: LLM emits a Python function → sandboxed exec → plan dict
python run_generation.py --llms gpt4o --style code_gen --sample 10 --tag gen_code

# Verifier-in-the-loop: up to 5 correction rounds
python run_generation.py --llms claude --iterative --max-rounds 5 \
    --sample 20 --tag gen_iter_v1

# Best-of-N: sample 5 plans per spec, keep the one with the highest compliance
python run_generation.py --llms claude --best-of 5 --sample 20 --tag gen_bo5

# Two-stage: LLM emits rooms only, code deterministically fills the rest
python run_generation.py --llms claude --two-stage --sample 20 --tag gen_2stage

# Report raw vs. derived compliance (isolates arithmetic error from design error)
python run_generation.py --llms claude --derive-fields --sample 20 --tag gen_derive

# Local Ollama model (preflight pings Ollama, confirms the model is present,
# warms it up, and auto-serializes requests)
python run_generation.py --llms llama3.1 --sample 5 --tag gen_llama_test

# Skip preflight (useful if you don't have a local Ollama server)
python run_generation.py --llms claude --no-preflight --sample 5 --tag gen_nop

# Smoke-test the pipeline (no API calls, 14 tests with stub LLM)
python test_generation_smoketest.py
```

### Generation outputs

Each run writes `results/<tag>/`:
- `generation_results.json` — full records: spec, raw LLM response, parsed plan, schema check, per-rule NBC results
- `generation_metrics.csv` — one row per model: parse rate, schema rate, avg compliance, fully-compliant rate
- `generation_report.txt` — human-readable summary with per-category breakdown and (iterative) learning curve
- `iterative_rounds.json` — (iterative mode only) round-by-round compliance, fix rate, regression rate

### Prompt styles

| Style | Input given to LLM | Why it matters |
|---|---|---|
| `zero_shot` | Task description + target JSON schema | Baseline: what do models know without guidance? |
| `rule_grounded` | Above + explicit NBC 2016 thresholds + warnings on the stubborn failure modes (coverage, bathroom windows, ventilation ratio, min width) | Does telling the model the rules (and which rules models tend to break) help? |
| `few_shot` | Above + one fully-compliant exemplar plan close to the target unit type | Do models do better when shown what "right" looks like? |
| `chain_of_thought` | Above + `## Reasoning` then `## JSON:` two-section output | Does explicit stepwise reasoning catch numeric mistakes before emission? |
| `code_gen` | Above + "write a Python function that returns the plan" | Does code-mode reasoning improve numeric compliance? |
| `rooms_only` | Minimal prompt asking for just the rooms list | Stage-1 input for the two-stage generation experiment — non-room fields are then filled deterministically. |

### Experiment knobs (orthogonal to prompt style)

| Flag | What it does | Why it matters for the paper |
|---|---|---|
| `--iterative --max-rounds N` | Verifier-in-the-loop correction | Measures fix-rate / regression-rate / convergence |
| `--best-of N` | Sample N plans per spec, keep the one with the highest compliance | Shows the ceiling if you're willing to pay N× inference |
| `--two-stage` | LLM emits rooms only; code fills ventilation / egress / coverage / openings | Isolates the *design* decision (room sizes) from arithmetic execution |
| `--derive-fields` | Score plans twice: once as-written, once with ratios recomputed from components | Separates LLM design error from LLM arithmetic error |
| `--no-preflight` | Skip the Ollama server/model/warmup check | Use when you don't have a local Ollama server |

### Metrics produced

Single-shot: parse success, schema fidelity, per-category compliance, aggregate compliance rate, fully-compliant rate.

With `--derive-fields`: adds `avg_derived_compliance_rate`, `derived_fully_compliant_rate`, and `avg_arithmetic_lift` (percentage points gained purely by fixing the model's arithmetic).

With `--best-of N`: adds per-candidate compliance distribution and the index of the winning sample.

With `--two-stage`: adds `stage2_filled` (which keys the deterministic filler owned).

Iterative (adds): fix rate (violations fixed round N→N+1), regression rate (rules that passed N but fail N+1), rounds-to-convergence, per-round compliance curve.

## License

Benchmark code: MIT. ResPlan dataset has its own license — see the [ResPlan repository](https://github.com/m-agour/ResPlan).
