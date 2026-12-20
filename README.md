# NBC FloorGen Benchmark

Can LLMs spot building-rule violations in a floor plan?

This benchmark takes real residential floor plans, breaks some of them on purpose, and measures how well LLMs find the problems. The rules are based on India's National Building Code (NBC 2016), plus a few common design rules.

## How it works

1. **Start with real plans** from the [ResPlan dataset](https://arxiv.org/abs/2508.14006).
2. **Inject violations** into half of them, such as a bedroom that is too small or a door that is too narrow.
3. **Create the answer key** with a rule engine written in Python (no AI involved).
4. **Ask the LLM** to check each plan. It gets the rules and the plan's measurements as text.
5. **Score the answers** against the answer key.

Three ways of prompting are compared:

| Strategy | What the model gets |
|---|---|
| Baseline | One prompt with all the rules |
| Decomposed | One prompt per rule category |
| Few-shot decomposed | One prompt per category, with worked examples |

## Results

Each run uses 300 plans: 150 clean and 150 with violations. There are 16 runs, or 4,800 plan evaluations.

**Accuracy: did the model correctly say whether the plan has a violation?**

| Model | Baseline | Decomposed | Few-shot decomposed |
|---|---|---|---|
| DeepSeek-R1 | **97.7%** | **93.3%** | **94.0%** |
| Gemma-4-26B | 63.0% | 85.7% | 87.7% |
| Claude Haiku 4.5 | 59.3% | 86.0% | 84.0% |
| Llama-3.3-70B | 54.7% | 59.0% | 63.3% |

**False alarms: how many clean plans were wrongly flagged? (lower is better)**

| Model | Baseline | Decomposed | Few-shot decomposed |
|---|---|---|---|
| DeepSeek-R1 | **4.7%** | **13.3%** | **12.0%** |
| Gemma-4-26B | 73.3% | 28.7% | 24.7% |
| Claude Haiku 4.5 | 81.3% | 28.0% | 32.0% |
| Llama-3.3-70B | 90.0% | 82.0% | 73.3% |

### What we learned

- **Models differ a lot.** With the same prompt and plans, accuracy ranges from 55% to 98%.
- **Splitting the task helps some models.** Claude Haiku 4.5 and Gemma-4-26B both gain more than 20 points. Claude's gain repeats on three samples of plans (59% to 85% on average).
- **False alarms are the main problem.** Models flag almost every bad plan, but they also flag many clean ones.

Confidence intervals, significance tests and scores for each rule group are in [`results/v1_rescored/`](results/v1_rescored/).

## Rules checked

| Group | Rules |
|---|---|
| Based on NBC 2016 | Room area and width, at least one habitable room, bathroom windows, front door and its width, stair width |
| Interior doors | Width of at least 0.9 m (NBC requires this only in some housing) |
| Design rules | Room aspect ratio, balcony depth, footprint consistency |

Window-to-floor ratio, ground coverage and floor area ratio are also in the prompts but are not scored, because the dataset lacks the information to check them properly.

## Limitations

- Models read measurements as text, not drawings.
- "Clean" means no scored rule is broken. It does not mean the plan fully complies with NBC 2016.
- Some NBC checks are approximations, such as bathroom window size.
- Only Claude Haiku 4.5 was tested on more than one sample, and only for baseline and decomposed.

## Run it yourself

Download ResPlan from the [ResPlan repository](https://github.com/m-agour/ResPlan) and get an [OpenRouter](https://openrouter.ai) API key.

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY="your-key"    # PowerShell: $env:OPENROUTER_API_KEY="your-key"

# 1. Build a 300-plan dataset
python scripts/generate_dataset.py --pkl /path/to/ResPlan.pkl --seed 42 --n-legal 1200 --n-subtle 200 --n-medium 200 --n-obvious 200 --output datasets/pool.json
python scripts/build_balanced_600.py datasets/pool.json --seed 42 --output datasets/local_600_balanced_seed42.json
python scripts/split_dataset.py --dataset-dir datasets --seeds 42

# 2. Run a model on it
python run_paper_benchmark.py --dataset datasets/local_300a_balanced_seed42.json --llms or_deepseek_r1 --strategy baseline --tag my_run
```

Strategies: `baseline`, `decomposed`, `fewshot_decomposed`. Models are set in `nbc_benchmark/config.py`.

Run the scorer tests with `pip install pytest` and then `python -m pytest tests`.

## Project layout

```
nbc_benchmark/
  data/          Load plans and inject violations
  nbc_rules/     Rule engine (the answer key)
  prompts/       Prompts for each strategy
  llm_clients/   Model APIs
  evaluation/    Scoring and reports
  generation/    Experimental: LLMs design plans instead of checking them
scripts/         Build datasets and re-score saved runs
results/         Scores, reports and charts for the 16 runs
tests/           Scorer tests
run_paper_benchmark.py   Run the benchmark
run_generation.py        Run the experimental generation mode
```

## Data license

ResPlan has its own license; see the [ResPlan repository](https://github.com/m-agour/ResPlan). The raw plans and model responses are not included here.
