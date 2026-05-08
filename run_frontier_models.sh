#!/bin/bash

#===============================================================================
# Frontier Model Batch Runner
#
# Runs generation benchmarks on frontier models via OpenRouter API
#
# SETUP:
#   1. Export your OpenRouter API key:
#      export OPENROUTER_API_KEY="sk-or-v1-..."
#
#   2. Make script executable:
#      chmod +x run_frontier_models.sh
#
#   3. Run one of the commands below
#
# Models:
#   - or_deepseek_r1      Deepseek R1 (reasoning-focused, ~671B tokens)
#   - or_gpt5             OpenAI GPT-5 (new frontier model)
#   - or_claude_haiku     Claude Haiku 4.5 (cost-efficient)
#   - or_llama_70b        Meta Llama 3.3 70B (high capacity)
#
#===============================================================================

set -e  # Exit on any error

# Default values
SEED=42
SAMPLE=20
STYLE="zero_shot"
DERIVE_FLAGS="--two-stage --derive-fields"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print section headers
print_header() {
    echo -e "${BLUE}===============================================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}===============================================================================${NC}"
}

# Function to run a single model
run_model() {
    local model=$1
    local tag=$2

    echo -e "${GREEN}Starting run: $tag${NC}"
    echo "Model: $model"
    echo "Command:"
    echo "python run_generation.py --llms $model --style $STYLE $DERIVE_FLAGS --sample $SAMPLE --seed $SEED --tag $tag"
    echo ""

    python run_generation.py \
        --llms "$model" \
        --style "$STYLE" \
        $DERIVE_FLAGS \
        --sample $SAMPLE \
        --seed $SEED \
        --tag "$tag"

    echo -e "${GREEN}✓ Completed: $tag${NC}"
    echo ""
}

# ============================================================================
# COMMAND 1: Run Deepseek-R1 Only
# ============================================================================
if [ "$1" = "deepseek" ]; then
    print_header "DEEPSEEK-R1 Generation Run"
    run_model "or_deepseek_r1" "final_deepseek_r1_T0_v1"
    exit 0
fi

# ============================================================================
# COMMAND 2: Run GPT-5 Only
# ============================================================================
if [ "$1" = "gpt5" ]; then
    print_header "GPT-5 Generation Run"
    run_model "or_gpt5" "final_gpt5_T0_v1"
    exit 0
fi

# ============================================================================
# COMMAND 3: Run Claude Haiku Only
# ============================================================================
if [ "$1" = "haiku" ]; then
    print_header "CLAUDE HAIKU 4.5 Generation Run"
    run_model "or_claude_haiku" "final_claude_haiku_T0_v1"
    exit 0
fi

# ============================================================================
# COMMAND 4: Run Llama 70B Only
# ============================================================================
if [ "$1" = "llama70b" ]; then
    print_header "LLAMA 70B Generation Run"
    run_model "or_llama_70b" "final_llama_70b_T0_v1"
    exit 0
fi

# ============================================================================
# COMMAND 5: Run All Four Models Sequentially
# ============================================================================
if [ "$1" = "all" ] || [ "$1" = "" ]; then
    print_header "RUNNING ALL FRONTIER MODELS SEQUENTIALLY"
    echo -e "${YELLOW}This will run 4 benchmarks, one after another.${NC}"
    echo "Total estimated time: ~30-60 minutes depending on API latency"
    echo ""

    # Run each model
    run_model "or_deepseek_r1" "final_deepseek_r1_T0_v1"
    run_model "or_gpt5" "final_gpt5_T0_v1"
    run_model "or_claude_haiku" "final_claude_haiku_T0_v1"
    run_model "or_llama_70b" "final_llama_70b_T0_v1"

    print_header "ALL RUNS COMPLETE"
    echo -e "${GREEN}Check results in:${NC}"
    echo "  - results/final_deepseek_r1_T0_v1/"
    echo "  - results/final_gpt5_T0_v1/"
    echo "  - results/final_claude_haiku_T0_v1/"
    echo "  - results/final_llama_70b_T0_v1/"
    exit 0
fi

# ============================================================================
# COMMAND 6: Run Parallel (Requires GNU Parallel)
# ============================================================================
if [ "$1" = "parallel" ]; then
    print_header "RUNNING ALL MODELS IN PARALLEL"

    if ! command -v parallel &> /dev/null; then
        echo -e "${YELLOW}GNU Parallel not installed. Install with: sudo apt-get install parallel${NC}"
        echo "Falling back to sequential mode..."
        "$0" all
        exit 0
    fi

    echo "Starting 4 parallel runs..."
    parallel -j 4 \
        'python run_generation.py --llms {} --style zero_shot --two-stage --derive-fields --sample 20 --seed 42 --tag final_{/.}_T0_v1' \
        ::: or_deepseek_r1 or_gpt5 or_claude_haiku or_llama_70b

    print_header "ALL PARALLEL RUNS COMPLETE"
    exit 0
fi

# ============================================================================
# COMMAND 7: Comparison Run (2s vs Baseline on Frontier Models)
# ============================================================================
if [ "$1" = "compare" ]; then
    print_header "COMPARISON: Two-Stage vs Baseline on Frontier Models"
    echo "Will run both --two-stage and baseline (no --two-stage) on GPT-5 and Claude Haiku"
    echo ""

    echo -e "${GREEN}GPT-5 with Two-Stage...${NC}"
    python run_generation.py \
        --llms or_gpt5 \
        --style zero_shot \
        --two-stage --derive-fields \
        --sample 20 \
        --seed 42 \
        --tag final_gpt5_2s_compare_T0_v1

    echo -e "${GREEN}GPT-5 Baseline (Rule-Grounded)...${NC}"
    python run_generation.py \
        --llms or_gpt5 \
        --style rule_grounded \
        --derive-fields \
        --sample 20 \
        --seed 42 \
        --tag final_gpt5_baseline_compare_T0_v1

    echo -e "${GREEN}Claude Haiku with Two-Stage...${NC}"
    python run_generation.py \
        --llms or_claude_haiku \
        --style zero_shot \
        --two-stage --derive-fields \
        --sample 20 \
        --seed 42 \
        --tag final_haiku_2s_compare_T0_v1

    echo -e "${GREEN}Claude Haiku Baseline (Rule-Grounded)...${NC}"
    python run_generation.py \
        --llms or_claude_haiku \
        --style rule_grounded \
        --derive-fields \
        --sample 20 \
        --seed 42 \
        --tag final_haiku_baseline_compare_T0_v1

    print_header "COMPARISON RUNS COMPLETE"
    exit 0
fi

# ============================================================================
# USAGE
# ============================================================================
print_header "FRONTIER MODEL BATCH RUNNER"
cat << 'EOF'

SETUP REQUIRED:
  export OPENROUTER_API_KEY="sk-or-v1-YOUR_KEY_HERE"

USAGE:
  ./run_frontier_models.sh [COMMAND]

COMMANDS:

  deepseek        Run Deepseek-R1 only (~ 10 min)
  gpt5            Run GPT-5 only (~ 10 min)
  haiku           Run Claude Haiku 4.5 only (~ 5 min)
  llama70b        Run Llama 70B only (~ 10 min)

  all             Run all four models sequentially (default) (~40 min)
  parallel        Run all four models in parallel [requires GNU Parallel] (~15 min)

  compare         Comparison run: 2s vs baseline on GPT-5 + Haiku (~30 min)

  help            Show this message

EXAMPLES:

  # Run just Deepseek-R1
  ./run_frontier_models.sh deepseek

  # Run all four sequentially
  ./run_frontier_models.sh all

  # Run all four in parallel (faster, if parallel is installed)
  ./run_frontier_models.sh parallel

  # Run comparison: two-stage vs baseline
  ./run_frontier_models.sh compare

SETTINGS:
  Sample size: 20
  Seed: 42
  Style: zero_shot
  Mode: two-stage with field derivation

OUTPUT:
  Results saved to: results/final_[model]_T0_v1/

MONITORING:
  Check live progress:
    tail -f results/final_[model]_T0_v1/generation_report.txt

  Compare metrics:
    cat results/final_*/generation_metrics.csv

EOF

exit 1
