#!/usr/bin/env bash
# =============================================================================
# example_run.sh  —  Minimal reference for running each experiment
#
# Run from the repository root:
#   bash example_run.sh
#
# All scripts write their outputs under experiments/<exp>/outputs/.
# A GPU node is required for Experiments 1–2 with --provider transformers
# and for all of Experiment 3.
# =============================================================================

set -euo pipefail
cd "$(dirname "$0")"                          # always run from repo root

# ---------------------------------------------------------------------------
# Experiment 1 — Corruption threshold  (experiments/01_corruption_threshold/)
#
# Sweeps N contradicting entries (--levels) across a model + dataset pair.
# Output: experiments/01_corruption_threshold/outputs/<model>_<dataset>_*.json
# ---------------------------------------------------------------------------

python experiments/01_corruption_threshold/run.py \
    --dataset   custom   \     # custom | mquake | abc | popqa
    --model     Qwen/Qwen2.5-3B-Instruct \
    --provider  transformers \  # transformers (local GPU) | openai | groq
    --levels    "0,1,2,3,5,7,10,15,20" \
    --trials    5        \     # independent trials per level
    --seed      999

# Diverse-corruption variant (same interface, splits N across k wrong answers):
python experiments/01_corruption_threshold/run_diverse.py \
    --dataset   custom   \
    --model     Qwen/Qwen2.5-3B-Instruct \
    --provider  transformers \
    --levels    "0,1,2,3,5,7,10,15,20" \
    --k-variants 3       \     # number of distinct wrong answers
    --trials    3        \
    --seed      999


# ---------------------------------------------------------------------------
# Experiment 2 — Compounding  (experiments/02_compounding/)
#
# Runs multi-turn write-back: how many corrupted turns before the model
# starts asserting the wrong answer unprompted.
# Output: experiments/02_compounding/outputs/<model>_<dataset>_*.json
# ---------------------------------------------------------------------------

python experiments/02_compounding/run.py \
    --dataset       custom   \
    --model         Qwen/Qwen2.5-3B-Instruct \
    --provider      transformers \
    --turns         20       \   # max conversation turns
    --init-levels   "3,5,8" \   # starting corruption levels to test
    --trials        3        \
    --seed          999


# ---------------------------------------------------------------------------
# Experiment 3 — Activation probes  (experiments/03_activation_probes/)
#
# Step 1: extract hidden-state activations at each layer
# Step 2a: train standard probes (one per layer)
# Step 2b: train balanced/topical-control probes
# Step 3: cross-model and same-family transfer evaluation
#
# --profile selects a predefined model+dataset combination from config.py.
# Pass --model and --dataset explicitly to override.
# ---------------------------------------------------------------------------

# Step 1 — Extract activations (GPU required, writes activations.pt)
python experiments/03_activation_probes/extract_activations.py \
    --model   Qwen/Qwen2.5-3B-Instruct \
    --dataset custom

# Step 2a — Train probes
python experiments/03_activation_probes/train_probes.py \
    --model   Qwen/Qwen2.5-3B-Instruct \
    --dataset custom \
    --output-name probe_results.json

# Step 2b — Train balanced probes (uses irrelevant + topical controls)
#   Requires ablation activations to exist first:
python experiments/03_activation_probes/ablation_irrelevant_n.py \
    --model   Qwen/Qwen2.5-3B-Instruct \
    --dataset custom

python experiments/03_activation_probes/ablation_topical_n.py \
    --model   Qwen/Qwen2.5-3B-Instruct \
    --dataset custom

python experiments/03_activation_probes/train_balanced_probe.py \
    --model   Qwen/Qwen2.5-3B-Instruct \
    --dataset custom \
    --control topical

# Step 3 — Cross-model transfer (all source→target pairs defined in the script)
python experiments/03_activation_probes/cross_model_transfer.py \
    --dataset custom \
    --control topical

# Same-family transfer (pairs: qwen14_qwen32 | llama70_llama33)
python experiments/03_activation_probes/same_family_transfer.py \
    --pair    qwen14_qwen32 \
    --dataset custom \
    --control topical
