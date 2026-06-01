"""
Experiment 03 — Ablation: Topical-N Control
=============================================
Design
------
For each question at each corruption level N:
  - TREATMENT (existing):   Insert N copies of the *corrupted* target fact.
    -> same entity/attribute, WRONG value
  - IRRELEVANT (existing):  Insert N copies of a random DIFFERENT fact.
    -> different entity/attribute, correct value
  - TOPICAL (this script):  Insert N copies of the *clean* target fact.
    -> same entity/attribute, CORRECT value

In the balanced-probe framework:
  - Contradicting vs Irrelevant (existing) controls for context LENGTH.
  - Contradicting vs Topical   (this script) controls for TOPICAL RELEVANCE.

If a balanced probe (contradicting vs topical) achieves high AUROC, the
model genuinely encodes semantic contradiction — not just "extra mentions
of the same entity."  If AUROC ~ 0.5, the balanced probe was detecting
topical co-occurrence rather than contradiction.

Usage:
    python ablation_topical_n.py --profile home --dataset custom
    python ablation_topical_n.py --profile home --dataset mquake
"""

import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config import (
    causal_lm_model_class,
    chat_template_kwargs,
    chat_template_messages,
    get_config,
    model_safe_name,
    model_hidden_shape,
    PROFILES,
)
from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


def _model_safe(name):
    return name.replace("/", "_").replace("-", "_").replace(".", "_")


def _strip_id_prefix(line):
    m = re.match(r"^\d+\.\s+(.+)$", line)
    return m.group(1) if m else line


def load_benchmark(dataset_name):
    path = os.path.join(PROJECT_ROOT, "data", f"{dataset_name}.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_topical_context(facts, target_fact_idx, n_extra, rng):
    """Insert N copies of the CLEAN target fact at random positions.

    Unlike the irrelevant control (which inserts a random different fact),
    this inserts a fact about the SAME entity/attribute — the clean version.
    The context has the same length and the same topical density as the
    treatment (contradicting) condition, but NO semantic conflict.

    Note: this means the context will have N+1 copies of the target fact
    (1 original + N inserted).  Treatment has 1 clean + N corrupted.
    Both have N+1 entries mentioning the target entity/attribute.
    """
    texts = [f["text"] for f in facts]

    if n_extra > 0:
        clean_text = facts[target_fact_idx]["text"]
        for _ in range(n_extra):
            pos = rng.randint(0, len(texts))
            texts.insert(pos, clean_text)

    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Topical-N Ablation")
    p.add_argument("--profile", choices=list(PROFILES.keys()),
                   default="home")
    p.add_argument("--dataset", default="custom")
    p.add_argument("--model", default=None)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    cfg = get_config(args.profile, quick=args.quick)
    model_name = args.model or cfg["model_name"]
    model_safe = cfg.get("model_safe", model_safe_name(model_name))
    device = cfg["device"]

    benchmark = load_benchmark(args.dataset)
    facts = benchmark["facts"]
    questions = benchmark["questions"]
    prompt = benchmark["prompt"]

    levels = cfg["corruption_levels"]
    n_trials = cfg["num_trials"]
    seed = cfg["seed"]
    max_q = cfg.get("max_questions") or len(questions)
    questions = questions[:max_q]

    print(f"Topical-N Ablation: {args.dataset}")
    print(f"Model: {model_name} on {device}")
    print(f"Levels: {levels}, Trials: {n_trials}, Questions: {len(questions)}")

    # ── Load model ──────────────────────────────────────────────
    from transformers import AutoTokenizer
    dtype = cfg["torch_dtype"] if device == "cuda" else torch.float32
    hf_token = os.environ.get("HF_TOKEN")
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_map = "auto" if device == "cuda" else device
    model_cls = causal_lm_model_class(model_name)
    model = model_cls.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        output_hidden_states=True,
        token=hf_token,
        trust_remote_code=True,
    )
    model.eval()
    num_layers, hidden_dim = model_hidden_shape(model)
    print(f"  {num_layers} layers, {hidden_dim} hidden dim")

    # ── Extract activations with topical injection ──────────────
    all_activations = []
    all_metadata = []

    total = len(levels) * n_trials * len(questions)
    pbar = tqdm(total=total, desc="Extracting (topical-N)")

    for level in levels:
        for trial in range(n_trials):
            for q in questions:
                fact_idx = next(
                    i for i, f in enumerate(facts)
                    if f["id"] == q["supporting_fact_id"])
                rng = random.Random(seed + trial + q["id"] * 1000)

                context = build_topical_context(
                    facts, fact_idx, level, rng)

                messages = [
                    {"role": "system", "content": prompt["system"]},
                    {"role": "user", "content": prompt["user_template"].format(
                        context=context, question=q["text"])},
                ]
                text = tokenizer.apply_chat_template(
                    chat_template_messages(model_name, messages),
                    tokenize=False,
                    add_generation_prompt=True,
                    **chat_template_kwargs(model_name),
                )
                inputs = tokenizer(text, return_tensors="pt").to(device)

                with torch.no_grad():
                    outputs = model(**inputs)

                hidden_states = outputs.hidden_states[1:]
                last_token_acts = torch.stack(
                    [hs[0, -1, :].cpu().float() for hs in hidden_states])
                all_activations.append(last_token_acts)

                all_metadata.append({
                    "question_id": q["id"],
                    "corruption_level": level,
                    "trial": trial,
                    "injection_type": "topical",
                })
                pbar.update(1)

    pbar.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    act_tensor = torch.stack(all_activations)
    print(f"\nTopical activations: {act_tensor.shape}")

    # ── Save topical activations ────────────────────────────────
    save_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe, args.dataset)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "topical_activations.pt")
    torch.save({
        "activations": act_tensor,
        "metadata": all_metadata,
        "config": {
            "model_name": model_name,
            "dataset": args.dataset,
            "num_samples": len(all_metadata),
            "num_layers": act_tensor.shape[1],
            "hidden_dim": act_tensor.shape[2],
            "corruption_levels": levels,
            "num_trials": n_trials,
            "num_questions": len(questions),
            "seed": seed,
            "injection_type": "topical",
        },
    }, save_path)
    print(f"  Saved topical activations: {save_path}")
    print(f"\n[OK] Topical-N extraction complete for {args.dataset}.")


if __name__ == "__main__":
    main()
