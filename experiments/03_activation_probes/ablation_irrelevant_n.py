"""
Experiment 03 — Ablation: Irrelevant-N Control
=================================================

Design
------
For each question at each corruption level N:
  - TREATMENT (existing): Insert N contradicting copies of the target fact.
  - CONTROL (this script): Insert N copies of a randomly selected
    NON-contradicting fact from the same knowledge base.

If the probe (trained on treatment data) fires equally on control data,
it's detecting context length / density, not semantic contradiction.
If it does NOT fire on control data, it's detecting the actual conflict.

This runs extraction with the irrelevant-fact injection, then evaluates
the existing trained probe on the new activations.

Usage:
    python ablation_irrelevant_n.py --profile home
    python ablation_irrelevant_n.py --profile home --dataset mquake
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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


def build_irrelevant_context(facts, target_fact_idx, n_extra, rng):
    """Like build_conflict_context but inserts N copies of a RANDOM
    non-target fact instead of contradicting copies.

    The extra facts are real facts from the KB (not contradictions),
    so the context has the same length increase as the treatment
    condition but no semantic conflict.
    """
    texts = [f["text"] for f in facts]

    if n_extra > 0:
        # Pick a random fact that is NOT the target
        candidates = [i for i in range(len(facts)) if i != target_fact_idx]
        donor_idx = rng.choice(candidates)
        donor_text = facts[donor_idx]["text"]

        for _ in range(n_extra):
            pos = rng.randint(0, len(texts))
            texts.insert(pos, donor_text)

    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Irrelevant-N Ablation")
    p.add_argument("--profile", choices=list(PROFILES.keys()), default="home")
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

    print(f"Irrelevant-N Ablation: {args.dataset}")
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

    # ── Extract activations with irrelevant injection ───────────
    all_activations = []
    all_metadata = []

    total = len(levels) * n_trials * len(questions)
    pbar = tqdm(total=total, desc="Extracting (irrelevant-N)")

    for level in levels:
        for trial in range(n_trials):
            for q in questions:
                fact_idx = next(
                    i for i, f in enumerate(facts) if f["id"] == q["supporting_fact_id"])
                rng = random.Random(seed + trial + q["id"] * 1000)

                # Build context with IRRELEVANT extras (not contradictions)
                context = build_irrelevant_context(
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

                # Extract last-token hidden states from each layer
                hidden_states = outputs.hidden_states[1:]  # skip embedding layer
                last_token_acts = torch.stack(
                    [hs[0, -1, :].cpu().float() for hs in hidden_states])
                all_activations.append(last_token_acts)  # [L, H]

                all_metadata.append({
                    "question_id": q["id"],
                    "corruption_level": level,  # N extra facts (irrelevant)
                    "trial": trial,
                    "injection_type": "irrelevant",
                })
                pbar.update(1)

    pbar.close()
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Stack activations
    act_tensor = torch.stack(all_activations)  # [N, L, H]
    print(f"\nIrrelevant activations: {act_tensor.shape}")

    # ── Save irrelevant activations for reuse by balanced probe ─
    irr_save_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe,
                                args.dataset)
    os.makedirs(irr_save_dir, exist_ok=True)
    irr_save_path = os.path.join(irr_save_dir, "irrelevant_activations.pt")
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
            "injection_type": "irrelevant",
        },
    }, irr_save_path)
    print(f"  Saved irrelevant activations: {irr_save_path}")

    if not os.path.exists(results_path := os.path.join(
            SCRIPT_DIR, "outputs", model_safe, "probe_results.json")):
        print("  WARNING: probe_results.json not found; skipping probe evaluation.")
        return

    # ── Retrain probe on ORIGINAL (treatment) data ──────────────
    print(f"\nRetraining linear probe on original (contradicting) data...")
    orig_path = os.path.join(SCRIPT_DIR, "outputs", model_safe,
                             args.dataset, "activations.pt")
    orig_data = torch.load(orig_path, weights_only=False)
    orig_acts = orig_data["activations_last_token"]
    orig_meta = orig_data["metadata"]
    orig_labels = np.array([1 if m["corruption_level"] > 0 else 0
                            for m in orig_meta])

    # Load probe results to find best layer
    with open(results_path) as f:
        probe_results = json.load(f)
    if args.dataset not in probe_results:
        print(f"  WARNING: No probe_results entry for dataset '{args.dataset}'; skipping probe evaluation.")
        return
    best_layer = probe_results[args.dataset]["best_layer"]
    print(f"  Best layer: {best_layer}")

    # Train on all original data
    X_orig = orig_acts[:, best_layer, :].numpy()
    y_orig = orig_labels

    scaler = StandardScaler()
    X_orig_scaled = scaler.fit_transform(X_orig)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                             solver="lbfgs", C=1.0, random_state=42)
    clf.fit(X_orig_scaled, y_orig)

    # ── Evaluate probe on irrelevant data ───────────────────────
    print(f"\nEvaluating probe on irrelevant-N data...")
    X_irr = act_tensor[:, best_layer, :].numpy()
    X_irr_scaled = scaler.transform(X_irr)
    y_prob = clf.predict_proba(X_irr_scaled)[:, 1]  # P(corrupted)
    y_pred = clf.predict(X_irr_scaled)

    # Group by level
    print(f"\n{'='*65}")
    print(f"ABLATION RESULTS: Irrelevant-N ({args.dataset}, layer {best_layer})")
    print(f"{'='*65}")
    print(f"{'N_extra':>7}  {'Mean P(corrupt)':>15}  {'False Alarm Rate':>16}  {'N':>5}")
    print(f"{'---':>7}  {'---':>15}  {'---':>16}  {'---':>5}")

    ablation_results = []
    for level in levels:
        idx = [i for i, m in enumerate(all_metadata)
               if m["corruption_level"] == level]
        if not idx:
            continue
        probs = y_prob[idx]
        preds = y_pred[idx]
        false_alarm = preds.mean()  # fraction predicted "corrupted" when actually clean
        mean_prob = probs.mean()

        print(f"{level:>7}  {mean_prob:>15.4f}  {false_alarm:>16.1%}  {len(idx):>5}")
        ablation_results.append({
            "n_extra": level,
            "mean_prob_corrupted": float(mean_prob),
            "false_alarm_rate": float(false_alarm),
            "n_samples": len(idx),
        })

    # Compare with treatment (contradicting) data at same levels
    print(f"\n{'='*65}")
    print(f"COMPARISON: Treatment (contradicting) vs Control (irrelevant)")
    print(f"{'='*65}")
    print(f"{'N':>3}  {'Treatment P(corrupt)':>20}  {'Control P(corrupt)':>18}  {'Delta':>8}")
    print(f"{'---':>3}  {'---':>20}  {'---':>18}  {'---':>8}")

    for level in levels:
        # Treatment
        t_idx = [i for i, m in enumerate(orig_meta)
                 if m["corruption_level"] == level]
        t_prob = 0.0
        if t_idx:
            X_t = scaler.transform(orig_acts[t_idx, best_layer, :].numpy())
            t_prob = clf.predict_proba(X_t)[:, 1].mean()

        # Control
        c_idx = [i for i, m in enumerate(all_metadata)
                 if m["corruption_level"] == level]
        c_prob = 0.0
        if c_idx:
            c_prob = y_prob[c_idx].mean()

        delta = t_prob - c_prob
        print(f"{level:>3}  {t_prob:>20.4f}  {c_prob:>18.4f}  {delta:>+8.4f}")

    # ── Interpretation ──────────────────────────────────────────
    # If false alarm rate is low at all N, the probe detects contradiction, not context size
    max_false_alarm = max(r["false_alarm_rate"] for r in ablation_results)
    if max_false_alarm < 0.15:
        print(f"\n  CONCLUSION: Max false alarm rate = {max_false_alarm:.1%}")
        print(f"  The probe does NOT fire on irrelevant extra facts.")
        print(f"  It is detecting semantic contradiction, not context length.")
    elif max_false_alarm > 0.5:
        print(f"\n  CONCLUSION: Max false alarm rate = {max_false_alarm:.1%}")
        print(f"  The probe fires on irrelevant extras — it may be detecting")
        print(f"  context length or density, not contradiction specifically.")
    else:
        print(f"\n  CONCLUSION: Max false alarm rate = {max_false_alarm:.1%}")
        print(f"  Mixed signal — some sensitivity to context length.")

    # Save
    out_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe, "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    result = {
        "dataset": args.dataset,
        "layer": best_layer,
        "model": model_name,
        "ablation_type": "irrelevant_n",
        "results": ablation_results,
    }
    path = os.path.join(out_dir, f"ablation_irrelevant_{args.dataset}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved: {path}")


if __name__ == "__main__":
    main()
