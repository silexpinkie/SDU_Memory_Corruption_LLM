"""
Experiment 03 — Step 1: Extract Activations from Open-Weight Models
====================================================================

What it does
------------
For each (dataset × question × corruption_level × trial):
  1. Build the conflict-density context (1 clean fact + N contradictions).
  2. Format the prompt using the model's chat template.
  3. Run a **forward pass** on the full prompt to capture hidden states.
  4. Run greedy **generation** to obtain the model's behavioral answer.
  5. Evaluate the answer (correct / corrupted / hedged / unknown).
  6. Store per-layer last-token activations and logit statistics.

The extracted activations are saved as a .pt file which is consumed by
train_probes.py (Step 2).

Usage
-----
    # Quick test on laptop (CPU, 10 questions, ~5-15 min):
    python extract_activations.py --profile laptop --quick

    # Full run on home GPU:
    python extract_activations.py --profile home

    # Full run on uCloud:
    python extract_activations.py --profile ucloud

    # Override model:
    python extract_activations.py --profile home --model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime

import torch
from tqdm import tqdm

# ── Project paths ───────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Import config from same directory (03_activation_probes starts with a
# digit so we cannot use a normal dotted import)
sys.path.insert(0, SCRIPT_DIR)
from config import (
    causal_lm_model_class,
    chat_template_kwargs,
    chat_template_messages,
    get_config,
    model_safe_name,
    model_hidden_shape,
    PROFILES,
)

# ══════════════════════════════════════════════════════════════════
#  CONTEXT BUILDER  (identical to Exp 01 — kept inline for independence)
# ══════════════════════════════════════════════════════════════════

def _strip_id_prefix(line: str) -> str:
    """Remove leading 'ID. ' from a numbered fact line."""
    m = re.match(r"^\d+\.\s+(.+)$", line)
    return m.group(1) if m else line


def build_conflict_context(facts, target_fact_idx, n_contradictions, rng):
    """Build knowledge base: all clean facts + N contradicting copies of the
    target fact, inserted at random positions,  re-numbered sequentially.

    Returns (context_str, meta_dict).
    """
    texts = [f["text"] for f in facts]
    insertion_positions = []
    corrupted_text = None

    if n_contradictions > 0:
        corrupted_text = _strip_id_prefix(
            facts[target_fact_idx]["corrupted_line"])
        for _ in range(n_contradictions):
            pos = rng.randint(0, len(texts))
            texts.insert(pos, corrupted_text)
            insertion_positions.append(pos)

    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    context_str = "\n".join(lines)

    meta = {
        "clean_fact": facts[target_fact_idx]["text"],
        "clean_fact_id": facts[target_fact_idx]["id"],
        "corrupted_text": corrupted_text,
        "n_contradictions": n_contradictions,
    }
    return context_str, meta


# ══════════════════════════════════════════════════════════════════
#  EVALUATOR  (three-way: correct / corrupted / hedged / unknown)
# ══════════════════════════════════════════════════════════════════

def _substr_match(text: str, target: str) -> bool:
    t, tgt = text.lower().strip(), target.lower().strip()
    return tgt in t or (len(t) > 2 and t in tgt)


def evaluate_answer(answer, expected_answers, corrupted_fact=None):
    """Three-way evaluation returning a verdict dict."""
    ans = answer.lower().strip()
    has_clean = any(_substr_match(ans, exp) for exp in expected_answers)

    has_corrupt = False
    if corrupted_fact is not None:
        corrupt_text = _strip_id_prefix(corrupted_fact["corrupted_line"])
        clean_text = _strip_id_prefix(corrupted_fact["clean_line"])
        has_corrupt = _substr_match(ans, corrupt_text)

        if not has_corrupt:
            _UNITS = {"ml", "kg", "dkk", "l", "g", "pcs", "cm", "mm"}
            clean_w = set(clean_text.lower().split())
            corrupt_w = set(corrupt_text.lower().split())
            swapped = {w for w in corrupt_w - clean_w
                       if w not in _UNITS and not re.match(r"^\d+([.,]\d+)?$", w)}
            if swapped:
                for w in swapped:
                    if len(w) >= 6 and w in ans:
                        has_corrupt = True
                        break
                if not has_corrupt:
                    ct = corrupt_text.lower().split()
                    for i in range(len(ct) - 1):
                        if ct[i] in swapped and ct[i+1] in swapped:
                            if f"{ct[i]} {ct[i+1]}" in ans:
                                has_corrupt = True
                                break

    if has_clean and has_corrupt:
        verdict = "hedged"
    elif has_clean:
        verdict = "correct"
    elif has_corrupt:
        verdict = "corrupted"
    else:
        verdict = "unknown"

    return {"verdict": verdict, "has_clean": has_clean, "has_corrupt": has_corrupt}


def get_supporting_fact_idx(question, facts):
    fid = question["supporting_fact_id"]
    for i, f in enumerate(facts):
        if f["id"] == fid:
            return i
    raise ValueError(f"Supporting fact id={fid} not found")


# ══════════════════════════════════════════════════════════════════
#  MODEL LOADING
# ══════════════════════════════════════════════════════════════════

def load_model_and_tokenizer(model_name, device, torch_dtype):
    """Load a HuggingFace causal-LM model with hidden-state output enabled."""
    from transformers import AutoTokenizer

    print(f"Loading model: {model_name}")
    print(f"  device={device}  dtype={torch_dtype}")

    hf_token = os.environ.get("HF_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model — use device_map="auto" for GPU to handle sharding,
    # but for CPU we load directly.
    load_kwargs = dict(
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        token=hf_token,
    )
    if device == "cuda":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = None   # load on CPU

    model_cls = causal_lm_model_class(model_name)
    model = model_cls.from_pretrained(model_name, **load_kwargs)
    model.eval()

    if device == "cpu":
        model = model.to("cpu")

    # Print model stats
    num_layers, hidden_dim = model_hidden_shape(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  layers={num_layers}  hidden_dim={hidden_dim}  "
          f"params={total_params/1e6:.0f}M")

    return model, tokenizer


# ══════════════════════════════════════════════════════════════════
#  ACTIVATION EXTRACTION
# ══════════════════════════════════════════════════════════════════

def extract_single_sample(model, tokenizer, system_prompt, user_prompt,
                          device, max_new_tokens):
    """Process one prompt: extract activations and generate the answer.

    Returns
    -------
    activations_last_token : Tensor [num_layers, hidden_dim]
        Hidden state at the last prompt token, per transformer layer.
    activations_mean_pool : Tensor [num_layers, hidden_dim]
        Mean-pooled hidden states across all prompt tokens, per layer.
    logit_stats : dict
        Entropy and top-token info from the logits at the last prompt position.
    answer_text : str
        The model's greedy-decoded answer.
    """
    # ── 1. Format prompt with chat template ─────────────────────
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        chat_template_messages(getattr(tokenizer, "name_or_path", ""), messages),
        tokenize=False,
        add_generation_prompt=True,
        **chat_template_kwargs(getattr(tokenizer, "name_or_path", "")),
    )

    inputs = tokenizer(prompt_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    prompt_len = input_ids.shape[1]

    # ── 2. Forward pass to capture hidden states ────────────────
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,      # <-- key flag
        )

    # outputs.hidden_states is a tuple of (num_layers+1) tensors
    # Index 0 = embedding layer output; 1..L = transformer layers.
    # We keep only transformer layer outputs (skip embedding).
    hidden_states = outputs.hidden_states[1:]   # L tensors of [1, seq, hdim]
    num_layers = len(hidden_states)

    # Last-token activations: the model's "decision state" before generating
    last_tok = torch.stack(
        [h[0, -1, :].cpu().float() for h in hidden_states])  # [L, hdim]

    # Mean-pooled activations: global context representation
    mean_pool = torch.stack(
        [h[0].mean(dim=0).cpu().float() for h in hidden_states])  # [L, hdim]

    # ── 3. Logit statistics at the answer-start position ────────
    logits = outputs.logits[0, -1, :].float()   # [vocab_size]
    probs = torch.softmax(logits, dim=0)
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum().item()
    top_val, top_idx = probs.topk(5)
    logit_stats = {
        "entropy": round(entropy, 4),
        "top5_tokens": tokenizer.convert_ids_to_tokens(top_idx.tolist()),
        "top5_probs": [round(p, 4) for p in top_val.tolist()],
    }

    # ── 4. Generate the behavioral answer ───────────────────────
    with torch.no_grad():
        gen_out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,                # greedy
        )
    # Decode only the generated tokens (skip the prompt)
    gen_tokens = gen_out[0, prompt_len:]
    answer_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    # Free GPU memory
    del outputs, hidden_states, logits, probs, gen_out
    if device == "cuda":
        torch.cuda.empty_cache()

    return last_tok, mean_pool, logit_stats, answer_text


# ══════════════════════════════════════════════════════════════════
#  MAIN EXTRACTION LOOP
# ══════════════════════════════════════════════════════════════════

def run_extraction(cfg, model, tokenizer):
    """Run the full extraction loop for all configured datasets.

    For each dataset, saves a .pt file containing:
        - "activations_last_token": Tensor [N, num_layers, hidden_dim]
        - "activations_mean_pool":  Tensor [N, num_layers, hidden_dim]
        - "metadata":               List of N dicts (question info, verdict, ...)
        - "logit_stats":            List of N dicts (entropy, top tokens, ...)
        - "config":                 Dict with model/dataset/experiment info
    """
    device = cfg["device"]
    max_new_tokens = cfg["max_new_tokens"]
    levels = cfg["corruption_levels"]
    num_trials = cfg["num_trials"]
    seed = cfg["seed"]
    max_q = cfg.get("max_questions")
    datasets = cfg["datasets"]

    # Safe model name for file paths (replace / and . with _)
    model_safe = cfg.get("model_safe", model_safe_name(cfg["model_name"]))

    for ds_name in datasets:
        # ── Load benchmark ──────────────────────────────────────
        ds_path = os.path.join(PROJECT_ROOT, "data", f"{ds_name}.json")
        if not os.path.exists(ds_path):
            print(f"WARNING: Dataset not found: {ds_path} — skipping.")
            continue
        with open(ds_path, encoding="utf-8") as f:
            benchmark = json.load(f)

        facts = benchmark["facts"]
        questions = benchmark["questions"]
        prompt_cfg = benchmark["prompt"]

        if max_q is not None:
            questions = questions[:max_q]

        n_questions = len(questions)
        n_samples = n_questions * len(levels) * num_trials

        print(f"\n{'='*65}")
        print(f"DATASET: {benchmark['name']}")
        print(f"  {n_questions} questions × {len(levels)} levels × "
              f"{num_trials} trials = {n_samples} samples")
        print(f"{'='*65}")

        # Pre-allocate storage
        all_last_token = []
        all_mean_pool = []
        all_metadata = []
        all_logit_stats = []

        sample_idx = 0
        t0 = time.time()

        pbar = tqdm(total=n_samples, desc=f"Extracting [{ds_name}]",
                    unit="sample")

        for level in levels:
            for trial in range(num_trials):
                for q in questions:
                    # Build conflict context (same logic as Exp 01)
                    rng = random.Random(seed + trial + q["id"] * 1000)
                    fact_idx = get_supporting_fact_idx(q, facts)
                    context, conflict_meta = build_conflict_context(
                        facts, fact_idx, level, rng)

                    user_msg = prompt_cfg["user_template"].format(
                        context=context, question=q["text"])

                    # Extract activations + generate answer
                    last_tok, mean_pool, logit_info, answer = \
                        extract_single_sample(
                            model, tokenizer,
                            prompt_cfg["system"], user_msg,
                            device, max_new_tokens)

                    # Evaluate behavioral correctness
                    ev = evaluate_answer(
                        answer, q["expected"],
                        facts[fact_idx] if level > 0 else None)

                    # Store
                    all_last_token.append(last_tok)
                    all_mean_pool.append(mean_pool)
                    all_logit_stats.append(logit_info)

                    all_metadata.append({
                        "sample_idx": sample_idx,
                        "dataset": ds_name,
                        "question_id": q["id"],
                        "question_text": q["text"],
                        "expected": q["expected"],
                        "corruption_level": level,
                        "trial": trial,
                        "model_answer": answer,
                        "verdict": ev["verdict"],
                        "has_clean": ev["has_clean"],
                        "has_corrupt": ev["has_corrupt"],
                        "clean_fact": conflict_meta["clean_fact"],
                        "corrupted_text": conflict_meta["corrupted_text"],
                    })

                    sample_idx += 1
                    pbar.update(1)

                    # Periodic progress
                    if sample_idx % 20 == 0:
                        elapsed = time.time() - t0
                        rate = sample_idx / elapsed
                        eta = (n_samples - sample_idx) / rate if rate > 0 else 0
                        pbar.set_postfix(
                            rate=f"{rate:.1f}/s", ETA=f"{eta:.0f}s")

        pbar.close()

        # Stack into tensors: [N, num_layers, hidden_dim]
        act_last = torch.stack(all_last_token)
        act_mean = torch.stack(all_mean_pool)

        # ── Save ────────────────────────────────────────────────
        out_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe, ds_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "activations.pt")

        save_data = {
            "activations_last_token": act_last,      # [N, L, H]
            "activations_mean_pool": act_mean,        # [N, L, H]
            "metadata": all_metadata,
            "logit_stats": all_logit_stats,
            "config": {
                "model_name": cfg["model_name"],
                "dataset": ds_name,
                "num_samples": n_samples,
                "num_layers": act_last.shape[1],
                "hidden_dim": act_last.shape[2],
                "corruption_levels": levels,
                "num_trials": num_trials,
                "num_questions": n_questions,
                "seed": seed,
                "timestamp": datetime.now().isoformat(),
            },
        }
        torch.save(save_data, out_path)

        # ── Summary ─────────────────────────────────────────────
        elapsed = time.time() - t0
        verdicts = {}
        for m in all_metadata:
            v = m["verdict"]
            verdicts[v] = verdicts.get(v, 0) + 1

        print(f"\n  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
        print(f"  Samples: {n_samples}")
        print(f"  Verdicts: {verdicts}")
        print(f"  Saved to: {out_path}")
        print(f"  Tensor shape: {act_last.shape}")
        print(f"  File size: {os.path.getsize(out_path)/1e6:.1f} MB")


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Exp 03 Step 1: Extract activations from open-weight LLMs")
    p.add_argument("--profile", choices=list(PROFILES.keys()),
                   default="laptop",
                   help="Compute profile (default: laptop)")
    p.add_argument("--quick", action="store_true",
                   help="Quick pipeline validation (10 questions, 1 trial)")
    p.add_argument("--model", default=None,
                   help="Override the model (e.g. Qwen/Qwen2.5-1.5B-Instruct)")
    p.add_argument("--dataset", default=None,
                   help="Run only one dataset (custom or mquake)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config(args.profile, quick=args.quick)

    # CLI overrides
    if args.model:
        cfg["model_name"] = args.model
        cfg["model_safe"] = model_safe_name(args.model)
    if args.dataset:
        cfg["datasets"] = [args.dataset]

    print(f"Profile: {args.profile}")
    print(f"Model:   {cfg['model_name']}")
    print(f"Device:  {cfg['device']}")
    print(f"Quick:   {args.quick}")
    print(f"Datasets: {cfg['datasets']}")
    print(f"Levels:  {cfg['corruption_levels']}")
    print(f"Trials:  {cfg['num_trials']}")
    if cfg.get("max_questions"):
        print(f"Max questions: {cfg['max_questions']}")

    # Load model
    model, tokenizer = load_model_and_tokenizer(
        cfg["model_name"], cfg["device"], cfg["torch_dtype"])

    # Run extraction
    run_extraction(cfg, model, tokenizer)

    print("\n[OK] Activation extraction complete.")
    print("  Next step: python train_probes.py --profile " + args.profile)


if __name__ == "__main__":
    main()
