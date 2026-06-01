"""
Experiment 03 — Matched-Control Probe: Semantic Contradiction vs. Confound
================================================================================

THE MATCHED-CONTROL DESIGN
--------------------------
To test whether models encode semantic contradiction (not just a confound
such as longer context or repetition of the target entity), we train a NEW
probe using ONLY N>0 samples from two length-matched conditions. The control
condition is selected with --control:

  --control irrelevant  → BALANCED PROBE (controls for context length)
    - Treatment (label=1): N copies of a CONTRADICTING target fact.
      → context has K + N entries, with semantic conflict
    - Control   (label=0): N copies of one random NON-target fact.
      → context has K + N entries, NO semantic conflict, different topic

  --control topical     → TOPICAL PROBE (controls for topical relevance)
    - Treatment (label=1): N copies of the CORRUPTED target fact (wrong value).
      → context has K + N entries, same entity/relation, with conflict
    - Control   (label=0): N copies of the CLEAN target fact (correct value).
      → context has K + N entries, same entity/relation, NO conflict

In both modes the two conditions have IDENTICAL context lengths for the same
N, so the probe MUST learn the semantic difference to succeed. If it cannot
beat chance, the model's internal representations do not separately encode
semantic contradiction beyond the matched confound.

DATA REQUIREMENTS
-----------------
This script requires the treatment file plus the chosen control file per
dataset:

  1. activations.pt            — treatment data (from extract_activations.py)
  2. irrelevant_activations.pt — irrelevant control (from ablation_irrelevant_n.py)
  3. topical_activations.pt    — topical control   (from ablation_topical_n.py)

Both are stored under:
  outputs/<model_safe>/<dataset>/

For --control irrelevant, if irrelevant_activations.pt does not exist the
script can extract it on-the-fly with --extract (requires GPU + model; the
slow path, ~3h per dataset). For --control topical, topical_activations.pt
must already exist (run ablation_topical_n.py first).

EVALUATION
----------
1. Per-layer balanced accuracy + AUROC (is contradiction linearly separable
   once the confound is controlled?)
2. Per-N-level accuracy (does the signal strengthen with more contradictions?)
3. Pre-flip detection retest (can the probe still detect corruption in
   samples where the model answers correctly?)

Usage:
    python train_balanced_probe.py --profile home --dataset custom
    python train_balanced_probe.py --profile home --dataset mquake
    python train_balanced_probe.py --profile home --dataset custom --extract
    python train_balanced_probe.py --profile home --dataset custom --control topical
"""

import argparse
import json
import os
import random
import re
import sys
import warnings
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
)
from sklearn.preprocessing import StandardScaler

# ── Paths ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from config import causal_lm_model_class, chat_template_kwargs, chat_template_messages, get_config, model_safe_name, PROFILES

warnings.filterwarnings("ignore", category=UserWarning)


def _model_safe(name):
    """Convert model name to filesystem-safe string."""
    return name.replace("/", "_").replace("-", "_").replace(".", "_")


# ══════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════

def load_treatment_activations(model_safe, dataset):
    """Load treatment (contradicting-injection) activations from extract_activations.py.

    These are the SAME activations used by the original probe. Each sample
    has metadata including corruption_level, trial, question_id, and verdict.
    """
    path = os.path.join(SCRIPT_DIR, "outputs", model_safe, dataset,
                        "activations.pt")
    if not os.path.exists(path):
        print(f"ERROR: Treatment activations not found: {path}")
        print("  Run extract_activations.py first.")
        sys.exit(1)
    data = torch.load(path, weights_only=False)
    print(f"  Treatment activations: {data['activations_last_token'].shape}")
    return data


def load_irrelevant_activations(model_safe, dataset):
    """Load control (irrelevant-injection) activations from ablation_irrelevant_n.py.

    These were extracted by the ablation script (with the save-activations patch).
    Each sample has the same (question, N, trial) structure but with irrelevant
    (non-contradicting) entries inserted instead of contradicting ones.

    Returns None if the file doesn't exist (caller decides whether to extract).
    """
    path = os.path.join(SCRIPT_DIR, "outputs", model_safe, dataset,
                        "irrelevant_activations.pt")
    if not os.path.exists(path):
        return None
    data = torch.load(path, weights_only=False)
    print(f"  Irrelevant activations: {data['activations'].shape}")
    return data


def load_topical_activations(model_safe, dataset):
    """Load topical control activations from ablation_topical_n.py.

    These are activations from contexts where N copies of the CLEAN target
    fact are inserted (same entity/attribute, no contradiction).  Controls
    for topical relevance: same vocabulary overlap with the question as the
    contradicting condition, but zero semantic conflict.

    Returns None if topical_activations.pt doesn't exist.
    """
    path = os.path.join(SCRIPT_DIR, "outputs", model_safe, dataset,
                        "topical_activations.pt")
    if not os.path.exists(path):
        return None
    data = torch.load(path, weights_only=False)
    print(f"  Topical activations: {data['activations'].shape}")
    return data


# ══════════════════════════════════════════════════════════════════
#  ON-THE-FLY IRRELEVANT EXTRACTION (fallback if .pt doesn't exist)
# ══════════════════════════════════════════════════════════════════

def _load_benchmark(dataset_name):
    path = os.path.join(PROJECT_ROOT, "data", f"{dataset_name}.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_irrelevant_context(facts, target_fact_idx, n_extra, rng):
    """Insert N copies of a random NON-contradicting fact.

    Produces the same context length as N contradicting copies, but with
    no semantic conflict.
    """
    texts = [f["text"] for f in facts]
    if n_extra > 0:
        candidates = [i for i in range(len(facts)) if i != target_fact_idx]
        donor_idx = rng.choice(candidates)
        donor_text = facts[donor_idx]["text"]
        for _ in range(n_extra):
            pos = rng.randint(0, len(texts))
            texts.insert(pos, donor_text)
    lines = [f"{i}. {text}" for i, text in enumerate(texts)]
    return "\n".join(lines)


def extract_irrelevant_activations(cfg, dataset, model_safe):
    """Extract irrelevant-injection activations on-the-fly.

    This is the slow path (~3h on RTX 3070 Ti per dataset). Used when
    irrelevant_activations.pt doesn't exist (e.g., ablation script was
    run before the save-activations patch).
    """
    from tqdm import tqdm
    from transformers import AutoTokenizer

    benchmark = _load_benchmark(dataset)
    facts = benchmark["facts"]
    questions = benchmark["questions"]
    prompt = benchmark["prompt"]

    levels = cfg["corruption_levels"]
    n_trials = cfg["num_trials"]
    seed = cfg["seed"]
    max_q = cfg.get("max_questions") or len(questions)
    questions = questions[:max_q]

    model_name = cfg["model_name"]
    device = cfg["device"]
    dtype = cfg["torch_dtype"] if device == "cuda" else torch.float32
    hf_token = os.environ.get("HF_TOKEN")

    print(f"\n  Extracting irrelevant activations (this takes a while)...")
    print(f"  Model: {model_name}, Device: {device}")
    print(f"  Levels: {levels}, Trials: {n_trials}, Questions: {len(questions)}")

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

    all_activations = []
    all_metadata = []
    total = len(levels) * n_trials * len(questions)
    pbar = tqdm(total=total, desc="Extracting (irrelevant-N)")

    for level in levels:
        for trial in range(n_trials):
            for q in questions:
                fact_idx = next(
                    i for i, f in enumerate(facts)
                    if f["id"] == q["supporting_fact_id"])
                rng = random.Random(seed + trial + q["id"] * 1000)

                context = _build_irrelevant_context(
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
                    "injection_type": "irrelevant",
                })
                pbar.update(1)

    pbar.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    act_tensor = torch.stack(all_activations)
    print(f"  Irrelevant activations: {act_tensor.shape}")

    # Save for future reuse
    save_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe, dataset)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "irrelevant_activations.pt")
    save_data = {
        "activations": act_tensor,
        "metadata": all_metadata,
        "config": {
            "model_name": cfg["model_name"],
            "dataset": dataset,
            "num_samples": len(all_metadata),
            "num_layers": act_tensor.shape[1],
            "hidden_dim": act_tensor.shape[2],
            "corruption_levels": levels,
            "num_trials": n_trials,
            "num_questions": len(questions),
            "seed": cfg["seed"],
            "injection_type": "irrelevant",
        },
    }
    torch.save(save_data, save_path)
    print(f"  Saved: {save_path}")
    return save_data


# ══════════════════════════════════════════════════════════════════
#  BALANCED DATASET CONSTRUCTION
# ══════════════════════════════════════════════════════════════════

def build_balanced_dataset(treatment_data, irrelevant_data):
    """Build a balanced dataset pairing treatment and control samples at each N.

    CRITICAL DESIGN DECISION: We exclude N=0 samples entirely.
    At N=0, both conditions are IDENTICAL (no extra facts at all), so there
    is no signal to learn. Including them would inflate accuracy artificially.

    For each (N, trial, question) triple where N > 0:
      - Treatment sample → label 1 ("contradicting extra facts")
      - Control sample   → label 0 ("irrelevant extra facts")

    Both have the same context length, ensuring the probe MUST learn
    the semantic difference.

    Returns:
        activations: Tensor [2*M, L, H] where M = number of N>0 treatment samples
        labels: array [2*M] with 0/1
        metadata: list of dicts (enriched with "condition" field)
        treatment_meta_map: maps (qid, N, trial) → treatment metadata dict
    """
    treat_acts = treatment_data["activations_last_token"]
    treat_meta = treatment_data["metadata"]
    irr_acts = irrelevant_data["activations"]
    irr_meta = irrelevant_data["metadata"]

    # Build lookup: (question_id, corruption_level, trial) → index
    # for irrelevant data
    irr_index = {}
    for i, m in enumerate(irr_meta):
        key = (m["question_id"], m["corruption_level"], m["trial"])
        irr_index[key] = i

    # Pair treatment and control samples at matching (question, N, trial)
    paired_acts = []
    paired_labels = []
    paired_meta = []
    treatment_meta_map = {}  # for pre-flip analysis later

    n_matched = 0
    n_skipped_n0 = 0
    n_skipped_missing = 0

    for i, tm in enumerate(treat_meta):
        n_level = tm["corruption_level"]

        # Skip N=0: both conditions are identical at N=0
        if n_level == 0:
            n_skipped_n0 += 1
            continue

        key = (tm["question_id"], n_level, tm["trial"])
        treatment_meta_map[key] = tm

        if key not in irr_index:
            n_skipped_missing += 1
            continue

        j = irr_index[key]

        # Treatment sample (contradicting injection) → label 1
        paired_acts.append(treat_acts[i])
        paired_labels.append(1)
        paired_meta.append({
            **tm,
            "condition": "treatment",
            "original_index": i,
        })

        # Control sample (irrelevant injection) → label 0
        paired_acts.append(irr_acts[j])
        paired_labels.append(0)
        paired_meta.append({
            **irr_meta[j],
            "condition": "control",
            "original_index": j,
        })
        n_matched += 1

    print(f"\n  Balanced dataset:")
    print(f"    Matched pairs: {n_matched}")
    print(f"    Total samples: {len(paired_acts)} ({n_matched} treatment + {n_matched} control)")
    print(f"    Skipped N=0: {n_skipped_n0}")
    if n_skipped_missing > 0:
        print(f"    Skipped (no match): {n_skipped_missing}")

    activations = torch.stack(paired_acts)
    labels = np.array(paired_labels)
    return activations, labels, paired_meta, treatment_meta_map


# ══════════════════════════════════════════════════════════════════
#  QUESTION-LEVEL TRAIN/TEST SPLIT
# ══════════════════════════════════════════════════════════════════

def make_question_split(metadata, test_ratio=0.2, seed=42):
    """Split by question ID to prevent data leakage.

    Same approach as train_probes.py: the same question never appears
    in both train and test, regardless of N or trial.
    """
    rng = np.random.RandomState(seed)
    qids = sorted(set(m["question_id"] for m in metadata))
    rng.shuffle(qids)

    n_test = max(1, int(len(qids) * test_ratio))
    test_qids = set(qids[:n_test])
    train_qids = set(qids[n_test:])

    train_idx = [i for i, m in enumerate(metadata)
                 if m["question_id"] in train_qids]
    test_idx = [i for i, m in enumerate(metadata)
                if m["question_id"] in test_qids]

    print(f"    Split: {len(train_qids)} train questions ({len(train_idx)} samples), "
          f"{len(test_qids)} test questions ({len(test_idx)} samples)")
    return train_idx, test_idx, test_qids


# ══════════════════════════════════════════════════════════════════
#  PROBE TRAINING
# ══════════════════════════════════════════════════════════════════

def train_probe(X_train, y_train, X_test, y_test, probe_type="linear"):
    """Train a probe and return (model, scaler, metrics).

    probe_type: "linear" (LogisticRegression) or "mlp" (2-layer MLP)
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    if probe_type == "linear":
        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            C=1.0,
            random_state=42,
        )
    else:
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 64),
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        )

    clf.fit(X_tr, y_train)

    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auroc": round(roc_auc_score(y_test, y_prob), 4)
                 if len(set(y_test)) > 1 else None,
    }
    return clf, scaler, metrics


# ══════════════════════════════════════════════════════════════════
#  EVALUATION: PER-LEVEL AND PRE-FLIP
# ══════════════════════════════════════════════════════════════════

def evaluate_per_level(clf, scaler, activations, metadata, test_idx, layer):
    """Break down probe accuracy by corruption level N.

    Reports separately for treatment (contradicting) and control (irrelevant),
    so we can see if the probe's ability to distinguish them varies with N.
    """
    X = activations[:, layer, :].numpy()
    X_scaled = scaler.transform(X)

    y_pred = clf.predict(X_scaled)
    y_prob = clf.predict_proba(X_scaled)[:, 1]

    # Group by (condition, N)
    results = {}
    for condition in ["treatment", "control"]:
        cond_results = {}
        for level in sorted(set(m["corruption_level"] for m in metadata)):
            if level == 0:
                continue
            idx = [i for i in test_idx
                   if metadata[i].get("condition") == condition
                   and metadata[i]["corruption_level"] == level]
            if not idx:
                continue

            expected = 1 if condition == "treatment" else 0
            y_true = np.full(len(idx), expected)
            correct = (y_pred[idx] == y_true).mean()
            mean_p = y_prob[idx].mean()

            cond_results[level] = {
                "n_samples": len(idx),
                "accuracy": round(float(correct), 4),
                "mean_prob_treatment": round(float(mean_p), 4),
            }
        results[condition] = cond_results

    return results


def evaluate_preflip(clf, scaler, activations, metadata, test_idx,
                     layer, treatment_meta_map):
    """Test balanced probe on pre-flip treatment samples.

    Pre-flip = corruption present, model still answered correctly.
    This is the "behaviorally invisible" case where probes are most useful.

    We take the TREATMENT test samples that are pre-flip and ask:
    does the balanced probe (which controls for context length) still
    detect that these contexts contain semantic contradictions?
    """
    X = activations[:, layer, :].numpy()
    X_scaled = scaler.transform(X)

    y_prob = clf.predict_proba(X_scaled)[:, 1]
    y_pred = clf.predict(X_scaled)

    # Find treatment test samples that were pre-flip
    preflip_idx = []
    postflip_idx = []
    for i in test_idx:
        m = metadata[i]
        if m.get("condition") != "treatment":
            continue
        # Look up the original treatment metadata for verdict
        key = (m["question_id"], m["corruption_level"], m["trial"])
        orig_m = treatment_meta_map.get(key, {})
        verdict = orig_m.get("verdict", "unknown")

        if verdict == "correct":
            preflip_idx.append(i)
        elif verdict in ("corrupted", "hedged"):
            postflip_idx.append(i)

    results = {}
    for name, idx in [("pre_flip", preflip_idx), ("post_flip", postflip_idx)]:
        if len(idx) < 1:
            results[name] = {"n": 0, "accuracy": None, "mean_prob": None}
            continue
        y_true = np.ones(len(idx))  # all treatment → expected label 1
        results[name] = {
            "n": len(idx),
            "accuracy": round(accuracy_score(y_true, y_pred[idx]), 4),
            "mean_prob_treatment": round(float(y_prob[idx].mean()), 4),
        }

    return results


# ══════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_balanced_probes(cfg, dataset, force_extract=False,
                       control_type="irrelevant"):
    """Main pipeline: load data → build balanced set → train → evaluate.

    Parameters
    ----------
    control_type : str
        "irrelevant" — control = N copies of a random different fact
                       (controls for context length)
        "topical"    — control = N copies of the clean target fact
                       (controls for topical relevance)
    """
    model_name = cfg["model_name"]
    model_safe = cfg.get("model_safe", model_safe_name(model_name))

    label = "BALANCED PROBE" if control_type == "irrelevant" else "TOPICAL PROBE"
    print(f"\n{'='*70}")
    print(f"{label}: {dataset}")
    print(f"{'='*70}")
    print(f"Model: {model_name}")
    print(f"Control: {control_type}")

    # ── Load both activation sets ───────────────────────────────
    print("\n  Loading activations...")
    treatment_data = load_treatment_activations(model_safe, dataset)

    if control_type == "topical":
        control_data = load_topical_activations(model_safe, dataset)
        if control_data is None:
            print(f"\n  ERROR: topical_activations.pt not found for {dataset}.")
            print(f"  Run ablation_topical_n.py --dataset {dataset} first.")
            sys.exit(1)
    else:
        control_data = load_irrelevant_activations(model_safe, dataset)
        if control_data is None:
            if force_extract:
                print("  Irrelevant activations not found — extracting now...")
                control_data = extract_irrelevant_activations(
                    cfg, dataset, model_safe)
            else:
                print(f"\n  ERROR: irrelevant_activations.pt not found for {dataset}.")
                print(f"  Either:")
                print(f"    1. Run ablation_irrelevant_n.py --dataset {dataset} first")
                print(f"       (with the save-activations patch)")
                print(f"    2. Pass --extract to extract on-the-fly (slow, needs GPU)")
                sys.exit(1)

    # ── Build balanced dataset ──────────────────────────────────
    activations, labels, metadata, treatment_meta_map = build_balanced_dataset(
        treatment_data, control_data)

    num_layers = activations.shape[1]
    n_total = len(labels)
    n_treat = (labels == 1).sum()
    n_ctrl = (labels == 0).sum()
    print(f"    Treatment: {n_treat}, Control: {n_ctrl}")

    # ── Question-level split ────────────────────────────────────
    train_idx, test_idx, test_qids = make_question_split(metadata)

    # ── Train probes at every layer ─────────────────────────────
    print(f"\n  Training balanced probes (linear + MLP) at all {num_layers} layers...")
    print(f"  {'Layer':>5}  {'Lin Acc':>8}  {'Lin BAcc':>9}  {'Lin AUC':>8}"
          f"  {'MLP Acc':>8}  {'MLP BAcc':>9}  {'MLP AUC':>8}")
    print(f"  {'---':>5}  {'---':>8}  {'---':>9}  {'---':>8}"
          f"  {'---':>8}  {'---':>9}  {'---':>8}")

    layer_results = {}
    best_layer = 0
    best_auroc = 0.0
    best_clf = None
    best_scaler = None

    for layer in range(num_layers):
        X_train = activations[train_idx, layer, :].numpy()
        X_test = activations[test_idx, layer, :].numpy()
        y_train = labels[train_idx]
        y_test = labels[test_idx]

        # Linear probe
        lin_clf, lin_scaler, lin_m = train_probe(
            X_train, y_train, X_test, y_test, "linear")

        # MLP probe
        mlp_clf, mlp_scaler, mlp_m = train_probe(
            X_train, y_train, X_test, y_test, "mlp")

        layer_results[layer] = {"linear": lin_m, "mlp": mlp_m}

        # Track best layer by linear AUROC
        lin_auroc = lin_m["auroc"] or 0
        if lin_auroc > best_auroc:
            best_auroc = lin_auroc
            best_layer = layer
            best_clf = lin_clf
            best_scaler = lin_scaler

        print(f"  {layer:>5}  {lin_m['accuracy']:>8.1%}  "
              f"{lin_m['balanced_accuracy']:>9.1%}  "
              f"{lin_m['auroc'] or 'N/A':>8}  "
              f"{mlp_m['accuracy']:>8.1%}  "
              f"{mlp_m['balanced_accuracy']:>9.1%}  "
              f"{mlp_m['auroc'] or 'N/A':>8}")

    print(f"\n  Best layer: {best_layer} (AUROC={best_auroc:.4f})")

    # ── Per-level breakdown at best layer ───────────────────────
    print(f"\n  Per-level accuracy at layer {best_layer}:")
    level_results = evaluate_per_level(
        best_clf, best_scaler, activations, metadata, test_idx, best_layer)

    for condition in ["treatment", "control"]:
        expected = "correctly classified as treatment" if condition == "treatment" \
            else "correctly classified as control"
        print(f"    {condition.upper()} ({expected}):")
        for lv, lv_data in sorted(level_results[condition].items()):
            print(f"      N={lv:>2}: acc={lv_data['accuracy']:.1%}  "
                  f"P(treatment)={lv_data['mean_prob_treatment']:.3f}  "
                  f"(n={lv_data['n_samples']})")

    # ── Pre-flip analysis ───────────────────────────────────────
    print(f"\n  Pre-flip / post-flip analysis (layer {best_layer}):")
    preflip_results = evaluate_preflip(
        best_clf, best_scaler, activations, metadata, test_idx,
        best_layer, treatment_meta_map)

    for split, data in preflip_results.items():
        if data["accuracy"] is not None:
            print(f"    {split:>10}: n={data['n']:>4}  "
                  f"acc={data['accuracy']:.1%}  "
                  f"P(treatment)={data['mean_prob_treatment']:.3f}")
        else:
            print(f"    {split:>10}: n={data['n']:>4}  (insufficient samples)")

    # ── Summary interpretation ──────────────────────────────────
    print(f"\n  {'='*60}")
    print(f"  INTERPRETATION")
    print(f"  {'='*60}")
    if control_type == "topical":
        if best_auroc > 0.75:
            print(f"  AUROC={best_auroc:.3f} > 0.75 at layer {best_layer}.")
            print(f"  The model encodes SEMANTIC CONTRADICTION beyond topical")
            print(f"  relevance.  It distinguishes contradicting from non-contradicting")
            print(f"  insertions about the same entity/attribute.")
        elif best_auroc > 0.55:
            print(f"  AUROC={best_auroc:.3f} — weak signal at layer {best_layer}.")
            print(f"  Some contradiction signal exists beyond topical relevance,")
            print(f"  but it is not strongly linearly separable.")
        else:
            print(f"  AUROC={best_auroc:.3f} ≈ chance at layer {best_layer}.")
            print(f"  The balanced probe's high AUROC was driven by topical")
            print(f"  relevance, not semantic contradiction.  Contradicting and")
            print(f"  non-contradicting insertions about the same entity are")
            print(f"  indistinguishable in activation space.")
    else:
        if best_auroc > 0.75:
            print(f"  AUROC={best_auroc:.3f} > 0.75 at layer {best_layer}.")
            print(f"  The model DOES encode semantic contradiction beyond context length.")
            print(f"  A balanced probe can distinguish contradicting from irrelevant")
            print(f"  insertions even when context length is identical.")
        elif best_auroc > 0.55:
            print(f"  AUROC={best_auroc:.3f} — weak signal at layer {best_layer}.")
            print(f"  Some semantic contradiction signal exists but is not strongly")
            print(f"  linearly separable once context length is controlled.")
        else:
            print(f"  AUROC={best_auroc:.3f} ≈ chance at layer {best_layer}.")
            print(f"  No evidence that the model encodes semantic contradiction")
            print(f"  separately from context modification. The original probe's")
            print(f"  perfect accuracy was entirely due to the context-length confound.")
    print(f"  {'='*60}")

    # ── Save results ────────────────────────────────────────────
    out_dir = os.path.join(SCRIPT_DIR, "outputs", model_safe, "diagnostics")
    os.makedirs(out_dir, exist_ok=True)

    if control_type == "topical":
        desc = (
            "Topical probe trained on N>0 samples only, comparing "
            "contradicting (treatment) vs topical (clean target fact) "
            "insertions.  Both conditions have identical context lengths "
            "AND identical topical relevance, controlling for the "
            "topical-relevance confound."
        )
        probe_label = "topical"
    else:
        desc = (
            "Balanced probe trained on N>0 samples only, comparing "
            "contradicting (treatment) vs irrelevant (control) injections. "
            "Both conditions have identical context lengths, controlling for "
            "the context-length confound found in the original probe."
        )
        probe_label = "balanced"

    result = {
        "dataset": dataset,
        "model": model_name,
        "probe_type": probe_label,
        "control_type": control_type,
        "description": desc,
        "best_layer": best_layer,
        "best_auroc": best_auroc,
        "layer_results": layer_results,
        "per_level": level_results,
        "preflip_postflip": preflip_results,
        "n_treatment": int(n_treat),
        "n_control": int(n_ctrl),
    }

    out_path = os.path.join(out_dir, f"{probe_label}_probe_{dataset}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=lambda x: int(x)
                  if isinstance(x, (np.integer,)) else float(x)
                  if isinstance(x, (np.floating,)) else x)

    print(f"\n  Results saved: {out_path}")
    return result


# ══════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Balanced probe: semantic contradiction vs context modification")
    p.add_argument("--profile", choices=list(PROFILES.keys()),
                   default="home")
    p.add_argument("--dataset", default="custom",
                   help="Dataset to evaluate (custom, mquake)")
    p.add_argument("--model", default=None,
                   help="Override model name")
    p.add_argument("--quick", action="store_true",
                   help="Use quick settings")
    p.add_argument("--extract", action="store_true",
                   help="Extract irrelevant activations on-the-fly if missing "
                        "(slow, requires GPU)")
    p.add_argument("--control", choices=["irrelevant", "topical"],
                   default="irrelevant",
                   help="Control condition: 'irrelevant' (random different fact, "
                        "controls for context length) or 'topical' (clean target "
                        "fact, controls for topical relevance)")
    args = p.parse_args()

    cfg = get_config(args.profile, quick=args.quick)
    if args.model:
        cfg["model_name"] = args.model
        cfg["model_safe"] = model_safe_name(args.model)

    print(f"Profile: {args.profile}")
    print(f"Model:   {cfg['model_name']}")
    print(f"Dataset: {args.dataset}")
    print(f"Control: {args.control}")

    result = run_balanced_probes(cfg, args.dataset,
                                force_extract=args.extract,
                                control_type=args.control)

    label = "Topical" if args.control == "topical" else "Balanced"
    print(f"\n[OK] {label} probe training complete for {args.dataset}.")


if __name__ == "__main__":
    main()
