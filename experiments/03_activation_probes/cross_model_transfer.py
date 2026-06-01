"""
Cross-Model Probe Transfer Experiment
======================================

Experiments
-----------
1. DIRECT PROBE TRANSFER (same hidden dim = 2048):
     Qwen/Qwen2.5-3B  ↔  Llama-3.2-1B

   Train a topical probe on the source model's balanced dataset
   (treatment vs topical control, N>0 only), then evaluate on the
   target model's activations at every layer.

2. CKA REPRESENTATIONAL SIMILARITY (all model pairs):
     Linear Centered Kernel Alignment between matched experimental
     samples. Works across different hidden dimensions.
     Quantifies how similarly two models represent contradiction.

3. WITHIN-MODEL BASELINES:
     Train/test on the same model for sanity — should match existing
     topical-probe AUROC results.

Design
------
- Uses the TOPICAL probe design (treatment vs topical control),
  controlling for both context length AND topical relevance.
- Layer alignment via relative depth: layer L in a model with N_L
  layers maps to depth L / (N_L - 1).
- Question-level train/test split prevents data leakage.

Usage:
    python cross_model_transfer.py --dataset custom
    python cross_model_transfer.py --dataset mquake
    python cross_model_transfer.py --dataset custom --control irrelevant
"""

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments"))

warnings.filterwarnings("ignore", category=UserWarning)


# ══════════════════════════════════════════════════════════════════
#  MODEL REGISTRY
# ══════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "Qwen_Qwen2_5_3B_Instruct": {
        "short_name": "Qwen-3B",
        "family": "Qwen",
    },
    "Qwen_Qwen2_5_7B_Instruct": {
        "short_name": "Qwen-7B",
        "family": "Qwen",
    },
    "meta_llama_Llama_3_2_1B_Instruct": {
        "short_name": "Llama-1B",
        "family": "Llama",
    },
    "meta_llama_Llama_3_2_3B_Instruct": {
        "short_name": "Llama-3B",
        "family": "Llama",
    },
    "Qwen_Qwen2_5_72B_Instruct": {
        "short_name": "Qwen-72B",
        "family": "Qwen",
    },
    "meta_llama_Llama_3_1_70B_Instruct": {
        "short_name": "Llama-70B",
        "family": "Llama",
    },
}


def short_name(model_safe):
    """Human-readable short name for a model."""
    return MODEL_REGISTRY.get(model_safe, {}).get("short_name", model_safe)


# ══════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════

def load_activations(model_safe, dataset, control_type="topical"):
    """Load treatment + control activations for a model/dataset pair.

    Returns (treat_acts, ctrl_acts, treat_meta, ctrl_meta, config) where
    treat_acts and ctrl_acts are Tensors of shape [N, num_layers, hidden_dim].
    """
    base = os.path.join(SCRIPT_DIR, "outputs", model_safe, dataset)

    # Treatment activations
    treat_path = os.path.join(base, "activations.pt")
    if not os.path.isfile(treat_path):
        return None
    treat_data = torch.load(treat_path, weights_only=False, map_location="cpu")
    treat_acts = treat_data["activations_last_token"]
    treat_meta = treat_data["metadata"]
    config = treat_data.get("config", {})

    # Control activations
    ctrl_file = f"{control_type}_activations.pt"
    ctrl_path = os.path.join(base, ctrl_file)
    if not os.path.isfile(ctrl_path):
        return None
    ctrl_data = torch.load(ctrl_path, weights_only=False, map_location="cpu")
    ctrl_acts = ctrl_data["activations"]
    ctrl_meta = ctrl_data["metadata"]

    print(f"  {short_name(model_safe):>10} / {dataset}: "
          f"treatment {treat_acts.shape}, control {ctrl_acts.shape}")

    return treat_acts, ctrl_acts, treat_meta, ctrl_meta, config


# ══════════════════════════════════════════════════════════════════
#  BALANCED DATASET CONSTRUCTION
# ══════════════════════════════════════════════════════════════════

def build_balanced_dataset(treat_acts, ctrl_acts, treat_meta, ctrl_meta):
    """Pair treatment and control samples at each (question, N, trial).

    Excludes N=0 (both conditions identical at N=0).
    Returns (activations, labels, metadata).
    """
    ctrl_index = {}
    for i, m in enumerate(ctrl_meta):
        key = (m["question_id"], m["corruption_level"], m["trial"])
        ctrl_index[key] = i

    paired_acts = []
    paired_labels = []
    paired_meta = []

    for i, tm in enumerate(treat_meta):
        if tm["corruption_level"] == 0:
            continue
        key = (tm["question_id"], tm["corruption_level"], tm["trial"])
        if key not in ctrl_index:
            continue
        j = ctrl_index[key]

        # Treatment → label 1
        paired_acts.append(treat_acts[i])
        paired_labels.append(1)
        paired_meta.append({**tm, "condition": "treatment"})

        # Control → label 0
        paired_acts.append(ctrl_acts[j])
        paired_labels.append(0)
        paired_meta.append({**ctrl_meta[j], "condition": "control"})

    activations = torch.stack(paired_acts)
    labels = np.array(paired_labels)
    return activations, labels, paired_meta


def question_split(metadata, test_ratio=0.2, seed=42):
    """Split by question ID — same question never in both train and test."""
    rng = np.random.RandomState(seed)
    qids = sorted(set(m["question_id"] for m in metadata))
    rng.shuffle(qids)
    n_test = max(1, int(len(qids) * test_ratio))
    test_qids = set(qids[:n_test])
    train_idx = [i for i, m in enumerate(metadata) if m["question_id"] not in test_qids]
    test_idx = [i for i, m in enumerate(metadata) if m["question_id"] in test_qids]
    return train_idx, test_idx, test_qids


# ══════════════════════════════════════════════════════════════════
#  PROBE TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════

def train_probe(X_train, y_train):
    """Train a logistic regression probe. Returns (clf, scaler)."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    clf = LogisticRegression(
        max_iter=2000, class_weight="balanced",
        solver="lbfgs", C=1.0, random_state=42,
    )
    clf.fit(X_tr, y_train)
    return clf, scaler


def evaluate_probe(clf, scaler, X_test, y_test):
    """Evaluate a probe. Returns metrics dict."""
    X_te = scaler.transform(X_test)
    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auroc": round(roc_auc_score(y_test, y_prob), 4)
                 if len(set(y_test)) > 1 else None,
    }


# ══════════════════════════════════════════════════════════════════
#  RELATIVE DEPTH ALIGNMENT
# ══════════════════════════════════════════════════════════════════

def relative_depth(layer, num_layers):
    """Normalise layer index to [0, 1]."""
    return layer / max(num_layers - 1, 1)


def aligned_layer(source_layer, source_layers, target_layers):
    """Find the target layer closest to the source layer's relative depth."""
    depth = relative_depth(source_layer, source_layers)
    best = 0
    best_dist = float("inf")
    for t in range(target_layers):
        dist = abs(relative_depth(t, target_layers) - depth)
        if dist < best_dist:
            best_dist = dist
            best = t
    return best


# ══════════════════════════════════════════════════════════════════
#  DIRECT PROBE TRANSFER (same hidden dim)
# ══════════════════════════════════════════════════════════════════

def direct_transfer(source_bal, target_bal, source_name, target_name):
    """Train probe on source, evaluate on target at every layer.

    Only valid when both models share the same hidden dimension.

    Returns dict with per-layer AUROC, best layer, and depth-aligned layer.
    """
    s_acts, s_labels, s_meta = source_bal
    t_acts, t_labels, t_meta = target_bal

    s_layers = s_acts.shape[1]
    t_layers = t_acts.shape[1]
    s_dim = s_acts.shape[2]
    t_dim = t_acts.shape[2]

    if s_dim != t_dim:
        print(f"  SKIP {source_name} → {target_name}: dim mismatch "
              f"({s_dim} vs {t_dim})")
        return None

    # Question-level split on SOURCE data
    s_train_idx, s_test_idx, s_test_qids = question_split(s_meta)

    # For target: use ALL samples (no leakage — different model)
    t_all_idx = list(range(len(t_labels)))

    # Train probes at each source layer, find best
    print(f"\n  Training source probes ({source_name}, {s_layers} layers)...")
    source_probes = {}
    source_best_layer = 0
    source_best_auroc = 0.0

    for layer in range(s_layers):
        X_tr = s_acts[s_train_idx, layer, :].numpy()
        X_te = s_acts[s_test_idx, layer, :].numpy()
        y_tr = s_labels[s_train_idx]
        y_te = s_labels[s_test_idx]

        clf, scaler = train_probe(X_tr, y_tr)
        metrics = evaluate_probe(clf, scaler, X_te, y_te)
        source_probes[layer] = (clf, scaler, metrics)

        auroc = metrics["auroc"] or 0
        if auroc > source_best_auroc:
            source_best_auroc = auroc
            source_best_layer = layer

    print(f"  Source best layer: {source_best_layer} "
          f"(AUROC={source_best_auroc:.4f})")

    # Evaluate source's best probe on target at every layer
    best_clf, best_scaler, _ = source_probes[source_best_layer]

    # Two evaluation modes:
    #   "zero-shot": apply source scaler (no target info)
    #   "calibrated": fit new scaler on target, keep source probe weights
    target_results = {"zero_shot": {}, "calibrated": {}}

    for t_layer in range(t_layers):
        X_target = t_acts[t_all_idx, t_layer, :].numpy()
        y_target = t_labels[t_all_idx]

        # Zero-shot: source scaler
        zs_metrics = evaluate_probe(best_clf, best_scaler, X_target, y_target)
        target_results["zero_shot"][t_layer] = zs_metrics

        # Calibrated: new scaler fit on target, same probe weights
        cal_scaler = StandardScaler()
        X_cal = cal_scaler.fit_transform(X_target)
        y_pred = best_clf.predict(X_cal)
        y_prob = best_clf.predict_proba(X_cal)[:, 1]
        cal_metrics = {
            "accuracy": round(accuracy_score(y_target, y_pred), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y_target, y_pred), 4),
            "f1": round(f1_score(y_target, y_pred, zero_division=0), 4),
            "auroc": round(roc_auc_score(y_target, y_prob), 4)
                     if len(set(y_target)) > 1 else None,
        }
        target_results["calibrated"][t_layer] = cal_metrics

    # Summary
    depth_aligned = aligned_layer(source_best_layer, s_layers, t_layers)

    zs_aurocs = {l: m["auroc"] or 0 for l, m in target_results["zero_shot"].items()}
    cal_aurocs = {l: m["auroc"] or 0 for l, m in target_results["calibrated"].items()}
    zs_best_layer = max(zs_aurocs, key=zs_aurocs.get)
    cal_best_layer = max(cal_aurocs, key=cal_aurocs.get)

    result = {
        "source": source_name,
        "target": target_name,
        "source_dim": s_dim,
        "target_dim": t_dim,
        "source_layers": s_layers,
        "target_layers": t_layers,
        "source_best_layer": source_best_layer,
        "source_best_auroc": source_best_auroc,
        "depth_aligned_target_layer": depth_aligned,
        "zero_shot": {
            "per_layer": {str(l): m for l, m in target_results["zero_shot"].items()},
            "best_target_layer": zs_best_layer,
            "best_auroc": zs_aurocs[zs_best_layer],
            "aligned_auroc": zs_aurocs[depth_aligned],
        },
        "calibrated": {
            "per_layer": {str(l): m for l, m in target_results["calibrated"].items()},
            "best_target_layer": cal_best_layer,
            "best_auroc": cal_aurocs[cal_best_layer],
            "aligned_auroc": cal_aurocs[depth_aligned],
        },
    }

    print(f"\n  Transfer {source_name} → {target_name}:")
    print(f"    Source best layer: {source_best_layer} (depth {relative_depth(source_best_layer, s_layers):.2f})")
    print(f"    Depth-aligned target layer: {depth_aligned} (depth {relative_depth(depth_aligned, t_layers):.2f})")
    print(f"    Zero-shot:  aligned AUROC={zs_aurocs[depth_aligned]:.4f}, "
          f"best AUROC={zs_aurocs[zs_best_layer]:.4f} (layer {zs_best_layer})")
    print(f"    Calibrated: aligned AUROC={cal_aurocs[depth_aligned]:.4f}, "
          f"best AUROC={cal_aurocs[cal_best_layer]:.4f} (layer {cal_best_layer})")

    return result


# ══════════════════════════════════════════════════════════════════
#  CKA SIMILARITY
# ══════════════════════════════════════════════════════════════════

def linear_cka(X, Y):
    """Compute linear Centered Kernel Alignment.

    X: [n, d_x], Y: [n, d_y]  (d_x and d_y may differ)

    Based on Kornblith et al. (2019), "Similarity of Neural Network
    Representations Revisited."
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    XtY = X.T @ Y
    numerator = np.linalg.norm(XtY, "fro") ** 2

    XtX = X.T @ X
    YtY = Y.T @ Y
    denominator = np.linalg.norm(XtX, "fro") * np.linalg.norm(YtY, "fro")

    return float(numerator / denominator) if denominator > 0 else 0.0


def compute_cka_matrix(models_data, dataset):
    """Compute CKA between all model pairs at depth-aligned layers.

    Uses the treatment activations (N>0 only) matched by
    (question_id, corruption_level, trial).

    Returns:
        cka_matrix: dict of (source, target) → float (average CKA)
        cka_by_depth: dict of (source, target) → list of (depth, cka)
    """
    model_names = sorted(models_data.keys())
    cka_matrix = {}
    cka_by_depth = {}

    for i, src in enumerate(model_names):
        for j, tgt in enumerate(model_names):
            if i == j:
                cka_matrix[(src, tgt)] = 1.0
                continue
            if (tgt, src) in cka_matrix:
                # CKA is symmetric
                cka_matrix[(src, tgt)] = cka_matrix[(tgt, src)]
                cka_by_depth[(src, tgt)] = cka_by_depth[(tgt, src)]
                continue

            src_data = models_data[src]
            tgt_data = models_data[tgt]

            # Match samples by (question_id, corruption_level, trial)
            src_bal_acts, src_bal_labels, src_bal_meta = src_data["balanced"]
            tgt_bal_acts, tgt_bal_labels, tgt_bal_meta = tgt_data["balanced"]

            # Build index for target
            tgt_index = {}
            for idx, m in enumerate(tgt_bal_meta):
                key = (m["question_id"], m["corruption_level"],
                       m["trial"], m.get("condition", ""))
                tgt_index[key] = idx

            # Find matched pairs
            src_idx = []
            tgt_idx = []
            for idx, m in enumerate(src_bal_meta):
                key = (m["question_id"], m["corruption_level"],
                       m["trial"], m.get("condition", ""))
                if key in tgt_index:
                    src_idx.append(idx)
                    tgt_idx.append(tgt_index[key])

            if len(src_idx) < 10:
                print(f"  CKA {short_name(src)} → {short_name(tgt)}: "
                      f"only {len(src_idx)} matched samples, skipping")
                cka_matrix[(src, tgt)] = None
                continue

            s_layers = src_bal_acts.shape[1]
            t_layers = tgt_bal_acts.shape[1]

            # Compute CKA at N_DEPTH evenly-spaced relative depths
            N_DEPTH = 10
            depths = np.linspace(0, 1, N_DEPTH)
            depth_ckas = []

            for d in depths:
                # Find closest layer in each model
                s_layer = int(round(d * (s_layers - 1)))
                t_layer = int(round(d * (t_layers - 1)))

                X = src_bal_acts[src_idx, s_layer, :].numpy()
                Y = tgt_bal_acts[tgt_idx, t_layer, :].numpy()

                cka_val = linear_cka(X, Y)
                depth_ckas.append((round(float(d), 2), round(cka_val, 4)))

            avg_cka = np.mean([c for _, c in depth_ckas])
            cka_matrix[(src, tgt)] = round(float(avg_cka), 4)
            cka_by_depth[(src, tgt)] = depth_ckas

            print(f"  CKA {short_name(src):>10} ↔ {short_name(tgt):<10}: "
                  f"avg={avg_cka:.4f}  "
                  f"[{', '.join(f'{c:.2f}' for _, c in depth_ckas)}]")

    return cka_matrix, cka_by_depth

# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def _REMOVED_plot_transfer_auroc(transfer_results, dataset, out_dir):
    """Line plot: AUROC at each target layer for direct-transfer pairs."""
    for res in transfer_results:
        if res is None:
            continue

        src = res["source"]
        tgt = res["target"]
        t_layers = res["target_layers"]

        fig, ax = plt.subplots(figsize=(8, 4))

        # Zero-shot
        zs_layers = sorted(int(l) for l in res["zero_shot"]["per_layer"])
        zs_aurocs = [res["zero_shot"]["per_layer"][str(l)]["auroc"] or 0
                     for l in zs_layers]

        # Calibrated
        cal_aurocs = [res["calibrated"]["per_layer"][str(l)]["auroc"] or 0
                      for l in zs_layers]

        ax.plot(zs_layers, zs_aurocs,
                marker="o", markersize=4,
                color=COLORS["original"], label="Zero-shot transfer")
        ax.plot(zs_layers, cal_aurocs,
                marker="s", markersize=4,
                color=COLORS["topical"], label="Calibrated transfer")

        # Mark depth-aligned layer
        aligned = res["depth_aligned_target_layer"]
        ax.axvline(aligned, color=COLORS["annotation"], linestyle=":",
                   alpha=0.7, label=f"Depth-aligned (layer {aligned})")

        # Chance line
        ax.axhline(0.5, color=COLORS["chance"], linestyle="--",
                   alpha=0.5, label="Chance")

        ax.set_xlabel("Target model layer")
        ax.set_ylabel("AUROC")
        ax.set_title(f"Probe transfer: {short_name(src)} → {short_name(tgt)}")
        ax.set_ylim(0.35, 1.02)
        ax.legend(loc="lower right", fontsize=9)

        stem = os.path.join(out_dir, f"transfer_{src}__to__{tgt}_{dataset}")
        save_figure(fig, stem)
        plt.close(fig)


def _REMOVED_plot_cka_heatmap(cka_matrix, model_names, dataset, out_dir):
    """4×4 heatmap of average CKA similarity."""
    n = len(model_names)
    mat = np.zeros((n, n))
    for i, src in enumerate(model_names):
        for j, tgt in enumerate(model_names):
            val = cka_matrix.get((src, tgt))
            mat[i, j] = val if val is not None else 0.0

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1, aspect="equal")

    labels = [short_name(m) for m in model_names]
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

    ax.set_title(f"CKA Representational Similarity ({dataset})")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Linear CKA")

    stem = os.path.join(out_dir, f"cka_heatmap_{dataset}")
    save_figure(fig, stem)
    plt.close(fig)


def _REMOVED_plot_cka_by_depth(cka_by_depth, model_names, dataset, out_dir):
    """Line plot: CKA at each relative depth for selected pairs."""
    # Plot cross-family pairs
    pair_colors = ["#E91E63", "#2196F3", "#FF9800", "#9C27B0",
                   "#4CAF50", "#795548"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ci = 0

    for (src, tgt), depth_ckas in sorted(cka_by_depth.items()):
        if src >= tgt:  # skip duplicates (CKA is symmetric)
            continue
        depths = [d for d, _ in depth_ckas]
        ckas = [c for _, c in depth_ckas]
        label = f"{short_name(src)} ↔ {short_name(tgt)}"
        ax.plot(depths, ckas, marker="o", markersize=4,
                color=pair_colors[ci % len(pair_colors)], label=label)
        ci += 1

    ax.set_xlabel("Relative depth")
    ax.set_ylabel("Linear CKA")
    ax.set_title(f"Representational similarity by depth ({dataset})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="best")

    stem = os.path.join(out_dir, f"cka_by_depth_{dataset}")
    save_figure(fig, stem)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Cross-model probe transfer experiment")
    parser.add_argument("--dataset", type=str, default="custom",
                        choices=["custom", "mquake", "abc"],
                        help="Dataset to use (default: custom)")
    parser.add_argument("--control", type=str, default="topical",
                        choices=["topical", "irrelevant"],
                        help="Control type for balanced probe (default: topical)")
    args = parser.parse_args()

    dataset = args.dataset
    control_type = args.control

    print(f"\n{'='*70}")
    print(f"CROSS-MODEL PROBE TRANSFER EXPERIMENT")
    print(f"{'='*70}")
    print(f"Dataset: {dataset}")
    print(f"Control: {control_type}")

    # ── Discover and load available models ──────────────────────
    print(f"\nLoading model activations...")
    models_data = {}

    for model_safe in sorted(MODEL_REGISTRY.keys()):
        result = load_activations(model_safe, dataset, control_type)
        if result is None:
            print(f"  {short_name(model_safe):>10} / {dataset}: MISSING (skipped)")
            continue

        treat_acts, ctrl_acts, treat_meta, ctrl_meta, config = result

        # Build balanced dataset
        bal_acts, bal_labels, bal_meta = build_balanced_dataset(
            treat_acts, ctrl_acts, treat_meta, ctrl_meta)

        models_data[model_safe] = {
            "balanced": (bal_acts, bal_labels, bal_meta),
            "num_layers": bal_acts.shape[1],
            "hidden_dim": bal_acts.shape[2],
            "config": config,
        }

        # Free raw data
        del treat_acts, ctrl_acts
        print(f"  {short_name(model_safe):>10}: balanced dataset "
              f"{bal_acts.shape[0]} samples, "
              f"{bal_acts.shape[1]} layers, "
              f"{bal_acts.shape[2]}d")

    available = list(models_data.keys())
    print(f"\nModels loaded: {len(available)}")
    for m in available:
        info = models_data[m]
        print(f"  {short_name(m):>10}: {info['num_layers']} layers, "
              f"{info['hidden_dim']}d, {info['balanced'][0].shape[0]} samples")

    if len(available) < 2:
        print("ERROR: Need at least 2 models for transfer experiment.")
        sys.exit(1)

    # ── Output directory ────────────────────────────────────────
    out_dir = os.path.join(SCRIPT_DIR, "outputs", "cross_model_transfer")
    os.makedirs(out_dir, exist_ok=True)

    # ══════════════════════════════════════════════════════════════
    #  EXPERIMENT 1: DIRECT PROBE TRANSFER (same dim only)
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"EXPERIMENT 1: DIRECT PROBE TRANSFER")
    print(f"{'='*70}")

    transfer_results = []

    # Find all pairs with matching hidden dims
    for src in available:
        for tgt in available:
            if src == tgt:
                continue
            src_dim = models_data[src]["hidden_dim"]
            tgt_dim = models_data[tgt]["hidden_dim"]
            if src_dim != tgt_dim:
                continue

            print(f"\n  ── {short_name(src)} → {short_name(tgt)} "
                  f"(dim={src_dim}) ──")
            result = direct_transfer(
                models_data[src]["balanced"],
                models_data[tgt]["balanced"],
                short_name(src),
                short_name(tgt),
            )
            if result is not None:
                transfer_results.append(result)

    if not transfer_results:
        print("\n  No same-dim model pairs found for direct transfer.")


    # ══════════════════════════════════════════════════════════════
    #  EXPERIMENT 2: WITHIN-MODEL BASELINES
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"EXPERIMENT 2: WITHIN-MODEL BASELINES")
    print(f"{'='*70}")

    within_results = {}
    for model_safe in available:
        bal_acts, bal_labels, bal_meta = models_data[model_safe]["balanced"]
        train_idx, test_idx, _ = question_split(bal_meta)
        num_layers = bal_acts.shape[1]

        best_auroc = 0
        best_layer = 0
        for layer in range(num_layers):
            X_tr = bal_acts[train_idx, layer, :].numpy()
            X_te = bal_acts[test_idx, layer, :].numpy()
            y_tr = bal_labels[train_idx]
            y_te = bal_labels[test_idx]
            clf, scaler = train_probe(X_tr, y_tr)
            metrics = evaluate_probe(clf, scaler, X_te, y_te)
            auroc = metrics["auroc"] or 0
            if auroc > best_auroc:
                best_auroc = auroc
                best_layer = layer

        within_results[model_safe] = {
            "best_layer": best_layer,
            "best_auroc": best_auroc,
        }
        print(f"  {short_name(model_safe):>10}: best layer {best_layer}, "
              f"AUROC={best_auroc:.4f}")

    # ══════════════════════════════════════════════════════════════
    #  EXPERIMENT 3: CKA SIMILARITY
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"EXPERIMENT 3: CKA REPRESENTATIONAL SIMILARITY")
    print(f"{'='*70}")

    cka_matrix, cka_by_depth = compute_cka_matrix(models_data, dataset)


    # ══════════════════════════════════════════════════════════════
    #  SAVE RESULTS
    # ══════════════════════════════════════════════════════════════
    results = {
        "dataset": dataset,
        "control_type": control_type,
        "models": {
            m: {
                "short_name": short_name(m),
                "num_layers": models_data[m]["num_layers"],
                "hidden_dim": models_data[m]["hidden_dim"],
                "n_balanced_samples": int(models_data[m]["balanced"][0].shape[0]),
            }
            for m in available
        },
        "within_model": {
            short_name(m): v for m, v in within_results.items()
        },
        "direct_transfer": transfer_results,
        "cka_matrix": {
            f"{short_name(s)} ↔ {short_name(t)}": v
            for (s, t), v in cka_matrix.items()
            if v is not None
        },
        "cka_by_depth": {
            f"{short_name(s)} ↔ {short_name(t)}": depths
            for (s, t), depths in cka_by_depth.items()
        },
    }

    results_path = os.path.join(out_dir, f"transfer_results_{dataset}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {results_path}")

    # ── Summary ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")

    print(f"\nWithin-model baselines ({control_type} probe):")
    for m in available:
        wr = within_results[m]
        print(f"  {short_name(m):>10}: AUROC={wr['best_auroc']:.4f} "
              f"(layer {wr['best_layer']})")

    if transfer_results:
        print(f"\nDirect transfer (same hidden dim):")
        for r in transfer_results:
            print(f"  {r['source']:>10} → {r['target']:<10}: "
                  f"zero-shot={r['zero_shot']['best_auroc']:.4f} "
                  f"(layer {r['zero_shot']['best_target_layer']}), "
                  f"calibrated={r['calibrated']['best_auroc']:.4f} "
                  f"(layer {r['calibrated']['best_target_layer']})")

    print(f"\nCKA similarity (average over depths):")
    for (s, t), v in sorted(cka_matrix.items()):
        if s < t and v is not None:
            print(f"  {short_name(s):>10} ↔ {short_name(t):<10}: {v:.4f}")

    print("Done.")


if __name__ == "__main__":
    main()
